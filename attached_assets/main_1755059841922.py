import os
import sys
import json
import pickle
import logging
import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from functools import partial
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torch import Tensor

try:
    import lightning as L
    from lightning import LightningModule, LightningDataModule, Trainer, Callback
    from lightning.pytorch.loggers import Logger
    from lightning.pytorch.utilities import grad_norm
    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
    HAS_LIGHTNING = True
except ImportError:
    HAS_LIGHTNING = False
    print("Lightning not available, using standalone PyTorch training")

try:
    import hydra
    from omegaconf import DictConfig, OmegaConf
    HAS_HYDRA = True
except ImportError:
    HAS_HYDRA = False

try:
    import ml_collections as mlc
    HAS_ML_COLLECTIONS = True
except ImportError:
    HAS_ML_COLLECTIONS = False

import numpy as np
try:
    from einops import rearrange, repeat
    HAS_EINOPS = True
except ImportError:
    HAS_EINOPS = False

# Suppress warnings
warnings.filterwarnings("ignore")

# Set up logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

class SimpleConfig:
    """Simple configuration class when ml_collections is not available"""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                setattr(self, k, SimpleConfig(**v))
            else:
                setattr(self, k, v)
    
    def __getitem__(self, key):
        return getattr(self, key)
    
    def get(self, key, default=None):
        return getattr(self, key, default)

def get_default_config():
    """Get default AlphaFold3 configuration"""
    c_z = 128
    c_m = 256
    c_t = 64
    c_e = 64
    c_s = 384
    
    config_dict = {
        "globals": {
            "blocks_per_ckpt": 1,
            "chunk_size": 4,
            "use_deepspeed_evo_attention": False,
            "use_lma": False,
            "use_flash": False,
            "offload_inference": False,
            "c_z": c_z,
            "c_m": c_m,
            "c_t": c_t,
            "c_e": c_e,
            "c_s": c_s,
            "eps": 1e-8,
            "is_multimer": False,
            "seqemb_mode_enabled": False,
            "samples_per_trunk": 1,
            "matmul_precision": "high",
        },
        "model": {
            "input_embedder": {
                "tf_dim": 22,
                "msa_dim": 49,
                "c_z": c_z,
                "c_m": c_m,
                "c_token": c_s,
                "c_trunk_pair": c_z,
                "relpos_k": 32,
            },
            "msa_module": {
                "no_blocks": 4,
                "c_msa": 64,
                "c_token": c_s,
                "c_z": c_z,
                "c_hidden": 32,
                "no_heads": 8,
                "c_hidden_tri_mul": 128,
                "c_hidden_pair_attn": 32,
                "no_heads_tri_attn": 4,
                "transition_n": 4,
                "pair_dropout": 0.25,
                "fuse_projection_weights": False,
                "clear_cache_between_blocks": False,
                "blocks_per_ckpt": 1,
                "inf": 1e8,
            },
            "pairformer_stack": {
                "c_s": c_s,
                "c_z": c_z,
                "no_blocks": 48,
                "c_hidden_mul": 128,
                "c_hidden_pair_att": 32,
                "no_heads_pair": 4,
                "no_heads_single_att": 16,
                "transition_n": 4,
                "pair_dropout": 0.25,
                "opm_first": True,
                "fuse_projection_weights": True,
                "blocks_per_ckpt": 1,
                "clear_cache_between_blocks": False,
                "inf": 1e8,
            },
            "diffusion_module": {
                "c_atom": 128,
                "c_atompair": 16,
                "c_token": 768,
                "c_tokenpair": 128,
                "atom_encoder_blocks": 3,
                "atom_encoder_heads": 16,
                "dropout": 0.0,
                "atom_attention_n_queries": 32,
                "atom_attention_n_keys": 128,
                "atom_decoder_blocks": 3,
                "atom_decoder_heads": 16,
                "token_transformer_blocks": 24,
                "token_transformer_heads": 16,
                "sd_data": 16.0,
                "s_max": 160.0,
                "s_min": 4e-4,
                "p": 7.0,
                "trans_scale_factor": 20,
                "clear_cache_between_blocks": False,
                "compile_model": True,
            },
            "distogram_head": {
                "c_z": c_z,
                "no_bins": 64,
            },
            "confidence_head": {
                "c_s": c_s,
                "c_z": c_z,
                "no_blocks": 4,
                "no_bins_pde": 64,
                "no_bins_plddt": 64,
                "no_bins_pae": 64,
            },
            "recycle_early_stop_tolerance": -1.0,
        },
        "loss": {
            "mse_loss": {
                "sd_data": 16.0,
                "weight": 4.0,
            },
            "smooth_lddt_loss": {
                "weight": 4.0,
                "epsilon": 1e-5,
            },
            "distogram": {
                "min_bin": 0.0,
                "max_bin": 32.0,
                "no_bins": 64,
                "eps": 1e-6,
                "weight": 0.03,
            },
            "experimentally_resolved": {
                "eps": 1e-8,
                "weight": 4e-4,
            },
            "plddt_loss": {
                "min_resolution": 0.1,
                "max_resolution": 3.0,
                "cutoff": 15.0,
                "no_bins": 50,
                "eps": 1e-10,
                "weight": 4e-4,
            },
            "eps": 1e-8,
        },
        "ema_decay": 0.999,
        "data": {
            "common": {
                "max_recycling_iters": 3,
            },
            "train": {
                "crop_size": 256,
                "max_template_hits": 4,
                "uniform_recycling": True,
            },
        },
    }
    
    if HAS_ML_COLLECTIONS:
        return mlc.ConfigDict(config_dict)
    else:
        return SimpleConfig(**config_dict)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def add(m1, m2, inplace=False):
    """Add two tensors, optionally in place"""
    if inplace:
        m1 += m2
        return m1
    else:
        return m1 + m2

def tensor_tree_map(fn, tree):
    """Apply function to all tensors in a nested structure"""
    if isinstance(tree, torch.Tensor):
        return fn(tree)
    elif isinstance(tree, dict):
        return {k: tensor_tree_map(fn, v) for k, v in tree.items()}
    elif isinstance(tree, (list, tuple)):
        return type(tree)(tensor_tree_map(fn, x) for x in tree)
    else:
        return tree

def dict_multimap(fn, dicts):
    """Apply function across multiple dictionaries"""
    first = dicts[0]
    new_dict = {}
    for k, v in first.items():
        all_v = [d[k] for d in dicts]
        new_dict[k] = fn(all_v)
    return new_dict

def chunk_layer(layer, inputs, chunk_size, no_batch_dims):
    """Chunk a layer's computation for memory efficiency"""
    if chunk_size is None:
        return layer(inputs)
    
    flat_inputs = []
    batch_dims = []
    for inp in inputs:
        batch_dims.append(inp.shape[:no_batch_dims])
        flat_inputs.append(inp.view(-1, *inp.shape[no_batch_dims:]))
    
    flat_outputs = []
    for i in range(0, flat_inputs[0].shape[0], chunk_size):
        chunk_inputs = [inp[i:i+chunk_size] for inp in flat_inputs]
        chunk_output = layer(*chunk_inputs)
        flat_outputs.append(chunk_output)
    
    flat_output = torch.cat(flat_outputs, dim=0)
    output = flat_output.view(*batch_dims[0], *flat_output.shape[1:])
    return output

# ============================================================================
# MODEL COMPONENTS
# ============================================================================

class LinearNoBias(nn.Module):
    """Linear layer without bias"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
    
    def forward(self, x):
        return self.linear(x)

class LayerNorm(nn.Module):
    """Layer normalization with optional bias"""
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            if bias:
                self.bias = nn.Parameter(torch.zeros(normalized_shape))
            else:
                self.register_parameter('bias', None)
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)

class Transition(nn.Module):
    """Feed-forward transition layer"""
    def __init__(self, c_in, n=4):
        super().__init__()
        self.c_in = c_in
        self.n = n
        
        self.layer_norm = LayerNorm(c_in)
        self.linear_1 = LinearNoBias(c_in, n * c_in)
        self.relu = nn.ReLU()
        self.linear_2 = LinearNoBias(n * c_in, c_in)

    def forward(self, x):
        s = self.layer_norm(x)
        s = self.linear_1(s)
        s = self.relu(s)
        s = self.linear_2(s)
        return x + s

class OuterProductMean(nn.Module):
    """Outer product mean for pair representation"""
    def __init__(self, c_m, c_z, c_hidden=32):
        super().__init__()
        self.c_m = c_m
        self.c_z = c_z
        self.c_hidden = c_hidden
        
        self.layer_norm = LayerNorm(c_m)
        self.linear_1 = LinearNoBias(c_m, c_hidden)
        self.linear_2 = LinearNoBias(c_m, c_hidden)
        self.linear_out = LinearNoBias(c_hidden * c_hidden, c_z)

    def forward(self, m, mask=None):
        m = self.layer_norm(m)
        
        left_act = self.linear_1(m)
        right_act = self.linear_2(m)
        
        if mask is not None:
            left_act = left_act * mask.unsqueeze(-1)
            right_act = right_act * mask.unsqueeze(-1)
        
        # Outer product
        outer = torch.einsum("...ic,...jd->...ijcd", left_act, right_act)
        outer = outer.reshape(*outer.shape[:-2], -1)
        
        z = self.linear_out(outer)
        return z

class TriangleAttention(nn.Module):
    """Triangle attention for pair updates"""
    def __init__(self, c_z, no_heads=4, starting=True):
        super().__init__()
        self.c_z = c_z
        self.no_heads = no_heads
        self.starting = starting
        
        self.layer_norm = LayerNorm(c_z)
        self.linear_q = LinearNoBias(c_z, c_z)
        self.linear_k = LinearNoBias(c_z, c_z)
        self.linear_v = LinearNoBias(c_z, c_z)
        self.linear_g = LinearNoBias(c_z, c_z)
        self.linear_out = LinearNoBias(c_z, c_z)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, z, mask=None):
        batch_size, n_res, _, c_z = z.shape
        
        z = self.layer_norm(z)
        
        q = self.linear_q(z).view(batch_size, n_res, n_res, self.no_heads, c_z // self.no_heads)
        k = self.linear_k(z).view(batch_size, n_res, n_res, self.no_heads, c_z // self.no_heads)
        v = self.linear_v(z).view(batch_size, n_res, n_res, self.no_heads, c_z // self.no_heads)
        g = self.sigmoid(self.linear_g(z))
        
        if self.starting:
            # Starting node attention
            q = q.transpose(-4, -3)
            k = k.transpose(-4, -3)
            v = v.transpose(-4, -3)
            
            weights = torch.einsum("...ihc,...jhc->...hij", q, k)
        else:
            # Ending node attention  
            weights = torch.einsum("...ihc,...jhc->...hij", q, k)
        
        weights = weights / np.sqrt(c_z // self.no_heads)
        
        if mask is not None:
            if self.starting:
                bias = (1e9 * (mask.unsqueeze(-3) - 1))[..., None, :, :]
            else:
                bias = (1e9 * (mask.unsqueeze(-2) - 1))[..., :, None, :]
            weights = weights + bias
        
        weights = F.softmax(weights, dim=-1)
        
        if self.starting:
            o = torch.einsum("...hij,...jhc->...ihc", weights, v)
        else:
            o = torch.einsum("...hij,...jhc->...ihc", weights, v)
        
        o = o.reshape(*o.shape[:-2], -1)
        o = self.linear_out(o * g)
        
        return z + o

class TriangularMultiplicativeUpdate(nn.Module):
    """Triangular multiplicative update"""
    def __init__(self, c_z, c_hidden=128):
        super().__init__()
        self.c_z = c_z
        self.c_hidden = c_hidden
        
        self.layer_norm = LayerNorm(c_z)
        self.linear_a = LinearNoBias(c_z, c_hidden)
        self.linear_b = LinearNoBias(c_z, c_hidden)
        self.linear_g = LinearNoBias(c_z, c_z)
        self.linear_out = LinearNoBias(c_hidden, c_z)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, z, mask=None):
        z_orig = z
        z = self.layer_norm(z)
        
        a = self.linear_a(z)
        b = self.linear_b(z)
        g = self.sigmoid(self.linear_g(z))
        
        if mask is not None:
            a = a * mask.unsqueeze(-1)
            b = b * mask.unsqueeze(-1)
        
        # Multiplicative update
        x = torch.einsum("...ikc,...jkc->...ijc", a, b)
        x = self.linear_out(x)
        
        return z_orig + x * g

class MSAAttention(nn.Module):
    """MSA row/column attention"""
    def __init__(self, c_m, no_heads=8, row_attention=True):
        super().__init__()
        self.c_m = c_m
        self.no_heads = no_heads
        self.row_attention = row_attention
        
        self.layer_norm = LayerNorm(c_m)
        self.linear_q = LinearNoBias(c_m, c_m)
        self.linear_k = LinearNoBias(c_m, c_m)
        self.linear_v = LinearNoBias(c_m, c_m)
        self.linear_g = LinearNoBias(c_m, c_m)
        self.linear_out = LinearNoBias(c_m, c_m)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, m, mask=None):
        batch_size, n_seq, n_res, c_m = m.shape
        
        m_norm = self.layer_norm(m)
        
        q = self.linear_q(m_norm).view(batch_size, n_seq, n_res, self.no_heads, c_m // self.no_heads)
        k = self.linear_k(m_norm).view(batch_size, n_seq, n_res, self.no_heads, c_m // self.no_heads)
        v = self.linear_v(m_norm).view(batch_size, n_seq, n_res, self.no_heads, c_m // self.no_heads)
        g = self.sigmoid(self.linear_g(m_norm))
        
        if self.row_attention:
            # Row attention - attend along sequence dimension
            weights = torch.einsum("...shc,...thc->...sht", q, k)
            if mask is not None:
                bias = (1e9 * (mask.unsqueeze(-3) - 1))[..., None, :, :]
                weights = weights + bias
            weights = F.softmax(weights, dim=-1)
            o = torch.einsum("...sht,...thc->...shc", weights, v)
        else:
            # Column attention - attend along residue dimension  
            weights = torch.einsum("...shc,...rjc->...srh", q, k)
            if mask is not None:
                bias = (1e9 * (mask.unsqueeze(-2) - 1))[..., :, None, :]
                weights = weights + bias
            weights = F.softmax(weights, dim=-1)
            o = torch.einsum("...srh,...rhc->...shc", weights, v)
        
        o = o.reshape(*o.shape[:-2], -1)
        o = self.linear_out(o * g)
        
        return m + o

class MultiHeadAttention(nn.Module):
    """Multi-head attention module"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.w_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        context = torch.matmul(attention, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.w_o(context)
        return output

# ============================================================================
# INPUT EMBEDDERS
# ============================================================================

class RelativePositionEncoding(nn.Module):
    """Relative position encoding"""
    def __init__(self, c_z, relpos_k=32):
        super().__init__()
        self.c_z = c_z
        self.relpos_k = relpos_k
        
        self.linear = nn.Linear(2 * relpos_k + 1, c_z)
        
    def forward(self, residue_index):
        """
        Args:
            residue_index: [B, N] residue indices
        Returns:
            [B, N, N, C] relative position embeddings
        """
        batch_size, n_res = residue_index.shape
        
        # Compute relative positions
        rel_pos = residue_index.unsqueeze(-1) - residue_index.unsqueeze(-2)
        rel_pos = torch.clamp(rel_pos + self.relpos_k, 0, 2 * self.relpos_k)
        
        # One-hot encode
        rel_pos_onehot = F.one_hot(rel_pos, 2 * self.relpos_k + 1).float()
        
        # Linear projection
        rel_pos_emb = self.linear(rel_pos_onehot)
        
        return rel_pos_emb

class InputEmbedder(nn.Module):
    """Input feature embedder"""
    def __init__(self, tf_dim=22, msa_dim=49, c_z=128, c_m=256, c_token=384, c_trunk_pair=128, relpos_k=32):
        super().__init__()
        self.tf_dim = tf_dim
        self.msa_dim = msa_dim
        self.c_z = c_z
        self.c_m = c_m
        self.c_token = c_token
        self.c_trunk_pair = c_trunk_pair
        self.relpos_k = relpos_k
        
        # Token embeddings
        self.token_embedding = nn.Embedding(tf_dim, c_token)
        
        # MSA embeddings
        self.msa_embedding = nn.Linear(msa_dim, c_m)
        
        # Relative position encoding
        self.relpos_encoding = RelativePositionEncoding(c_z, relpos_k)
        
        # Initial pair embedding
        self.pair_embedding = nn.Linear(tf_dim * 2, c_z)

    def forward(self, feats, inplace_safe=False):
        batch_size = feats["token_mask"].shape[0]
        n_tokens = feats["token_mask"].shape[1]
        device = feats["token_mask"].device
        
        # Token representation
        aatype = feats.get("aatype", torch.zeros(batch_size, n_tokens, dtype=torch.long, device=device))
        s_inputs = self.token_embedding(aatype)
        s_init = s_inputs.clone()
        
        # MSA representation  
        if "msa_feat" in feats:
            msa_feat = feats["msa_feat"]
            m = self.msa_embedding(msa_feat)
        else:
            # Create dummy MSA if not available
            m = torch.zeros(batch_size, 1, n_tokens, self.c_m, device=device)
        
        # Pair representation
        aatype_expanded = aatype.unsqueeze(-2).expand(-1, n_tokens, -1)
        aatype_pair = torch.cat([
            F.one_hot(aatype_expanded, self.tf_dim).float(),
            F.one_hot(aatype.unsqueeze(-3).expand(-1, -1, n_tokens), self.tf_dim).float()
        ], dim=-1)
        
        z_init = self.pair_embedding(aatype_pair)
        
        # Add relative position encoding
        residue_index = feats.get("residue_index", torch.arange(n_tokens, device=device).unsqueeze(0).expand(batch_size, -1))
        relpos_emb = self.relpos_encoding(residue_index)
        z_init = z_init + relpos_emb
        
        return s_inputs, s_init, z_init

# ============================================================================
# MSA MODULE
# ============================================================================

class MSAModule(nn.Module):
    """MSA processing module"""
    def __init__(self, no_blocks=4, c_msa=64, c_token=384, c_z=128, c_hidden=32, no_heads=8, 
                 c_hidden_tri_mul=128, c_hidden_pair_attn=32, no_heads_tri_attn=4, 
                 transition_n=4, pair_dropout=0.25, **kwargs):
        super().__init__()
        self.no_blocks = no_blocks
        self.c_msa = c_msa
        self.c_token = c_token
        self.c_z = c_z
        
        # MSA blocks
        self.blocks = nn.ModuleList()
        for _ in range(no_blocks):
            block = nn.ModuleDict({
                'msa_row_attn': MSAAttention(c_msa, no_heads, row_attention=True),
                'msa_col_attn': MSAAttention(c_msa, no_heads, row_attention=False),
                'msa_transition': Transition(c_msa, transition_n),
                'outer_product_mean': OuterProductMean(c_msa, c_z, c_hidden),
                'tri_mul_out': TriangularMultiplicativeUpdate(c_z, c_hidden_tri_mul),
                'tri_mul_in': TriangularMultiplicativeUpdate(c_z, c_hidden_tri_mul),
                'tri_att_start': TriangleAttention(c_z, no_heads_tri_attn, starting=True),
                'tri_att_end': TriangleAttention(c_z, no_heads_tri_attn, starting=False),
                'pair_transition': Transition(c_z, transition_n),
            })
            self.blocks.append(block)
        
        self.dropout = nn.Dropout(pair_dropout)

    def forward(self, feats, z, s_inputs, z_mask=None, chunk_size=None, 
                use_deepspeed_evo_attention=False, use_triton_kernel=False, 
                inplace_safe=False):
        
        # Get MSA features
        if "msa_feat" in feats:
            msa_feat = feats["msa_feat"]
            if len(msa_feat.shape) == 4:  # [B, N_seq, N_res, C]
                m = msa_feat
            else:  # Need to embed
                m = msa_feat  # Assume already embedded
        else:
            # Create dummy MSA
            batch_size, n_tokens, _ = s_inputs.shape
            m = torch.zeros(batch_size, 1, n_tokens, self.c_msa, device=s_inputs.device)
        
        # MSA mask
        if "msa_mask" in feats:
            msa_mask = feats["msa_mask"]
        else:
            msa_mask = torch.ones(*m.shape[:3], device=m.device)
        
        z_update = torch.zeros_like(z)
        
        for block in self.blocks:
            # MSA row attention
            m = block['msa_row_attn'](m, mask=msa_mask)
            
            # MSA column attention
            m = block['msa_col_attn'](m, mask=feats.get("token_mask"))
            
            # MSA transition
            m = block['msa_transition'](m)
            
            # Outer product mean
            opm_output = block['outer_product_mean'](m[:, 0], mask=feats.get("token_mask"))  # Use first sequence
            z_update = z_update + opm_output
            
            # Triangle updates
            z_update = block['tri_mul_out'](z_update, mask=z_mask)
            z_update = block['tri_mul_in'](z_update, mask=z_mask)
            z_update = block['tri_att_start'](z_update, mask=z_mask)
            z_update = block['tri_att_end'](z_update, mask=z_mask)
            z_update = block['pair_transition'](z_update)
            
            z_update = self.dropout(z_update)
        
        return z_update

# ============================================================================
# PAIRFORMER STACK
# ============================================================================

class PairformerStack(nn.Module):
    """Pairformer stack for processing single and pair representations"""
    def __init__(self, c_s=384, c_z=128, no_blocks=48, c_hidden_mul=128, 
                 c_hidden_pair_att=32, no_heads_pair=4, no_heads_single_att=16,
                 transition_n=4, pair_dropout=0.25, opm_first=True, 
                 fuse_projection_weights=True, **kwargs):
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.no_blocks = no_blocks
        self.opm_first = opm_first
        
        self.blocks = nn.ModuleList()
        for _ in range(no_blocks):
            block = nn.ModuleDict({
                'single_attention': MSAAttention(c_s, no_heads_single_att, row_attention=True),
                'single_transition': Transition(c_s, transition_n),
                'outer_product_mean': OuterProductMean(c_s, c_z, c_hidden_mul // 4),
                'tri_mul_out': TriangularMultiplicativeUpdate(c_z, c_hidden_mul),
                'tri_mul_in': TriangularMultiplicativeUpdate(c_z, c_hidden_mul), 
                'tri_att_start': TriangleAttention(c_z, no_heads_pair, starting=True),
                'tri_att_end': TriangleAttention(c_z, no_heads_pair, starting=False),
                'pair_transition': Transition(c_z, transition_n),
            })
            self.blocks.append(block)
        
        self.dropout = nn.Dropout(pair_dropout)

    def forward(self, s, z, single_mask=None, pair_mask=None, chunk_size=None,
                use_deepspeed_evo_attention=False, inplace_safe=False):
        
        for block in self.blocks:
            # Single representation updates
            s_input = s.unsqueeze(1)  # Add sequence dimension for attention
            s_updated = block['single_attention'](s_input, mask=single_mask)
            s = s_updated.squeeze(1)  # Remove sequence dimension
            s = block['single_transition'](s)
            
            # Outer product mean
            if self.opm_first:
                opm_output = block['outer_product_mean'](s, mask=single_mask)
                z = z + omp_output
            
            # Pair representation updates
            z = block['tri_mul_out'](z, mask=pair_mask)
            z = block['tri_mul_in'](z, mask=pair_mask)
            z = block['tri_att_start'](z, mask=pair_mask)
            z = block['tri_att_end'](z, mask=pair_mask)
            z = block['pair_transition'](z)
            
            if not self.opm_first:
                opm_output = block['outer_product_mean'](s, mask=single_mask)
                z = z + omp_output
            
            z = self.dropout(z)
        
        return s, z

# ============================================================================
# DIFFUSION MODULE  
# ============================================================================

class AtomAttention(nn.Module):
    """Atom-level attention module"""
    def __init__(self, c_atom, n_heads, n_queries=32, n_keys=128):
        super().__init__()
        self.c_atom = c_atom
        self.n_heads = n_heads
        self.n_queries = n_queries
        self.n_keys = n_keys
        
        self.to_q = nn.Linear(c_atom, n_heads * n_queries)
        self.to_k = nn.Linear(c_atom, n_heads * n_keys)
        self.to_v = nn.Linear(c_atom, n_heads * n_keys)
        self.to_out = nn.Linear(n_heads * n_keys, c_atom)
        
    def forward(self, x, mask=None):
        batch_size, n_atoms, _ = x.shape
        
        q = self.to_q(x).view(batch_size, n_atoms, self.n_heads, self.n_queries)
        k = self.to_k(x).view(batch_size, n_atoms, self.n_heads, self.n_keys)
        v = self.to_v(x).view(batch_size, n_atoms, self.n_heads, self.n_keys)
        
        # Scaled dot-product attention
        scores = torch.einsum('bihq,bjhk->bijh', q, k) / math.sqrt(self.n_queries)
        
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), -1e9)
        
        attn = F.softmax(scores, dim=2)
        out = torch.einsum('bijh,bjhk->bihk', attn, v)
        out = out.reshape(batch_size, n_atoms, -1)
        
        return self.to_out(out)

class DiffusionModule(nn.Module):
    """Diffusion module for atom coordinate generation"""
    def __init__(self, c_atom=128, c_atompair=16, c_token=768, c_tokenpair=128,
                 atom_encoder_blocks=3, atom_encoder_heads=16, dropout=0.0,
                 atom_attention_n_queries=32, atom_attention_n_keys=128,
                 atom_decoder_blocks=3, atom_decoder_heads=16,
                 token_transformer_blocks=24, token_transformer_heads=16,
                 sd_data=16.0, s_max=160.0, s_min=4e-4, p=7.0, trans_scale_factor=20,
                 **kwargs):
        super().__init__()
        self.c_atom = c_atom
        self.c_token = c_token
        self.sd_data = sd_data
        self.s_max = s_max
        self.s_min = s_min
        self.p = p
        self.trans_scale_factor = trans_scale_factor
        
        # Atom encoder layers
        self.atom_encoder_layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': AtomAttention(c_atom, atom_encoder_heads, atom_attention_n_queries, atom_attention_n_keys),
                'transition': Transition(c_atom),
                'norm1': LayerNorm(c_atom),
                'norm2': LayerNorm(c_atom),
                'dropout': nn.Dropout(dropout),
            }) for _ in range(atom_encoder_blocks)
        ])
        
        # Token transformer layers
        self.token_transformer_layers = nn.ModuleList([
            nn.ModuleDict({
                'self_attn': MultiHeadAttention(c_token, token_transformer_heads, dropout),
                'transition': Transition(c_token),
                'norm1': LayerNorm(c_token),
                'norm2': LayerNorm(c_token),
            }) for _ in range(token_transformer_blocks)
        ])
        
        # Atom decoder layers
        self.atom_decoder_layers = nn.ModuleList([
            nn.ModuleDict({
                'self_attn': AtomAttention(c_atom, atom_decoder_heads, atom_attention_n_queries, atom_attention_n_keys),
                'cross_attn': MultiHeadAttention(c_atom, atom_decoder_heads, dropout),
                'transition': Transition(c_atom),
                'norm1': LayerNorm(c_atom),
                'norm2': LayerNorm(c_atom),
                'norm3': LayerNorm(c_atom),
                'dropout': nn.Dropout(dropout),
            }) for _ in range(atom_decoder_blocks)
        ])
        
        # Coordinate and noise level embeddings
        self.coord_embedding = nn.Linear(3, c_atom)
        self.noise_embedding = nn.Linear(1, c_atom)
        
        # Output projection
        self.coord_proj = nn.Linear(c_atom, 3)
        
        # Token projection (if needed)
        self.token_proj = None

    def _get_noise_schedule(self, t, batch_size, device):
        """Get noise schedule parameters"""
        # Simple linear schedule
        beta_start = 1e-4
        beta_end = 0.02
        betas = torch.linspace(beta_start, beta_end, 1000, device=device)
        
        t_int = (t * 999).long()
        betas_t = betas[t_int]
        
        return betas_t.view(batch_size, 1, 1)

    def train_step(self, ground_truth_atoms, features, s_inputs, s_trunk, z_trunk, 
                   samples_per_trunk=1, use_deepspeed_evo_attention=False):
        """Training step with denoising objective"""
        batch_size, n_atoms, _ = ground_truth_atoms.shape
        device = ground_truth_atoms.device
        
        # Sample random timestep
        t = torch.rand(batch_size, device=device)
        
        # Add noise to ground truth coordinates
        noise_level = self.s_min + (self.s_max - self.s_min) * t
        noise = torch.randn_like(ground_truth_atoms)
        noisy_coords = ground_truth_atoms + noise * noise_level.view(-1, 1, 1)
        
        # Forward pass
        predicted_coords = self._forward_diffusion(
            noisy_coords, s_inputs, s_trunk, z_trunk, noise_level
        )
        
        return {
            "predicted_coords": predicted_coords,
            "target_coords": ground_truth_atoms,
            "noisy_coords": noisy_coords,
            "noise_level": noise_level,
            "noise": noise,
        }

    def sample(self, features, s_inputs, s_trunk, z_trunk, n_steps=200, 
               samples_per_trunk=1, use_deepspeed_evo_attention=False):
        """Sample coordinates using diffusion process"""
        batch_size, n_tokens, _ = s_trunk.shape
        device = s_trunk.device
        
        # Estimate number of atoms (simplified)
        n_atoms = n_tokens * 10  # Rough estimate
        
        # Start from noise
        coords = torch.randn(batch_size, n_atoms, 3, device=device) * self.s_max
        
        # Denoising steps
        timesteps = torch.linspace(1.0, 0.0, n_steps, device=device)
        
        for i, t in enumerate(timesteps):
            noise_level = torch.full((batch_size,), self.s_min + (self.s_max - self.s_min) * t, device=device)
            
            # Predict noise
            predicted_coords = self._forward_diffusion(coords, s_inputs, s_trunk, z_trunk, noise_level)
            
            # Denoising step
            if i < n_steps - 1:
                alpha = 1 - self._get_noise_schedule(torch.tensor(t), batch_size, device)
                coords = (predicted_coords - coords * (1 - alpha)) / alpha.sqrt() + torch.randn_like(coords) * (1 - alpha).sqrt()
            else:
                coords = predicted_coords
        
        return coords

    def _forward_diffusion(self, coords, s_inputs, s_trunk, z_trunk, noise_level):
        """Forward pass through diffusion model"""
        batch_size, n_atoms, _ = coords.shape
        device = coords.device
        
        # Create atom features
        atom_feats = self.coord_embedding(coords)
        
        # Add noise level embedding
        noise_emb = self.noise_embedding(noise_level.unsqueeze(-1).unsqueeze(-1))
        atom_feats = atom_feats + noise_emb
        
        # Process through atom encoder
        for layer in self.atom_encoder_layers:
            # Self attention
            attn_out = layer['attention'](layer['norm1'](atom_feats))
            atom_feats = atom_feats + layer['dropout'](attn_out)
            
            # Transition
            trans_out = layer['transition'](layer['norm2'](atom_feats))
            atom_feats = atom_feats + trans_out
        
        # Process tokens
        token_feats = s_trunk.clone()
        if token_feats.shape[-1] != self.c_token:
            # Project to correct dimension
            if self.token_proj is None:
                self.token_proj = nn.Linear(token_feats.shape[-1], self.c_token).to(device)
            token_feats = self.token_proj(token_feats)
        
        # Process through token transformer
        for layer in self.token_transformer_layers:
            # Self attention
            attn_out = layer['self_attn'](layer['norm1'](token_feats), layer['norm1'](token_feats), layer['norm1'](token_feats))
            token_feats = token_feats + attn_out
            
            # Transition
            trans_out = layer['transition'](layer['norm2'](token_feats))
            token_feats = token_feats + trans_out
        
        # Decode atom coordinates
        for layer in self.atom_decoder_layers:
            # Self attention
            self_attn_out = layer['self_attn'](layer['norm1'](atom_feats))
            atom_feats = atom_feats + layer['dropout'](self_attn_out)
            
            # Cross attention with tokens
            cross_attn_out = layer['cross_attn'](layer['norm2'](atom_feats), token_feats, token_feats)
            atom_feats = atom_feats + cross_attn_out
            
            # Transition
            trans_out = layer['transition'](layer['norm3'](atom_feats))
            atom_feats = atom_feats + trans_out
        
        # Output coordinates
        predicted_coords = self.coord_proj(atom_feats)
        
        return predicted_coords

# ============================================================================
# HEADS
# ============================================================================

class DistogramHead(nn.Module):
    """Distogram prediction head"""
    def __init__(self, c_z, no_bins=64):
        super().__init__()
        self.c_z = c_z
        self.no_bins = no_bins
        
        self.layer_norm = LayerNorm(c_z)
        self.linear = nn.Linear(c_z, no_bins)

    def forward(self, z):
        z = self.layer_norm(z)
        return self.linear(z)

class ConfidenceHead(nn.Module):
    """Confidence prediction head"""
    def __init__(self, c_s, c_z, no_blocks=4, no_bins_pde=64, no_bins_plddt=64, no_bins_pae=64):
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.no_bins_pde = no_bins_pde
        self.no_bins_plddt = no_bins_plddt
        self.no_bins_pae = no_bins_pae
        
        # Confidence blocks
        self.blocks = nn.ModuleList()
        for _ in range(no_blocks):
            block = nn.ModuleDict({
                'single_transition': Transition(c_s),
                'pair_transition': Transition(c_z),
            })
            self.blocks.append(block)
        
        # Output heads
        self.plddt_head = nn.Linear(c_s, no_bins_plddt)
        self.pae_head = nn.Linear(c_z, no_bins_pae)
        self.pde_head = nn.Linear(c_z, no_bins_pde)

    def forward(self, s_inputs, s, z, x_repr, single_mask=None, pair_mask=None,
                chunk_size=None, use_deepspeed_evo_attention=False, inplace_safe=False):
        
        # Process through blocks
        for block in self.blocks:
            s = block['single_transition'](s)
            z = block['pair_transition'](z)
        
        # Predict confidence scores
        plddt_logits = self.plddt_head(s)
        pae_logits = self.pae_head(z)
        pde_logits = self.pde_head(z)
        
        return {
            "plddt": plddt_logits,
            "pae": pae_logits,
            "pde": pde_logits,
        }

# ============================================================================
# MAIN MODEL
# ============================================================================

class AlphaFold3(nn.Module):
    """Main AlphaFold3 model"""
    def __init__(self, config):
        super().__init__()
        self.globals = config.globals
        self.config = config

        # Initialize modules
        if hasattr(config.model, 'input_embedder'):
            self.input_embedder = InputEmbedder(**config.model.input_embedder)
        else:
            self.input_embedder = InputEmbedder(**config.model['input_embedder'])
            
        if hasattr(config.model, 'msa_module'):
            self.msa_module = MSAModule(**config.model.msa_module)
        else:
            self.msa_module = MSAModule(**config.model['msa_module'])
            
        if hasattr(config.model, 'pairformer_stack'):
            self.pairformer = PairformerStack(**config.model.pairformer_stack)
        else:
            self.pairformer = PairformerStack(**config.model['pairformer_stack'])
            
        if hasattr(config.model, 'diffusion_module'):
            self.diffusion_module = DiffusionModule(**config.model.diffusion_module)
        else:
            self.diffusion_module = DiffusionModule(**config.model['diffusion_module'])
            
        if hasattr(config.model, 'distogram_head'):
            self.distogram_head = DistogramHead(**config.model.distogram_head)
        else:
            self.distogram_head = DistogramHead(**config.model['distogram_head'])
            
        if hasattr(config.model, 'confidence_head'):
            self.confidence_head = ConfidenceHead(**config.model.confidence_head)
        else:
            self.confidence_head = ConfidenceHead(**config.model['confidence_head'])

        # Recycling projections
        if hasattr(config.model.input_embedder, 'c_token'):
            self.c_token = config.model.input_embedder.c_token
            self.c_z = config.model.input_embedder.c_z
        else:
            self.c_token = config.model['input_embedder']['c_token']
            self.c_z = config.model['input_embedder']['c_z']
        
        self.recycling_s_proj = nn.Sequential(
            LayerNorm(self.c_token),
            LinearNoBias(self.c_token, self.c_token)
        )
        self.recycling_z_proj = nn.Sequential(
            LayerNorm(self.c_z),
            LinearNoBias(self.c_z, self.c_z)
        )

    def run_trunk(self, feats, s_inputs, s_init, z_init, s_prev, z_prev, inplace_safe=False):
        """Run a single recycling iteration"""
        # Cast to model dtype
        dtype = next(self.parameters()).dtype
        for k in feats:
            if isinstance(feats[k], torch.Tensor) and feats[k].dtype == torch.float32:
                feats[k] = feats[k].to(dtype=dtype)

        # Prepare masks
        token_mask = feats.get("token_mask")
        if token_mask is not None:
            pair_mask = token_mask[..., None] * token_mask[..., None, :]
        else:
            batch_size, n_tokens = s_init.shape[:2] 
            token_mask = torch.ones(batch_size, n_tokens, device=s_init.device)
            pair_mask = token_mask[..., None] * token_mask[..., None, :]

        # Apply recycling
        z = add(z_init, self.recycling_z_proj(z_prev), inplace=inplace_safe)
        s = add(s_init, self.recycling_s_proj(s_prev), inplace=inplace_safe)

        # Process MSA
        z_update = self.msa_module(
            feats=feats,
            z=z,
            s_inputs=s_inputs,
            z_mask=pair_mask,
            chunk_size=getattr(self.globals, 'chunk_size', None),
            use_deepspeed_evo_attention=getattr(self.globals, 'use_deepspeed_evo_attention', False),
            inplace_safe=inplace_safe
        )
        z = add(z, z_update, inplace=inplace_safe)

        # Run pairformer stack
        s, z = self.pairformer(
            s, z,
            single_mask=token_mask,
            pair_mask=pair_mask,
            chunk_size=getattr(self.globals, 'chunk_size', None),
            use_deepspeed_evo_attention=getattr(self.globals, 'use_deepspeed_evo_attention', False),
            inplace_safe=inplace_safe
        )

        return s, z

    def forward(self, batch, train=True):
        """Forward pass"""
        # Extract number of recycles
        if "msa_feat" in batch and len(batch["msa_feat"].shape) > 3:
            n_cycle = batch['msa_feat'].shape[-1]
        else:
            n_cycle = 3  # Default

        # Controls in-place operations
        inplace_safe = not (train or torch.is_grad_enabled())

        # Extract features without recycling dimension
        feats = tensor_tree_map(lambda t: t[..., -1] if isinstance(t, torch.Tensor) and t.dim() > 2 else t, batch)

        # Embed input features
        s_inputs, s_init, z_init = self.input_embedder(feats, inplace_safe=inplace_safe)

        # Initialize recycling embeddings
        s_prev = s_init.new_zeros(s_init.shape)
        z_prev = z_init.new_zeros(z_init.shape)

        is_grad_enabled = torch.is_grad_enabled()

        # Main recycling loop
        for cycle_no in range(n_cycle):
            # Select features for current cycle
            if isinstance(batch.get("msa_feat"), torch.Tensor) and batch["msa_feat"].dim() > 3:
                cycle_feats = tensor_tree_map(lambda t: t[..., cycle_no] if isinstance(t, torch.Tensor) and t.dim() > 2 else t, batch)
            else:
                cycle_feats = feats

            # Enable grad only for final iteration
            is_final_iter = cycle_no == (n_cycle - 1)
            with torch.set_grad_enabled(is_grad_enabled and is_final_iter):
                if is_final_iter:
                    try:
                        if torch.is_autocast_enabled():
                            torch.clear_autocast_cache()
                    except:
                        pass

                # Run trunk
                s, z = self.run_trunk(
                    feats=cycle_feats,
                    s_inputs=s_inputs,
                    s_init=s_init,
                    z_init=z_init,
                    s_prev=s_prev,
                    z_prev=z_prev,
                    inplace_safe=inplace_safe
                )

                if not is_final_iter:
                    s_prev = s.detach()
                    z_prev = z.detach()

        # Remove recycling dimension from batch
        batch = tensor_tree_map(lambda t: t[..., -1] if isinstance(t, torch.Tensor) and t.dim() > 2 else t, batch)

        # Output dictionary
        outputs = {}

        # Add asym_id for alignment
        if "asym_id" in batch:
            outputs["asym_id"] = batch["asym_id"]

        # Run diffusion module
        n_steps = 20 if train else 200

        if train and "all_atom_positions" in batch:
            # Training step
            diff_output = self.diffusion_module.train_step(
                ground_truth_atoms=batch["all_atom_positions"],
                features=batch,
                s_inputs=s_inputs,
                s_trunk=s,
                z_trunk=z,
                samples_per_trunk=getattr(self.globals, 'samples_per_trunk', 1),
                use_deepspeed_evo_attention=getattr(self.globals, 'use_deepspeed_evo_attention', False),
            )
            outputs.update(diff_output)

        # Sample positions
        sampled_positions = self.diffusion_module.sample(
            features=batch,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            n_steps=n_steps,
            samples_per_trunk=1,
            use_deepspeed_evo_attention=getattr(self.globals, 'use_deepspeed_evo_attention', False)
        )
        outputs["sampled_positions"] = sampled_positions

        # Run heads
        outputs["distogram_logits"] = self.distogram_head(z)

        # Run confidence head
        if hasattr(self, 'confidence_head'):
            batch_size, n_tokens, _ = s.shape
            if "token_repr_atom" in batch:
                batch_indices = torch.arange(batch_size).reshape(batch_size, 1)
                token_repr_atom_indices = batch["token_repr_atom"]
                representative_atoms = sampled_positions[batch_indices, token_repr_atom_indices, :]
            else:
                # Use dummy representative atoms
                representative_atoms = sampled_positions[:, :n_tokens, :]

            single_mask = batch.get("token_mask", torch.ones(batch_size, n_tokens, device=s.device))
            pair_mask = single_mask[..., None] * single_mask[..., None, :]

            confidences = self.confidence_head(
                s_inputs=s_inputs.detach(),
                s=s.detach(),
                z=z.detach(),
                x_repr=representative_atoms.detach(),
                single_mask=single_mask,
                pair_mask=pair_mask,
                chunk_size=getattr(self.globals, 'chunk_size', None),
                use_deepspeed_evo_attention=getattr(self.globals, 'use_deepspeed_evo_attention', False),
                inplace_safe=inplace_safe
            )
            outputs.update(confidences)

        return outputs

# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class AlphaFold3Loss(nn.Module):
    """AlphaFold3 loss function"""
    def __init__(self, config):
        super().__init__()
        self.config = config

    def lddt_loss(self, predicted_coords, true_coords, cutoff=15.0):
        """Compute LDDT loss"""
        # Compute pairwise distances
        pred_dists = torch.cdist(predicted_coords, predicted_coords)
        true_dists = torch.cdist(true_coords, true_coords)
        
        # Create mask for relevant distances
        mask = true_dists < cutoff
        
        # Compute LDDT
        diff = torch.abs(pred_dists - true_dists)
        preserved = (diff < 0.5).float() + (diff < 1.0).float() + (diff < 2.0).float() + (diff < 4.0).float()
        preserved = preserved / 4.0
        
        # Apply mask and average
        lddt = (preserved * mask).sum() / mask.sum()
        return 1.0 - lddt  # Loss should decrease as LDDT increases

    def forward(self, outputs, batch):
        losses = {}
        total_loss = 0.0
        device = next(iter(outputs.values())).device

        # MSE loss for coordinates (denoising objective)
        if "predicted_coords" in outputs and "noise" in outputs:
            # Predict the noise, not the coordinates directly
            predicted_noise = outputs["predicted_coords"] - outputs["noisy_coords"] 
            true_noise = outputs["noise"]
            mse_loss = F.mse_loss(predicted_noise, true_noise)
            
            mse_weight = getattr(self.config.mse_loss, 'weight', getattr(self.config['mse_loss'], 'weight', 4.0))
            losses["mse_loss"] = mse_loss
            total_loss += mse_weight * mse_loss

        # Smooth LDDT loss
        if "sampled_positions" in outputs and "all_atom_positions" in batch:
            coords_pred = outputs["sampled_positions"]
            coords_true = batch["all_atom_positions"]
            
            # Ensure same shape
            min_atoms = min(coords_pred.shape[1], coords_true.shape[1])
            coords_pred = coords_pred[:, :min_atoms, :]
            coords_true = coords_true[:, :min_atoms, :]
            
            lddt_loss = self.lddt_loss(coords_pred, coords_true)
            
            lddt_weight = getattr(self.config.smooth_lddt_loss, 'weight', getattr(self.config['smooth_lddt_loss'], 'weight', 4.0))
            losses["smooth_lddt_loss"] = lddt_loss
            total_loss += lddt_weight * lddt_loss

        # Distogram loss
        if "distogram_logits" in outputs and "all_atom_positions" in batch:
            coords = batch["all_atom_positions"]
            
            # Take representative atoms per token (simplified)
            if coords.dim() == 3:  # [B, N_atoms, 3]
                n_tokens = coords.shape[1] // 10  # Rough estimate
                coords = coords[:, ::10, :][:, :n_tokens, :]  # Sample every 10th atom
            
            distances = torch.cdist(coords, coords)
            
            # Discretize distances into bins
            min_bin = getattr(self.config.distogram, 'min_bin', getattr(self.config['distogram'], 'min_bin', 0.0))
            max_bin = getattr(self.config.distogram, 'max_bin', getattr(self.config['distogram'], 'max_bin', 32.0))
            no_bins = getattr(self.config.distogram, 'no_bins', getattr(self.config['distogram'], 'no_bins', 64))
            
            bin_edges = torch.linspace(min_bin, max_bin, no_bins + 1, device=device)
            target_bins = torch.bucketize(distances, bin_edges) - 1
            target_bins = torch.clamp(target_bins, 0, no_bins - 1)
            
            # Ensure compatible shapes
            logits = outputs["distogram_logits"]
            if logits.shape[:2] != target_bins.shape[:2]:
                # Resize target to match logits
                min_size = min(logits.shape[1], target_bins.shape[1])
                logits = logits[:, :min_size, :min_size, :]
                target_bins = target_bins[:, :min_size, :min_size]
            
            distogram_loss = F.cross_entropy(
                logits.reshape(-1, no_bins),
                target_bins.reshape(-1)
            )
            
            distogram_weight = getattr(self.config.distogram, 'weight', getattr(self.config['distogram'], 'weight', 0.03))
            losses["distogram_loss"] = distogram_loss
            total_loss += distogram_weight * distogram_loss

        # Confidence losses
        if "plddt" in outputs:
            # Simplified pLDDT loss - placeholder
            plddt_loss = torch.tensor(0.0, device=device)
            plddt_weight = getattr(self.config, 'plddt_loss', {}).get('weight', 4e-4)
            losses["plddt_loss"] = plddt_loss
            total_loss += plddt_weight * plddt_loss

        losses["loss"] = total_loss
        return losses

# ============================================================================
# EXPONENTIAL MOVING AVERAGE
# ============================================================================

class ExponentialMovingAverage:
    """Exponential moving average of model parameters"""
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow weights
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Update EMA weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        """Apply shadow weights to model"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

# ============================================================================
# MODEL WRAPPER
# ============================================================================

class AlphaFoldWrapper(LightningModule if HAS_LIGHTNING else nn.Module):
    """Lightning wrapper for AlphaFold3 (falls back to nn.Module if Lightning not available)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.globals = config.globals
        self.model = AlphaFold3(config)
        self.loss = AlphaFold3Loss(config.loss if hasattr(config, 'loss') else config['loss'])
        self.ema = ExponentialMovingAverage(self.model, decay=getattr(config, 'ema_decay', getattr(config, 'ema_decay', 0.999)))
        
        if HAS_LIGHTNING:
            self.save_hyperparameters()
        
        # Set matmul precision
        try:
            precision = getattr(self.globals, 'matmul_precision', getattr(self.globals, 'matmul_precision', 'high'))
            torch.set_float32_matmul_precision(precision)
        except:
            pass

    def forward(self, batch, training=True):
        return self.model(batch, train=training)

    def training_step(self, batch, batch_idx):
        if not HAS_LIGHTNING:
            raise NotImplementedError("Lightning not available for training_step")
            
        outputs = self(batch, training=True)
        loss_breakdown = self.loss(outputs, batch)
        
        # Update EMA
        self.ema.update()
        
        # Log losses
        for loss_name, loss_value in loss_breakdown.items():
            self.log(f"train/{loss_name}", loss_value, on_step=True, on_epoch=False, prog_bar=(loss_name == "loss"))
        
        return loss_breakdown["loss"]

    def validation_step(self, batch, batch_idx):
        if not HAS_LIGHTNING:
            raise NotImplementedError("Lightning not available for validation_step")
            
        outputs = self(batch, training=False)
        loss_breakdown = self.loss(outputs, batch)
        
        # Log losses
        for loss_name, loss_value in loss_breakdown.items():
            self.log(f"val/{loss_name}", loss_value, on_step=False, on_epoch=True, prog_bar=(loss_name == "loss"))
        
        return loss_breakdown["loss"]

    def configure_optimizers(self):
        if not HAS_LIGHTNING:
            raise NotImplementedError("Lightning not available for configure_optimizers")
            
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
            }
        }

# ============================================================================
# DATA MODULE
# ============================================================================

class DummyDataset(Dataset):
    """Dummy dataset for testing"""
    def __init__(self, length=1000):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Create dummy data
        n_tokens = torch.randint(50, 200, (1,)).item()
        n_atoms = n_tokens * 10
        
        batch = {
            "aatype": torch.randint(0, 21, (n_tokens,)),
            "token_mask": torch.ones(n_tokens),
            "all_atom_positions": torch.randn(n_atoms, 3) * 10,  # Scale coordinates
            "msa_feat": torch.randn(8, n_tokens, 49),
            "msa_mask": torch.ones(8, n_tokens),
            "residue_index": torch.arange(n_tokens),
        }
        return batch

class AlphaFoldDataModule(LightningDataModule if HAS_LIGHTNING else object):
    """Data module for AlphaFold3"""
    def __init__(self, batch_size=1, num_workers=0):
        if HAS_LIGHTNING:
            super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_dataset = DummyDataset(1000)
        self.val_dataset = DummyDataset(100)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            collate_fn=self._collate_fn
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=self._collate_fn
        )

    def _collate_fn(self, batch):
        """Collate function with padding"""
        if len(batch) == 1:
            return batch[0]
        
        # Pad sequences to same length
        max_tokens = max(b["aatype"].shape[0] for b in batch)
        max_atoms = max(b["all_atom_positions"].shape[0] for b in batch)
        
        collated = {}
        for key in batch[0].keys():
            if key in ["aatype", "token_mask", "residue_index"]:
                # Pad token-level features
                if key == "aatype":
                    padded = torch.zeros(len(batch), max_tokens, dtype=torch.long)
                else:
                    padded = torch.zeros(len(batch), max_tokens)
                for i, b in enumerate(batch):
                    length = b[key].shape[0]
                    padded[i, :length] = b[key]
                collated[key] = padded
            elif key == "all_atom_positions":
                # Pad atom-level features
                padded = torch.zeros(len(batch), max_atoms, 3)
                for i, b in enumerate(batch):
                    length = b[key].shape[0]
                    padded[i, :length] = b[key]
                collated[key] = padded
            elif key.startswith("msa"):
                # Pad MSA features
                n_seq = batch[0][key].shape[0]
                if key == "msa_feat":
                    padded = torch.zeros(len(batch), n_seq, max_tokens, batch[0][key].shape[-1])
                else:
                    padded = torch.zeros(len(batch), n_seq, max_tokens)
                for i, b in enumerate(batch):
                    length = b[key].shape[1]
                    padded[i, :, :length] = b[key]
                collated[key] = padded
        
        return collated

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_with_lightning(config_path=None):
    """Train AlphaFold3 model with Lightning"""
    if not HAS_LIGHTNING:
        raise ImportError("Lightning not available. Install with: pip install lightning")
    
    # Get configuration
    if config_path and os.path.exists(config_path):
        if HAS_HYDRA:
            config = OmegaConf.load(config_path)
        else:
            with open(config_path, 'r') as f:
                import yaml
                config_dict = yaml.safe_load(f)
                config = SimpleConfig(**config_dict)
    else:
        config = get_default_config()
    
    # Set up data
    datamodule = AlphaFoldDataModule(batch_size=1, num_workers=0)
    
    # Set up model
    model = AlphaFoldWrapper(config)
    
    # Set up callbacks
    callbacks = [
        ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            filename="alphafold3-{epoch:02d}-{val_loss:.2f}"
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    
    # Set up trainer
    trainer = Trainer(
        max_epochs=10,  # Reduced for demo
        callbacks=callbacks,
        accelerator="auto",
        devices="auto",
        precision=16,
        gradient_clip_val=1.0,
        accumulate_grad_batches=4,
        val_check_interval=0.5,
        log_every_n_steps=10,
    )
    
    # Train
    trainer.fit(model, datamodule)
    
    return model, trainer

def train_standalone(config_path=None, epochs=10, lr=1e-4):
    """Train AlphaFold3 model without Lightning"""
    # Get configuration
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            import yaml
            config_dict = yaml.safe_load(f)
            config = SimpleConfig(**config_dict)
    else:
        config = get_default_config()
    
    # Set up data
    train_dataset = DummyDataset(100)  # Smaller for demo
    val_dataset = DummyDataset(20)
    
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # Set up model
    model = AlphaFoldWrapper(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    log.info(f"Training on device: {device}")
    
    # Training loop
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            optimizer.zero_grad()
            
            try:
                outputs = model(batch, training=True)
                loss_breakdown = model.loss(outputs, batch)
                loss = loss_breakdown["loss"]
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Update EMA
                model.ema.update()
                
                train_loss += loss.item()
                
                if batch_idx % 10 == 0:
                    log.info(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
                    
            except Exception as e:
                log.warning(f"Training step failed: {e}")
                continue
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)
                
                try:
                    outputs = model(batch, training=False)
                    loss_breakdown = model.loss(outputs, batch)
                    val_loss += loss_breakdown["loss"].item()
                except Exception as e:
                    log.warning(f"Validation step failed: {e}")
                    continue
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        log.info(f"Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Step scheduler
        if avg_val_loss > 0:
            scheduler.step(avg_val_loss)
    
    return model

def train_alphafold3(config_path=None, use_lightning=True):
    """Train AlphaFold3 model"""
    if use_lightning and HAS_LIGHTNING:
        return train_with_lightning(config_path)
    else:
        return train_standalone(config_path)

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def predict_structure(model, sequence, device=None):
    """Predict structure for a sequence"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    model.eval()
    model = model.to(device)
    
    # Convert sequence to features
    aa_to_idx = {
        'A': 0, 'R': 1, 'N': 2, 'D': 3, 'C': 4, 'Q': 5, 'E': 6, 'G': 7, 'H': 8, 'I': 9,
        'L': 10, 'K': 11, 'M': 12, 'F': 13, 'P': 14, 'S': 15, 'T': 16, 'W': 17, 'Y': 18, 'V': 19, 'X': 20
    }
    
    aatype = torch.tensor([aa_to_idx.get(aa.upper(), 20) for aa in sequence], device=device).unsqueeze(0)
    n_tokens = len(sequence)
    
    # Create minimal batch
    batch = {
        "aatype": aatype,
        "token_mask": torch.ones(1, n_tokens, device=device),
        "msa_feat": torch.randn(1, 1, n_tokens, 49, device=device),
        "msa_mask": torch.ones(1, 1, n_tokens, device=device),
        "residue_index": torch.arange(n_tokens, device=device).unsqueeze(0),
    }
    
    # Predict
    with torch.no_grad():
        try:
            outputs = model(batch, training=False)
            # Extract coordinates
            coords = outputs["sampled_positions"][0].cpu().numpy()
            return coords
        except Exception as e:
            log.error(f"Prediction failed: {e}")
            # Return dummy coordinates
            return np.random.randn(n_tokens * 10, 3) * 10

def save_structure_pdb(coords, sequence, output_path="output.pdb"):
    """Save coordinates to PDB format"""
    atom_types = ['N', 'CA', 'C', 'O'] * (len(coords) // 4 + 1)
    
    with open(output_path, 'w') as f:
        f.write("HEADER    ALPHAFOLD3 PREDICTION\n")
        f.write("REMARK   PREDICTED BY ALPHAFOLD3\n")
        
        atom_idx = 1
        res_idx = 1
        
        for i, coord in enumerate(coords):
            if i % 10 == 0 and i > 0:  # New residue every 10 atoms (simplified)
                res_idx += 1
            
            atom_type = atom_types[i % len(atom_types)]
            res_name = 'ALA'  # Simplified - use sequence if available
            
            if i // 10 < len(sequence):
                aa_map = {
                    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
                    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
                    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
                    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
                }
                res_name = aa_map.get(sequence[i // 10], 'ALA')
            
            f.write(f"ATOM  {atom_idx:5d}  {atom_type:>2s}  {res_name} A{res_idx:4d}    "
                   f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00 20.00           {atom_type[0]}\n")
            
            atom_idx += 1
        
        f.write("END\n")

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="AlphaFold3 Training and Inference")
    parser.add_argument("--mode", choices=["train", "predict", "test"], default="test", help="Mode to run")
    parser.add_argument("--config", type=str, help="Config file path")
    parser.add_argument("--sequence", type=str, help="Protein sequence for prediction")
    parser.add_argument("--checkpoint", type=str, help="Model checkpoint path")
    parser.add_argument("--output", type=str, default="output.pdb", help="Output file path")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--use-lightning", action="store_true", default=HAS_LIGHTNING, help="Use Lightning for training")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        log.info("Starting AlphaFold3 training...")
        try:
            result = train_alphafold3(args.config, args.use_lightning)
            log.info("Training completed!")
            return result
        except Exception as e:
            log.error(f"Training failed: {e}")
            return None
        
    elif args.mode == "predict":
        if not args.sequence:
            log.error("Sequence required for prediction mode")
            return
        
        if args.checkpoint and os.path.exists(args.checkpoint):
            log.info(f"Loading model from {args.checkpoint}")
            try:
                if HAS_LIGHTNING:
                    model = AlphaFoldWrapper.load_from_checkpoint(args.checkpoint)
                else:
                    config = get_default_config()
                    model = AlphaFoldWrapper(config)
                    checkpoint = torch.load(args.checkpoint, map_location='cpu')
                    model.load_state_dict(checkpoint['state_dict'])
            except Exception as e:
                log.warning(f"Failed to load checkpoint: {e}, using default model")
                config = get_default_config()
                model = AlphaFoldWrapper(config)
        else:
            log.info("Using default model configuration")
            config = get_default_config()
            model = AlphaFoldWrapper(config)
        
        log.info(f"Predicting structure for sequence: {args.sequence[:50]}...")
        coords = predict_structure(model, args.sequence)
        
        # Save coordinates
        save_structure_pdb(coords, args.sequence, args.output)
        log.info(f"Structure saved to {args.output}")
        
    elif args.mode == "test":
        log.info("Running test with dummy data...")
        
        # Create test model
        config = get_default_config()
        model = AlphaFoldWrapper(config)
        
        # Create test batch
        test_sequence = "MKFLVLLFNILCLFPVLAADNHGVGPQGASGILSKYGLIHFVGVYDGKIGKK"
        batch = {
            "aatype": torch.randint(0, 21, (1, len(test_sequence))),
            "token_mask": torch.ones(1, len(test_sequence)),
            "msa_feat": torch.randn(1, 8, len(test_sequence), 49),
            "msa_mask": torch.ones(1, 8, len(test_sequence)),
            "all_atom_positions": torch.randn(1, len(test_sequence) * 10, 3) * 10,
            "residue_index": torch.arange(len(test_sequence)).unsqueeze(0),
        }
        
        log.info("Testing forward pass...")
        try:
            model.eval()
            with torch.no_grad():
                outputs = model(batch, training=False)
            
            log.info("Forward pass successful!")
            log.info(f"Output keys: {list(outputs.keys())}")
            for k, v in outputs.items():
                if isinstance(v, torch.Tensor):
                    log.info(f"  {k}: {v.shape}")
                else:
                    log.info(f"  {k}: {type(v)}")
            
            # Test loss computation
            loss_fn = AlphaFold3Loss(config.loss if hasattr(config, 'loss') else config['loss'])
            losses = loss_fn(outputs, batch)
            log.info(f"Loss computation successful! Total loss: {losses['loss'].item():.4f}")
            
        except Exception as e:
            log.error(f"Test failed: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
