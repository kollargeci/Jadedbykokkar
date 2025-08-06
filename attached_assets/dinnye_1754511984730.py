# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configure FLAGS with default values for absltest."""

from absl import app

try:
  app.run(lambda argv: None)
except SystemExit:
  pass
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration file for the Sphinx documentation builder."""

#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import importlib.metadata
import inspect
import os
import sys

# The package is installed by Readthedocs before sphinx building.
import alphagenome  # pylint: disable=unused-import, g-import-not-at-top
import alphagenome.models.dna_client  # pylint: disable=unused-import, g-import-not-at-top

# -- Project information -----------------------------------------------------

project = 'alphagenome'
project_info = importlib.metadata.metadata(project)
author = project_info['Author']
copyright = f'2024, {author}'  # pylint: disable=redefined-builtin
version = project_info['Version']
repository_url = f'https://github.com/google-deepmind/{project}'


# The full version, including alpha/beta/rc tags
release = version
# Warn if links are broken
nitpicky = True

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'myst_nb',
    'sphinx_design',
    'sphinx.ext.autodoc',
    'sphinx.ext.intersphinx',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinxcontrib.bibtex',
    'sphinx_autodoc_typehints',
    'sphinx.ext.mathjax',
    'IPython.sphinxext.ipython_console_highlighting',
    'sphinx.ext.coverage',
    'sphinx_copybutton',
    'sphinx_remove_toctrees',
    'sphinx.ext.linkcode',
]

autosummary_generate = True
autodoc_member_order = 'groupwise'
default_role = 'literal'
bibtex_reference_style = 'author_year'
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_use_rtype = True
napoleon_use_param = True
myst_heading_anchors = 6  # Create heading anchors for h1-h6
autodoc_mock_imports = [
    'google.protobuf.runtime_version',
    'google.protobuf.internal.builder',
    'absl',
    'alphagenome.protos',
]
remove_from_toctrees = ['api/generated/*']
bibtex_bibfiles = ['refs.bib']

myst_enable_extensions = [
    'amsmath',
    'colon_fence',
    'deflist',
    'dollarmath',
    'html_image',
    'html_admonition',
    'attrs_inline',
    'attrs_block',
]

# TODO(b/372225132): Resolve showing notebook output without executing.
# TODO(b/372226231): Resolve not modifying notebook when building docs.
myst_url_schemes = ['http', 'https', 'mailto']
nb_output_stderr = 'remove'
nb_execution_mode = 'off'
nb_merge_streams = True
typehints_defaults = 'braces'

source_suffix = {
    '.rst': 'restructuredtext',
    '.ipynb': 'myst-nb',
    '.myst': 'myst-nb',
}

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'anndata': ('https://anndata.readthedocs.io/en/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'jax': ('https://jax.readthedocs.io/en/latest/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'protos']

# -- Options for autodoc -----------------------------------------------------

autodoc_default_options = {
    'member-order': 'bysource',
    'special-members': True,
    'exclude-members': '__repr__, __str__, __weakref__',
}


# -- Source code links -----------------------------------------------------


def linkcode_resolve(domain, info):
  """Resolve a GitHub URL corresponding to Python object."""
  if domain != 'py':
    return None

  try:
    mod = sys.modules[info['module']]
  except ImportError:
    return None

  obj = mod
  try:
    for attr in info['fullname'].split('.'):
      obj = getattr(obj, attr)
  except AttributeError:
    return None
  else:
    obj = inspect.unwrap(obj)

  try:
    filename = inspect.getsourcefile(obj)
  except TypeError:
    return None

  try:
    source, lineno = inspect.getsourcelines(obj)
  except OSError:
    return None

  path = os.path.relpath(filename, start=os.path.dirname(alphagenome.__file__))
  return (
      f'{repository_url}/tree/main/src/{project}/'
      f'{path}#L{lineno}#L{lineno + len(source) - 1}'
  )


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.

html_theme = 'sphinx_book_theme'
html_title = 'AlphaGenome'
pygments_style = 'default'
html_theme_options = {
    'repository_url': repository_url,
    'repository_branch': 'main',
    'use_repository_button': True,
    'launch_buttons': {
        'colab_url': 'https://colab.research.google.com',
    },
    'article_header_start': ['toggle-primary-sidebar.html', 'breadcrumbs'],
    'show_prev_next': False,
}
# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
# html_static_path = ['_static']

# TODO: b/377291190 - Look at adding notebook support (see haiku example)
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hatch build hook to generate Python bindings for protos."""

import os
from typing import Any
from grpc_tools import protoc
from hatchling.builders.hooks.plugin.interface import BuildHookInterface  # pylint: disable=g-importing-member


_ROOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')

# Tuple of proto message definitions to build Python bindings for. Paths must
# be relative to root directory.
_ALPHAGENOME_PROTOS = (
    'alphagenome/protos/dna_model.proto',
    'alphagenome/protos/dna_model_service.proto',
    'alphagenome/protos/tensor.proto',
)


class GenerateProtos(BuildHookInterface):
  """Generates Python protobuf bindings for alphagenome.protos."""

  def initialize(self, version: str, build_data: dict[str, Any]) -> None:
    del version, build_data  # Unused.

    for proto_path in _ALPHAGENOME_PROTOS:
      proto_args = [
          'grpc_tools.protoc',
          f'--proto_path={_ROOT_DIR}',
          f'--python_out={_ROOT_DIR}',
          f'--grpc_python_out={_ROOT_DIR}',
          os.path.join(_ROOT_DIR, proto_path),
      ]
      if protoc.main(proto_args) != 0:
        raise RuntimeError(f'ERROR: {proto_args}')
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to process GTF into feather file."""

from absl import app
from absl import flags
from absl import logging
import pyranges


_GTF_PATH = flags.DEFINE_string(
    'gtf_path', None, 'Path to GTF file.', required=True
)
_OUTPUT_PATH = flags.DEFINE_string(
    'output_path', None, 'Path to output feather file.', required=True
)


def main(_) -> None:
  logging.info('Reading GTF from %s', _GTF_PATH.value)
  gtf = pyranges.read_gtf(_GTF_PATH.value, as_df=True)

  gtf['gene_id_nopatch'] = gtf['gene_id'].str.split('.', expand=True)[0]

  logging.info('Writing GTF to %s', _OUTPUT_PATH.value)
  gtf.to_feather(_OUTPUT_PATH.value)


if __name__ == '__main__':
  app.run(main)
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A Python SDK for interacting and visualizing genomic models."""


__version__ = '0.1.0'
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for Google Colab."""

import os


def get_api_key(secret: str = 'ALPHA_GENOME_API_KEY'):
  """Returns API key from environment variable or Colab secrets.

  Tries to retrieve the API key from the environment first. If not found,
  attempts to retrieve it from Colab secrets (if running in Colab).

  Args:
    secret: The name of the environment variable or Colab secret key to
      retrieve.

  Raises:
    ValueError: If the API key cannot be found in the environment or Colab
      secrets.
  """

  if api_key := os.environ.get(secret):
    return api_key

  try:
    # pylint: disable=g-import-not-at-top, import-outside-toplevel
    from google.colab import userdata  # pytype: disable=import-error
    # pylint: enable=g-import-not-at-top, import-outside-toplevel

    try:
      api_key = userdata.get(secret)
      return api_key
    except (
        userdata.NotebookAccessError,
        userdata.SecretNotFoundError,
        userdata.TimeoutException,
    ) as e:
      raise ValueError(
          f'Cannot find or access API key in Colab secrets with {secret=}. Make'
          ' sure you have added the API key to Colab secrets and enabled'
          ' access. See'
          ' https://www.alphagenomedocs.com/installation.html#add-api-key-to-secrets'
          ' for more details.'
      ) from e
  except ImportError:
    # Not running in Colab.
    pass

  raise ValueError(f'Cannot find API key with {secret=}.')
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
from unittest import mock

from absl.testing import absltest
from alphagenome import colab_utils


_TEST_SECRET_KEY = '_TEST_ALPHAGENOME_API_KEY'


class ColabUtilsTest(absltest.TestCase):

  def test_get_api_key_from_environment(self):
    with mock.patch.dict(os.environ, {_TEST_SECRET_KEY: 'foo'}):
      self.assertEqual(colab_utils.get_api_key(_TEST_SECRET_KEY), 'foo')

  def test_get_api_key_from_environment_not_found_raises_error(self):
    with self.assertRaisesRegex(
        ValueError,
        f"Cannot find API key with secret='{_TEST_SECRET_KEY}'.",
    ):
      _ = colab_utils.get_api_key(_TEST_SECRET_KEY)

  def test_get_api_key_from_colab_secrets(self):
    mock_colab = mock.MagicMock()
    mock_colab.userdata.get.return_value = 'bar'

    with mock.patch.dict(
        sys.modules, {'google': mock.MagicMock(), 'google.colab': mock_colab}
    ):
      self.assertEqual(colab_utils.get_api_key(), 'bar')

  def test_get_api_key_from_colab_secrets_not_found_raises_error(self):
    mock_colab = mock.MagicMock()
    mock_colab.userdata.NotebookAccessError = Exception
    mock_colab.userdata.SecretNotFoundError = Exception
    mock_colab.userdata.TimeoutException = Exception

    mock_colab.userdata.get.side_effect = Exception()

    with mock.patch.dict(
        sys.modules, {'google': mock.MagicMock(), 'google.colab': mock_colab}
    ):
      secret = 'my_secret'
      with self.assertRaisesRegex(
          ValueError,
          f'Cannot find or access API key in Colab secrets with {secret=}.',
      ):
        _ = colab_utils.get_api_key(secret)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data classes for interacting and visualizing genomic models."""
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Genomics intervals used for training model folds."""

import enum

from alphagenome.models import dna_client
import immutabledict
import pandas as pd


_DEFAULT_EXAMPLE_REGIONS = immutabledict.immutabledict({
    dna_client.Organism.HOMO_SAPIENS: (
        'https://github.com/calico/borzoi/raw/'
        '5c9358222b5026abb733ed5fb84f3f6c77239b37/data/sequences_human.bed.gz'
    ),
    dna_client.Organism.MUS_MUSCULUS: (
        'https://github.com/calico/borzoi/raw/'
        '5c9358222b5026abb733ed5fb84f3f6c77239b37/data/sequences_mouse.bed.gz'
    ),
})


class Subset(enum.Enum):
  """Subset of the data."""

  TRAIN = 0
  VALID = 1
  TEST = 2


# Fold ONE is aligned with all trained Borzoi checkpoints: 3 and 4 are held out.
_VALID_FOLD = immutabledict.immutabledict({
    0: 'fold0',
    1: 'fold3',
    2: 'fold2',
    3: 'fold6',
    -1: 'fold0',
})

_TEST_FOLD = immutabledict.immutabledict({
    0: 'fold1',
    1: 'fold4',
    2: 'fold5',
    3: 'fold7',
    -1: 'fold1',
})

_MODEL_VERSION_TO_FOLD = immutabledict.immutabledict({
    dna_client.ModelVersion.FOLD_0: 0,
    dna_client.ModelVersion.FOLD_1: 1,
    dna_client.ModelVersion.FOLD_2: 2,
    dna_client.ModelVersion.FOLD_3: 3,
    dna_client.ModelVersion.ALL_FOLDS: -1,
})


def get_all_folds() -> list[str]:
  """Returns the names of all data folds."""
  return [f'fold{i}' for i in range(8)]


def get_fold_names(
    model_version: dna_client.ModelVersion, subset: Subset
) -> list[str]:
  """Returns the data folds used for the model version."""
  match subset:
    case Subset.VALID:
      return [_VALID_FOLD[_MODEL_VERSION_TO_FOLD[model_version]]]
    case Subset.TEST:
      return [_TEST_FOLD[_MODEL_VERSION_TO_FOLD[model_version]]]
    case Subset.TRAIN:
      all_folds = get_all_folds()
      if _MODEL_VERSION_TO_FOLD[model_version] == -1:
        return all_folds
      remove_folds = get_fold_names(
          model_version, Subset.VALID
      ) + get_fold_names(model_version, Subset.TEST)
      for fold in remove_folds:
        all_folds.remove(fold)
      return all_folds
    case _:
      raise ValueError(f'Unknown {subset=}')


def get_fold_intervals(
    model_version: dna_client.ModelVersion,
    organism: dna_client.Organism,
    subset: Subset,
    example_regions_path: str | None = None,
) -> pd.DataFrame:
  """Returns the training intervals for the model version."""
  if example_regions_path is None:
    example_regions_path = _DEFAULT_EXAMPLE_REGIONS[organism]

  example_regions = pd.read_csv(
      example_regions_path,
      sep='\t',
      names=['chromosome', 'start', 'end', 'fold'],
  )
  return example_regions[
      example_regions.fold.isin(get_fold_names(model_version, subset))
  ]
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import fold_intervals
from alphagenome.models import dna_client
import pandas as pd


_dummy_intervals = pd.DataFrame({
    'chromosome': ['chr' + str(i) for i in range(8)],
    'start': [i for i in range(0, 8000, 1000)],
    'end': [i + 500 for i in range(0, 8000, 1000)],
    'fold': ['fold' + str(i) for i in range(8)],
})


class FoldIntervalsTest(parameterized.TestCase):
  """Tests for the fold intervals."""

  @parameterized.named_parameters(
      dict(
          testcase_name='train_fold_0',
          model_version=dna_client.ModelVersion.FOLD_0,
          subset=fold_intervals.Subset.TRAIN,
          expected_intervals=_dummy_intervals[
              # Folds 0 and 1 are held out
              _dummy_intervals.fold.isin(
                  ['fold' + str(i) for i in [2, 3, 4, 5, 6, 7]]
              )
          ],
      ),
      dict(
          testcase_name='train_fold_1',
          model_version=dna_client.ModelVersion.FOLD_1,
          subset=fold_intervals.Subset.TRAIN,
          expected_intervals=_dummy_intervals[
              # Folds 3 and 4 are held out (aligns with Borzoi fold 1)
              _dummy_intervals.fold.isin(
                  ['fold' + str(i) for i in [0, 1, 2, 5, 6, 7]]
              )
          ],
      ),
      dict(
          testcase_name='train_all_folds',
          model_version=dna_client.ModelVersion.ALL_FOLDS,
          subset=fold_intervals.Subset.TRAIN,
          expected_intervals=_dummy_intervals,
      ),
      dict(
          testcase_name='valid_fold_0',
          model_version=dna_client.ModelVersion.FOLD_0,
          subset=fold_intervals.Subset.VALID,
          expected_intervals=_dummy_intervals[
              # Model fold 0 uses data fold 0 for validation.
              _dummy_intervals.fold
              == 'fold0'
          ],
      ),
      dict(
          testcase_name='valid_fold_3',
          model_version=dna_client.ModelVersion.FOLD_3,
          subset=fold_intervals.Subset.VALID,
          expected_intervals=_dummy_intervals[
              # Model fold 3 uses data fold 6 for validation.
              _dummy_intervals.fold
              == 'fold6'
          ],
      ),
      dict(
          testcase_name='valid_all_folds',
          model_version=dna_client.ModelVersion.ALL_FOLDS,
          subset=fold_intervals.Subset.VALID,
          expected_intervals=_dummy_intervals[
              # All folds model uses data fold 0 for validation.
              _dummy_intervals.fold
              == 'fold0'
          ],
      ),
      dict(
          testcase_name='test_fold_1',
          model_version=dna_client.ModelVersion.FOLD_1,
          subset=fold_intervals.Subset.TEST,
          expected_intervals=_dummy_intervals[
              # Model fold 1 uses data fold 4 for testing.
              _dummy_intervals.fold
              == 'fold4'
          ],
      ),
      dict(
          testcase_name='test_fold_2',
          model_version=dna_client.ModelVersion.FOLD_2,
          subset=fold_intervals.Subset.TEST,
          expected_intervals=_dummy_intervals[
              # Model fold 4 uses data fold 5 for testing.
              _dummy_intervals.fold
              == 'fold5'
          ],
      ),
      dict(
          testcase_name='test_all_folds',
          model_version=dna_client.ModelVersion.ALL_FOLDS,
          subset=fold_intervals.Subset.TEST,
          expected_intervals=_dummy_intervals[
              # All folds model uses data fold 0 for testing.
              _dummy_intervals.fold
              == 'fold1'
          ],
      ),
  )
  def test_get_fold_intervals(
      self,
      model_version: dna_client.ModelVersion,
      subset: fold_intervals.Subset,
      expected_intervals: pd.DataFrame,
  ):
    path = self.create_tempfile(
        content=_dummy_intervals.to_csv(sep='\t', header=False)
    ).full_path
    intervals = fold_intervals.get_fold_intervals(
        model_version=model_version,
        organism=dna_client.Organism.HOMO_SAPIENS,
        subset=subset,
        example_regions_path=path,
    )
    pd.testing.assert_frame_equal(
        intervals,
        expected_intervals,
    )


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for working with gene annotations (e.g., GTFs)."""

from collections.abc import Sequence
import enum

from alphagenome.data import genome
import numpy as np
import pandas as pd


@enum.unique
class TranscriptType(enum.Enum):
  """Valid Transcript types available in the GENCODE GTF."""

  IG_C_GENE = 'IG_C_gene'
  IG_C_PSEUDOGENE = 'IG_C_pseudogene'
  IG_D_GENE = 'IG_D_gene'
  IG_J_GENE = 'IG_J_gene'
  IG_J_PSEUDOGENE = 'IG_J_pseudogene'
  IG_V_GENE = 'IG_V_gene'
  IG_V_PSEUDOGENE = 'IG_V_pseudogene'
  IG_PSEUDOGENE = 'IG_pseudogene'
  MT_RRNA = 'Mt_rRNA'
  MT_TRNA = 'Mt_tRNA'
  TEC = 'TEC'
  TR_C_GENE = 'TR_C_gene'
  TR_D_GENE = 'TR_D_gene'
  TR_J_GENE = 'TR_J_gene'
  TR_J_PSEUDOGENE = 'TR_J_pseudogene'
  TR_V_GENE = 'TR_V_gene'
  TR_V_PSEUDOGENE = 'TR_V_pseudogene'
  ARTIFACT = 'artifact'
  LNCRNA = 'lncRNA'
  MIRNA = 'miRNA'
  MISC_RNA = 'misc_RNA'
  NON_STOP_DECAY = 'non_stop_decay'
  NONSENSE_MEDIATED_DECAY = 'nonsense_mediated_decay'
  PROCESSED_PSEUDOGENE = 'processed_pseudogene'
  PROCESSED_TRANSCRIPT = 'processed_transcript'
  PROTEIN_CODING = 'protein_coding'
  PROTEIN_CODING_CDS_NOT_DEFINED = 'protein_coding_CDS_not_defined'
  PROTEIN_CODING_LOF = 'protein_coding_LoF'
  RRNA = 'rRNA'
  RRNA_PSEUDOGENE = 'rRNA_pseudogene'
  RETAINED_INTRON = 'retained_intron'
  RIBOZYME = 'ribozyme'
  SRNA = 'sRNA'
  SCRNA = 'scRNA'
  SCARNA = 'scaRNA'
  SNRNA = 'snRNA'
  SNORNA = 'snoRNA'
  TRANSCRIBED_PROCESSED_PSEUDOGENE = 'transcribed_processed_pseudogene'
  TRANSCRIBED_UNITARY_PSEUDOGENE = 'transcribed_unitary_pseudogene'
  TRANSCRIBED_UNPROCESSED_PSEUDOGENE = 'transcribed_unprocessed_pseudogene'
  TRANSLATED_PROCESSED_PSEUDOGENE = 'translated_processed_pseudogene'
  UNITARY_PSEUDOGENE = 'unitary_pseudogene'
  UNPROCESSED_PSEUDOGENE = 'unprocessed_pseudogene'
  VAULT_RNA = 'vault_RNA'


def extract_tss(gtf: pd.DataFrame, feature: str = 'transcript') -> pd.DataFrame:
  """Extract transcription start sites (TSS) from a DataFrame.

  Args:
    gtf: pd.DataFrame containing gene annotation.
    feature: Feature in the GTF file to use (either transcript or gene).

  Returns:
    pd.DataFrame containing transcription start sites (width=0, 0-based).
  """
  tss = gtf[(gtf.Feature == feature)].copy()

  # Remove the extra base to make it width=0.
  # .....[)TRANSCRIPT (strand = +)
  # TPIRCSNART[)..... (strand = -)
  new_start = np.where(tss.Strand == '-', tss.End, tss.Start)
  tss.Start = new_start
  tss.End = new_start

  return tss


def filter_transcript_type(
    gtf: pd.DataFrame,
    transcript_types: tuple[TranscriptType, ...] | None = None,
) -> pd.DataFrame:
  """Filter GTF entries by transcript types.

  This function takes a GTF DataFrame and a list of transcript types and returns
  a new DataFrame containing only the transcripts with the specified types.

  The GTF DataFrame must contain a column named 'transcript_type' or
  'transcript_biotype'. The function will raise a ValueError if neither of these
  columns is present.

  Args:
    gtf: pd.DataFrame or pyranges.PyRanges.
    transcript_types: List of valid transcript types to use for filtering.

  Returns:
    pd.DataFrame of GENCODE GTF entries subset to rows with the requested
    transcript types.
  """
  if transcript_types is not None:
    transcript_types_str = [x.value for x in transcript_types]
    if 'transcript_type' in gtf.columns:
      gtf = gtf[gtf.transcript_type.isin(transcript_types_str)]
    elif 'transcript_biotype' in gtf.columns:
      gtf = gtf[gtf.transcript_biotype.isin(transcript_types_str)]
    else:
      raise ValueError('transcript_type or transcript_biotype not in gtf.')
  return gtf


def filter_protein_coding(
    gtf: pd.DataFrame, include_gene_entries: bool = False
) -> pd.DataFrame:
  """Filter GTF entries to only protein-coding genes.

  Args:
    gtf: pd.DataFrame of GENCODE GTF entries. This data frame must contain a
      column named 'transcript_type' or 'transcript_biotype'.
    include_gene_entries: Whether to include gene entries in addition to
      transcript entries.

  Returns:
    pd.DataFrame of GENCODE GTF entries subset to rows with protein-coding
    genes.
  """
  if include_gene_entries:
    if 'gene_type' in gtf.columns:
      gtf = gtf[gtf.gene_type == TranscriptType.PROTEIN_CODING.value]
    else:
      raise ValueError('gene_type not in gtf.')
  else:
    gtf = filter_transcript_type(gtf, (TranscriptType.PROTEIN_CODING,))
  return gtf


def filter_to_longest_transcript(
    gtf: pd.DataFrame,
) -> pd.DataFrame:
  """Filter GTF entries to only the longest transcript per gene.

  Args:
    gtf: pd.DataFrame of GENCODE GTF entries. Must contain columns 'Feature',
      'End', 'Start', 'gene_id', and 'transcript_id'.

  Returns:
    pd.DataFrame of GENCODE GTF entries subset to rows with the longest
    transcript per gene.
  """
  lengths = gtf[gtf['Feature'] == 'transcript'].reset_index(drop=True)
  lengths['transcript_length'] = lengths['End'] - lengths['Start'] + 1

  # Identify longest transcripts per gene_id.
  longest_transcripts = lengths.loc[
      lengths.groupby('gene_id')['transcript_length'].idxmax()
  ]

  return gtf[gtf['transcript_id'].isin(longest_transcripts['transcript_id'])]


def filter_transcript_support_level(
    gtf: pd.DataFrame,
    transcript_support_levels: str | Sequence[str],
) -> pd.DataFrame:
  """Filter GTF to only transcripts with specific GENCODE support levels.

  As documented in the [Ensembl
  glossary](https://www.ensembl.org/Help/Glossary),
  the transcript support level (TSL) indicates the degree of evidence that was
  used to construct the transcript.

  As taken from the glossary, the levels are:

  | Transcript support level | Description |  |
  |---|---|---|
  | 1 | A transcript where all splice junctions are supported by at least one
  non-suspect mRNA. |
  | 2 | A transcript where the best supporting mRNA is flagged as suspect or the
  support is from multiple ESTs |
  | 3 | A transcript where the only support is from a single EST |
  | 4 | A transcript where the best supporting EST is flagged as suspect |
  | 5 | A transcript where no single transcript supports the model structure. |
  | NA | A transcript that was not analysed for TSL. |

  Args:
    gtf: pd.DataFrame of GENCODE GTF entries. Must contain column
      'transcript_support_level'.
    transcript_support_levels: List of valid transcript support levels to use
      for filtering. This must be a subset of ['1', '2', '3', '4', '5']. Can
      also be single string.

  Returns:
    pd.DataFrame exactly as provided, but subset to rows with the specified
    support level(s).

  Transcripts are scored by GENCODE according to how well mRNA and EST
  alignments
  match over its full length. Valid levels are:
  '1': All splice junctions of the transcript are supported by at least one
  non-suspect mRNA.
  '2': The best supporting mRNA is flagged as suspect or the support is from
  multiple ESTs.
  '3': The only support is from a single EST.
  '4': The best supporting EST is flagged as suspect.
  '5': No single transcript supports the model structure.
  'NA': The transcript was not analyzed (not supported by this filter function).

  See GENCODE GTF format documentation for further details:
  https://www.gencodegenes.org/pages/data_format.html
  """
  if isinstance(transcript_support_levels, str):
    transcript_support_levels = list(transcript_support_levels)

  supported_tsls = {'1', '2', '3', '4', '5'}
  if not set(transcript_support_levels).issubset(supported_tsls):
    raise ValueError(
        f'transcript_support_level must be one of {supported_tsls}, but was'
        f' {transcript_support_levels}'
    )
  return gtf[gtf.transcript_support_level.isin(transcript_support_levels)]


def upgrade_annotation_ids(
    old_ids: pd.Series, new_ids: pd.Series, patchless: bool = False
) -> pd.Series:
  """Upgrade or add transcript id patch version to Ensembl IDs.

  This function works by

  1. Dropping the patch version from `old_ids` and `new_ids`
  2. Merging the two on the patch-less ids.
  3. Returning the result of the merge as a pd.Series, with the 'old_ids' as
  the index and the 'new_ids' as the values.

  Ensembl patch versions have two formats: ENST####.<patch>_PAR_Y or
  ENST####.<patch>. Both are handled.

  The function will raise a ValueError if either `old_ids` or `new_ids` result
  in duplicates after dropping the patch version.

  Examples:
  * If the old ids are ENST00010.1 and the new ids are ENST00010.3,
  then the mapping will be ENST00010.1 -> ENST00010.3.
  * If the old ids are ENST00010 and the new ids are ENST00010.3, then the
  mapping will be ENST00010 -> ENST00010.3.

  Args:
    old_ids: A pd.Series of Ensembl transcript or gene ids with older or missing
      version/patch numbers. The index of the series is ignored.
    new_ids: A pd.Series of transcript or gene ids with newer version/patch
      numbers. The index of the series is ignored.
    patchless: whether old_ids are missing patch.

  Returns:
    A pd.Series, with the 'old_ids' as the index and the 'new_ids' as the
    values.
  """
  new_ids = new_ids.drop_duplicates()

  def drop_version(x):
    """Drop the patch version from an Ensembl ID."""
    if not x.str.contains('.', regex=False).all():
      raise ValueError('All ids need to contain the patch version.')

    id_split = x.str.partition('.')

    # Retain anything after _ such as PAR_Y for ENST####.<patch>_PAR_Y.
    return id_split[0] + id_split[2].str.partition('_')[2]

  old_ids_nopatch = old_ids if patchless else drop_version(old_ids)
  new_ids_nopatch = drop_version(new_ids)
  assert (
      not old_ids_nopatch.duplicated().any()
  ), 'old_ids not unique without version'
  assert (
      not new_ids_nopatch.duplicated().any()
  ), 'new_ids not unique without version'
  df = pd.merge(
      pd.DataFrame({'old': old_ids.values, 'no_version': old_ids_nopatch}),
      pd.DataFrame({
          'new': new_ids.values,
          'no_version': new_ids_nopatch,
      }),
      on='no_version',
      how='left',
  )
  return pd.Series(
      df.set_index('old').loc[old_ids].new.values, index=old_ids.index
  )


def get_gene_interval(
    gtf: pd.DataFrame,
    gene_symbol: str | None = None,
    gene_id: str | None = None,
) -> genome.Interval:
  """Returns a stranded `genome.Interval` given a gene identifier.

  Either gene_symbol or gene_id must be set, but not both.

  Args:
    gtf: pd.DataFrame of GENCODE GTF entries. Must contain columns 'Feature',
      'gene_name', 'gene_id', 'Chromosome', 'Start', 'End', and 'Strand'.
    gene_symbol: A gene name or gene symbol (e.g., 'EGFR', 'TNF', 'TP53')
    gene_id: An Ensembl gene ID, which can be patched (e.g.
      'ENSG00000141510.17') or unpatched (e.g., 'ENSG00000141510').

  Raises:
    ValueError: If neither or both gene_symbol and gene_id are set, or if no
      interval or multiple intervals are found for the given gene identifier.
  """
  if sum(x is not None for x in [gene_symbol, gene_id]) != 1:
    raise ValueError('Exactly one of gene_symbol or gene_id must be set.')

  interval_info = pd.DataFrame()
  if gene_symbol:
    interval_info = gtf[
        (gtf['Feature'] == 'gene')
        & (gtf['gene_name'].str.upper() == gene_symbol.upper())
    ]

  elif gene_id:
    # TODO: b/377291290 - just upstream the unpatching to the GTF loading.
    if '.' not in gene_id:
      gene_id_unpatched = gtf['gene_id'].str.split('.', expand=True)[0]
      interval_info = gtf[
          (gtf['Feature'] == 'gene') & (gene_id_unpatched == gene_id)
      ]
    else:
      interval_info = gtf[
          (gtf['Feature'] == 'gene') & (gtf['gene_id'] == gene_id)
      ]

  passed_id = gene_symbol or gene_id
  if interval_info.shape[0] == 0:
    raise ValueError(f'No interval found for gene "{passed_id}".')
  elif interval_info.shape[0] > 1:
    raise ValueError(f'Multiple intervals found for gene "{passed_id}".')
  interval_info = interval_info.iloc[0]

  return genome.Interval(
      chromosome=interval_info['Chromosome'],
      start=interval_info['Start'],
      end=interval_info['End'],
      strand=interval_info['Strand'],
      name=passed_id,
  )
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import gene_annotation
import numpy as np
import pandas as pd


class ExtractTSSTest(absltest.TestCase):

  def test_extract_tss(self):
    gtf = pd.DataFrame({
        'Start': [101, 102, 103, 0],
        'End': [200, 200, 200, 107],
        'Strand': ['+', '+', '+', '-'],
        'transcript_id': ['T1', 'T2', 'T2', 'T4'],
    })
    gtf['Feature'] = 'transcript'
    tss = gene_annotation.extract_tss(gtf)
    self.assertSequenceEqual(list(tss.Start), [101, 102, 103, 107])
    self.assertSequenceEqual(list(tss.End), [101, 102, 103, 107])
    self.assertSequenceEqual(list(tss.Strand), list(gtf.Strand))
    self.assertSequenceEqual(list(tss.transcript_id), list(gtf.transcript_id))


class UpgradeAnnotationIdsTest(absltest.TestCase):

  def test_upgrade_annotation_ids(self):
    old_ids = ['T1.1', 'T2.2', 'T3.3', 'T3.3_PAR_Y']
    new_ids = ['T0.3', 'T1.2', 'T2.2', 'T3.1', 'T3.4_PAR_Y', 'T4.2']
    upgrade_ids = gene_annotation.upgrade_annotation_ids(
        pd.Series(old_ids), pd.Series(new_ids)
    )
    self.assertSequenceEqual(
        list(upgrade_ids), ['T1.2', 'T2.2', 'T3.1', 'T3.4_PAR_Y']
    )

  def test_upgrade_annotation_ids_missing(self):
    old_ids = ['T1.1', 'T2.2', 'T3.3_PAR_Y']
    new_ids = ['T1.2', 'T2.2']
    upgrade_ids = gene_annotation.upgrade_annotation_ids(
        pd.Series(old_ids), pd.Series(new_ids)
    )
    self.assertSequenceEqual(list(upgrade_ids), ['T1.2', 'T2.2', np.nan])

  def test_upgrade_annotation_ids_missing_patch(self):
    old_ids = ['T1.1', 'T2', 'T3.3_PAR_Y']
    new_ids = ['T1.2', 'T2.2']
    with self.assertRaises(ValueError):
      gene_annotation.upgrade_annotation_ids(
          pd.Series(old_ids), pd.Series(new_ids)
      )

  def test_upgrade_annotation_ids_not_unique(self):
    old_ids = ['T1.1', 'T2.1', 'T2.2', 'T3.3_PAR_Y']
    new_ids = ['T1.2', 'T2.2']
    with self.assertRaises(AssertionError):
      gene_annotation.upgrade_annotation_ids(
          pd.Series(old_ids), pd.Series(new_ids)
      )

  def test_upgrade_annotation_ids_patchless(self):
    old_ids = ['T1', 'T2', 'T3', 'T3PAR_Y']
    new_ids = ['T0.3', 'T1.2', 'T2.2', 'T3.1', 'T3.4_PAR_Y', 'T4.2']
    upgrade_ids = gene_annotation.upgrade_annotation_ids(
        pd.Series(old_ids), pd.Series(new_ids), True
    )
    self.assertSequenceEqual(
        list(upgrade_ids), ['T1.2', 'T2.2', 'T3.1', 'T3.4_PAR_Y']
    )


class GetGeneIntervalTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(gene_symbol='TP53'),
      dict(gene_symbol='tp53'),  # Should handle gene symbol case differences.
      dict(gene_symbol='EGFR'),
      dict(gene_symbol='TNF'),
      dict(gene_id='ENSG01.1'),
      dict(gene_id='ENSG01'),
  ])
  def test_get_gene_interval(self, gene_symbol=None, gene_id=None):
    gtf = pd.DataFrame({
        'gene_id': ['ENSG01.1', 'ENSG02.2', 'ENSG03.1'],
        'gene_name': ['TP53', 'EGFR', 'TNF'],
        'Chromosome': ['chr1', 'chr2', 'chr3'],
        'Start': [101, 150, 101],
        'End': [200, 200, 200],
        'Strand': ['+', '+', '-'],
        'Feature': 'gene',
    })
    interval = gene_annotation.get_gene_interval(
        gtf=gtf, gene_symbol=gene_symbol, gene_id=gene_id
    )
    self.assertIsNotNone(interval)

  @parameterized.parameters([
      dict(
          gene_symbol='FOO',
          gene_id=None,
          expected_error='No interval found for gene "FOO".',
      ),
      dict(
          gene_id='BAR',
          gene_symbol=None,
          expected_error='No interval found for gene "BAR".',
      ),
      dict(
          gene_id=None,
          gene_symbol=None,
          expected_error='Exactly one of gene_symbol or gene_id must be set.',
      ),
      dict(
          gene_id='ENSG01.1',
          gene_symbol=None,
          expected_error='Multiple intervals found for gene "ENSG01.1".',
      ),
  ])
  def test_invalid_gene_raises_error(
      self, gene_symbol, gene_id, expected_error
  ):
    gtf = pd.DataFrame({
        'gene_id': ['ENSG01.1', 'ENSG01.1', 'ENSG03.1'],
        'gene_name': ['TP53', 'EGFR', 'TNF'],
        'Chromosome': ['chr1', 'chr2', 'chr3'],
        'Start': [101, 150, 101],
        'End': [200, 200, 200],
        'Strand': ['+', '+', '-'],
        'Feature': 'gene',
    })
    with self.assertRaisesRegex(ValueError, expected_error):
      gene_annotation.get_gene_interval(
          gtf=gtf, gene_symbol=gene_symbol, gene_id=gene_id
      )


class FilterGTFTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Gene A has 3 transcripts, A1, A2, A3. A1 and A3 are the same length but
    # the first should be returned.
    # Gene B has 1 transcript, B1. It is the max length transcript due to being
    # the only one.
    # Gene C has 2 transcripts, C1, C2. C1 is the max length transcript.
    self.gtf = pd.DataFrame({
        'gene_id': ['A', 'A', 'A', 'B', 'C', 'C'],
        'transcript_id': ['A1', 'A2', 'A3', 'B1', 'C1', 'C2'],
        'Start': [101, 150, 101, 300, 500, 515],
        'End': [200, 200, 200, 420, 560, 560],
        'Strand': ['+', '+', '+', '-', '-', '-'],
        'Feature': 'transcript',
        'transcript_support_level': ['1', '2', '3', '1', '1', '2'],
    })

  def test_filter_to_longest_transcript(self):
    longest_transcript_gtf = gene_annotation.filter_to_longest_transcript(
        self.gtf
    )
    self.assertSequenceEqual(
        list(longest_transcript_gtf.transcript_id), ['A1', 'B1', 'C1']
    )

  @parameterized.parameters([
      dict(
          support_level=['1'],
          expected=['A1', 'B1', 'C1'],
      ),
      dict(
          support_level='1',
          expected=['A1', 'B1', 'C1'],
      ),
      dict(
          support_level=['1', '2'],
          expected=['A1', 'A2', 'B1', 'C1', 'C2'],
      ),
  ])
  def test_filter_transcript_support_level(self, support_level, expected):
    support_level1_gtf = gene_annotation.filter_transcript_support_level(
        self.gtf, support_level
    )
    self.assertSequenceEqual(list(support_level1_gtf.transcript_id), expected)

  def test_filter_transcript_support_level_invalid(self):
    # Test expected error if any invalid support level is requested.
    with self.assertRaises(ValueError):
      gene_annotation.filter_transcript_support_level(self.gtf, ['1', '6'])


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for working with genome-related objects such as intervals."""

import collections
from collections.abc import Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import enum
import re
import sys
from typing import Any

from alphagenome.protos import dna_model_pb2
import numpy as np
from typing_extensions import Self

STRAND_POSITIVE = '+'  # Also called forward strand, 5'->3' direction.
STRAND_NEGATIVE = '-'  # Also called negative strand, 3'->5' direction.
STRAND_UNSTRANDED = '.'
STRAND_OPTIONS = (STRAND_POSITIVE, STRAND_NEGATIVE, STRAND_UNSTRANDED)
_INTERVAL_START_END_REGEX = re.compile(r'(-?\d+)-(-?\d+)')
VALID_VARIANT_BASES = frozenset('ACGTN')


class Strand(enum.IntEnum):
  """Represents the strand of a DNA sequence.

  This enum defines the possible strands for a DNA sequence:

    * `POSITIVE`:  The forward strand (5' to 3').
    * `NEGATIVE`: The reverse strand (3' to 5').
    * `UNSTRANDED`:  The strand is not specified.
  """

  POSITIVE = enum.auto()
  NEGATIVE = enum.auto()
  UNSTRANDED = enum.auto()

  def __str__(self):
    match self:
      case Strand.POSITIVE:
        return STRAND_POSITIVE
      case Strand.NEGATIVE:
        return STRAND_NEGATIVE
      case Strand.UNSTRANDED:
        return STRAND_UNSTRANDED

  @classmethod
  def from_str(cls, strand: str) -> Self:
    match strand:
      case '+':
        return cls.POSITIVE
      case '-':
        return cls.NEGATIVE
      case '.':
        return cls.UNSTRANDED
      case _:
        raise ValueError(f'Strand needs to be in {STRAND_OPTIONS}')

  def to_proto(self) -> dna_model_pb2.Strand:
    match self:
      case Strand.POSITIVE:
        return dna_model_pb2.Strand.STRAND_POSITIVE
      case Strand.NEGATIVE:
        return dna_model_pb2.Strand.STRAND_NEGATIVE
      case Strand.UNSTRANDED:
        return dna_model_pb2.Strand.STRAND_UNSTRANDED

  @classmethod
  def from_proto(cls, strand: dna_model_pb2.Strand) -> Self:
    match strand:
      case dna_model_pb2.Strand.STRAND_POSITIVE:
        return cls.POSITIVE
      case dna_model_pb2.Strand.STRAND_NEGATIVE:
        return cls.NEGATIVE
      case dna_model_pb2.Strand.STRAND_UNSTRANDED:
        return cls.UNSTRANDED
      case _:
        raise ValueError(f'Strand needs to be in {STRAND_OPTIONS}')


PYRANGES_INTERVAL_COLUMNS = ('Chromosome', 'Start', 'End', 'Strand', 'Name')


@dataclasses.dataclass(order=True)
class Interval:
  """Represents a genomic interval.

  A genomic interval is a region on a chromosome defined by a start and end
  position. This class provides methods for manipulating and comparing
  intervals, and for calculating coverage and overlap.

  Attributes:
    chromosome: The chromosome name (e.g., 'chr1', '1').
    start: The 0-based start position.
    end: The 0-based end position (must be greater than or equal to start).
    strand: The strand of the interval ('+', '-', or '.'). Defaults to '.'
      (unstranded).
    name: An optional name for the interval.
    info: An optional dictionary to store additional information.
    negative_strand: True if the interval is on the negative strand, False
      otherwise.
    width: The width of the interval (end - start).
  """

  chromosome: str
  start: int
  end: int
  strand: str = STRAND_UNSTRANDED
  name: str = dataclasses.field(default='', compare=False, hash=False)
  info: dict[str, Any] = dataclasses.field(
      default_factory=dict, repr=False, compare=False, hash=False
  )

  def __post_init__(self):
    if isinstance(self.start, (np.int32, np.int64)):
      self.start = int(self.start)
    if isinstance(self.end, (np.int32, np.int64)):
      self.end = int(self.end)
    if self.end < self.start:
      raise ValueError('end < start. Interval: ' + str(self))
    if self.strand not in STRAND_OPTIONS:
      raise ValueError(
          f'Strand needs to be in {STRAND_OPTIONS}, found {self.strand}.'
      )

  @property
  def negative_strand(self) -> bool:
    """Returns True if interval is on the negative strand, False otherwise."""
    return self.strand == STRAND_NEGATIVE

  @property
  def width(self) -> int:
    """Returns the width of the interval."""
    return self.end - self.start

  def copy(self) -> Self:
    """Returns a deep copy of the interval."""
    return copy.deepcopy(self)

  def __str__(self) -> str:
    """Returns a string representation of the interval."""
    return f'{self.chromosome}:{self.start}-{self.end}:{self.strand}'

  @classmethod
  def from_str(cls, string: str) -> Self:
    """Creates an Interval from a string (e.g., 'chr1:100-200:+')."""
    chromosome, interval, *strand = string.split(':', maxsplit=2)
    if strand:
      strand = strand[0]
    else:
      strand = STRAND_UNSTRANDED
    # Get start and end from the interval string.
    match = _INTERVAL_START_END_REGEX.fullmatch(interval)
    if match:
      start, end = int(match.group(1)), int(match.group(2))
    else:
      raise ValueError(f'Invalid interval: {string}')
    return cls(
        chromosome=chromosome, start=int(start), end=int(end), strand=strand
    )

  def to_proto(self) -> dna_model_pb2.Interval:
    """Converts the interval to a protobuf message."""
    return dna_model_pb2.Interval(
        chromosome=self.chromosome,
        start=self.start,
        end=self.end,
        strand=Strand.from_str(self.strand).to_proto(),
    )

  @classmethod
  def from_proto(cls, proto: dna_model_pb2.Interval) -> Self:
    """Creates an Interval from a protobuf message."""
    return cls(
        chromosome=proto.chromosome,
        start=proto.start,
        end=proto.end,
        strand=str(Strand.from_proto(proto.strand)),
    )

  def to_interval_dict(self) -> dict[str, str | int]:
    """Converts the interval to a dictionary."""
    return dict(
        chrom=self.chromosome,
        start=self.start,
        end=self.end,
        strand=self.strand,
    )

  @classmethod
  def from_interval_dict(cls, interval: Mapping[str, str | int]) -> Self:
    """Creates an Interval from a dictionary."""
    return cls(
        chromosome=str(interval['chrom']),
        start=int(interval['start']),
        end=int(interval['end']),
        strand=str(interval.get('strand', STRAND_UNSTRANDED)),
    )

  @classmethod
  def from_pyranges_dict(
      cls, row: Mapping[str, Any], ignore_info: bool = False
  ) -> 'Interval':
    """Creates an Interval from a pyranges-like dictionary.

    This method constructs an `Interval` object from a dictionary that follows
    the pyranges format, such as a row from a :class:`pandas.DataFrame`
    converted to a dict.

    The dictionary should have the following keys:

      * 'Chromosome': The chromosome name.
      * 'Start': The start position.
      * 'End': The end position.
      * 'Strand': The strand (optional, defaults to unstranded).
      * 'Name': The interval name (optional).

    Any other keys in the dictionary will be added to the `info` attribute of
    the `Interval` object, unless `ignore_info` is set to True.

    Args:
      row: A dictionary containing interval data.
      ignore_info: If True, any keys in the dictionary that are not part of the
        standard pyranges columns ('Chromosome', 'Start', 'End', 'Strand',
        'Name') will not be added to the `info` attribute.

    Returns:
      An `Interval` object created from the input dictionary.
    """
    if ignore_info:
      info = {}
    else:
      info = {
          k: v for k, v in row.items() if k not in PYRANGES_INTERVAL_COLUMNS
      }

    return cls(
        chromosome=str(row['Chromosome']),
        start=int(row['Start']),
        end=int(row['End']),
        strand=str(row.get('Strand', STRAND_UNSTRANDED)),
        name=str(row.get('Name', '')),
        info=info,
    )

  def to_pyranges_dict(self) -> dict[str, int | str]:
    """Converts the interval to a pyranges-like dictionary."""
    return {
        'Chromosome': self.chromosome,
        'Start': self.start,
        'End': self.end,
        'Name': self.name,
        'Strand': self.strand,
        **self.info,
    }

  def swap_strand(self) -> Self:
    """Swaps the strand of the interval."""
    obj = self.copy()
    if obj.strand == STRAND_POSITIVE:
      obj.strand = STRAND_NEGATIVE
    elif obj.strand == STRAND_NEGATIVE:
      obj.strand = STRAND_POSITIVE
    elif obj.strand == STRAND_UNSTRANDED:
      raise ValueError('Cannot swap unstranded intervals.')
    return obj

  def as_unstranded(self) -> Self:
    """Returns an unstranded copy of the interval."""
    obj = self.copy()
    obj.strand = STRAND_UNSTRANDED
    return obj

  def within_reference(self, reference_length: int = sys.maxsize) -> bool:
    """Checks if the interval is within the valid reference range."""
    return self.start >= 0 and self.end <= reference_length

  def truncate(self, reference_length: int = sys.maxsize) -> Self:
    """Truncates the interval to fit within the valid reference range."""
    obj = self.copy()
    if reference_length <= 0:
      raise ValueError('Reference length should be larger than 0.')
    if self.within_reference(reference_length):
      return obj
    else:
      obj.start = max(self.start, 0)
      obj.end = min(self.end, reference_length)
      return obj

  def center(self, use_strand: bool = True) -> int:
    """Computes the center of the interval.

    For intervals with an odd width, the center is rounded down to the nearest
    integer.

    If `use_strand` is True and the interval is on the negative strand, the
    center is calculated differently to maintain consistency when stacking
    sequences from different intervals oriented in the forward strand direction.
    This ensures that the relative distance between the interval's upstream
    boundary and its center is preserved.

    Args:
      use_strand: If True, the strand of the interval is considered when
        calculating the center.

    Returns:
      The integer representing the center position of the interval.

    Examples:
      >>> Interval('1', 1, 3, '+').center()
      2
      >>> Interval('1', 1, 3, '-').center()  # Strand doesn't matter.
      2
      >>> Interval('1', 1, 4, '+').center()
      3
      >>> Interval('1', 1, 4, '-').center()
      2
      >>> Interval('1', 1, 4, '-').center()
      2
      >>> Interval('1', 1, 4, '+').center(use_strand=False)
      3
      >>> Interval('1', 1, 2, '-').center()
      1
    """
    center = (self.start + self.end) // 2
    if use_strand and self.negative_strand:
      return center
    else:
      return center + self.width % 2

  def shift(self, offset: int, use_strand: bool = True) -> Self:
    """Shifts the interval by the given offset.

    Args:
      offset: The amount to shift the interval.
      use_strand: If True, the shift direction is reversed for negative strand
        intervals.

    Returns:
      A new shifted interval.
    """
    obj = self.copy()
    if use_strand and self.negative_strand:
      offset = -offset
    obj.start = self.start + offset
    obj.end = self.end + offset
    return obj

  def boundary_shift(
      self, start_offset: int = 0, end_offset: int = 0, use_strand: bool = True
  ) -> Self:
    """Extends or shrinks the interval by adjusting the positions with padding.

    Args:
      start_offset: The amount to shift the start position.
      end_offset: The amount to shift the end position.
      use_strand: If True, the offsets are applied in reverse for negative
        strand intervals.

    Returns:
      A new interval with adjusted boundaries.
    """
    return self.pad(-start_offset, end_offset, use_strand=use_strand)

  def pad(
      self, start_pad: int, end_pad: int, *, use_strand: bool = True
  ) -> Self:
    """Pads the interval by adding the specified padding to the start and end.

    Args:
      start_pad: The amount of padding to add to the start.
      end_pad: The amount of padding to add to the end.
      use_strand: If True, padding is applied in reverse for negative strand
        intervals.

    Returns:
      A new padded interval.
    """
    obj = self.copy()
    obj.pad_inplace(start_pad, end_pad, use_strand=use_strand)
    return obj

  def pad_inplace(
      self, start_pad: int, end_pad: int, *, use_strand: bool = True
  ):
    """Pads the interval in place by adding padding to the start and end.

    Args:
      start_pad: The amount of padding to add to the start.
      end_pad: The amount of padding to add to the end.
      use_strand: If True, padding is applied in reverse for negative strand
        intervals.
    """
    if use_strand and self.strand == '-':
      start_pad, end_pad = end_pad, start_pad
    self.start -= start_pad
    self.end += end_pad
    if self.width < 0:
      raise ValueError('Resulting interval has negative length')

  def resize(self, width: int, use_strand: bool = True) -> Self:
    """Resizes the interval to a new width, centered around the original center.

    Args:
      width: The new width of the interval.
      use_strand: If True, resizing considers the strand orientation.

    Returns:
      A new resized interval.
    """
    obj = self.copy()
    obj.resize_inplace(width, use_strand)
    return obj

  def resize_inplace(self, width: int, use_strand: bool = True) -> None:
    """Resizes the interval in place, centered around the original center.

    Args:
      width: The new width of the interval.
      use_strand: If True, resizing considers the strand orientation.
    """
    if width < 0:
      raise ValueError(f'Width needs to be > 0. Found: {width}.')

    if width is None or self.width == width:
      return

    center = self.center()
    if use_strand and self.negative_strand:
      self.start = center - width // 2
      self.end = center + (width + 1) // 2
    else:
      self.start = center - (width + 1) // 2
      self.end = center + width // 2
    assert self.width == width

  def overlaps(self, interval: Self) -> bool:
    """Checks if this interval overlaps with another interval."""
    return (
        self.chromosome == interval.chromosome
        and self.start < interval.end
        and interval.start < self.end
    )

  def contains(self, interval: Self) -> bool:
    """Checks if this interval completely contains another interval."""
    return (
        self.chromosome == interval.chromosome
        and self.start <= interval.start
        and self.end >= interval.end
    )

  def intersect(self, interval: Self) -> Self | None:
    """Returns the intersection of this interval with another interval."""
    output = self.copy()
    if not self.overlaps(interval):
      return None
    output.start = max(self.start, interval.start)
    output.end = min(self.end, interval.end)
    return output

  def coverage(
      self, intervals: Sequence[Self], *, bin_size: int = 1
  ) -> np.ndarray:
    """Computes coverage track from sequence of intervals overlapping interval.

    This method calculates the coverage of this interval by a set of other
    intervals. The coverage is defined as the number of intervals that overlap
    each position within this interval.

    The `bin_size` parameter allows you to bin the coverage into equal-sized
    windows. This can be useful for summarizing coverage over larger regions.
    If `bin_size` is 1, the coverage is calculated at single-base resolution.

    Args:
      intervals: A sequence of `Interval` objects that may overlap this
        interval.
      bin_size: The size of the bins used to calculate coverage. Must be a
        positive integer that divides the width of the interval.

    Returns:
      A 1D numpy array representing the coverage track. The length of the array
      is `self.width // bin_size`. Each element in the array represents the
      summed coverage within the corresponding bin.

    Raises:
      ValueError: If `bin_size` is not a positive integer or if the interval
        width is not divisible by `bin_size`.
    """
    if bin_size <= 0:
      raise ValueError('bin_size needs to be larger or equal to 1.')
    if self.width % bin_size != 0:
      raise ValueError(
          f'interval width {self.width} needs to be divisible '
          f'by bin_size {bin_size}.'
      )
    output = np.zeros((self.width,), dtype=np.int32)
    for interval in intervals:
      if not self.overlaps(interval):
        continue
      relative_start = max(interval.start - self.start, 0)
      relative_end = min(interval.end - self.start, self.width)
      output[relative_start:relative_end] += 1
    if bin_size > 1:
      return output.reshape((self.width // bin_size, bin_size)).sum(axis=-1)
    else:
      return output

  def overlap_ranges(
      self,
      intervals: Sequence[Self],
  ) -> np.ndarray:
    """Returns overlapping ranges from intervals overlapping this interval.

    Args:
      intervals: Sequence of candidate intervals to test for overlap.

    Returns:
      2D numpy array indicating the start and end of the overlapping ranges.
    """
    output = []
    for interval in intervals:
      if not self.overlaps(interval):
        continue
      relative_start = max(interval.start - self.start, 0)
      relative_end = min(interval.end - self.start, self.width)
      output.append([relative_start, relative_end])

    return (
        np.asarray(output, dtype=np.int32)
        if output
        else np.empty((0, 2), dtype=np.int32)
    )

  def binary_mask(
      self, intervals: Sequence[Self], bin_size: int = 1
  ) -> np.ndarray:
    """Boolean mask True if any interval overlaps the bin: coverage > 0."""
    return self.coverage(intervals, bin_size=bin_size) > 0

  def coverage_stranded(
      self, intervals: Sequence[Self], *, bin_size: int = 1
  ) -> np.ndarray:
    """Computes a coverage track from intervals overlapping this interval.

    This method considers the strand information of both self and intervals.

    Args:
      intervals: Sequence of intervals possibly overlapping self.
      bin_size: Resolution at which to bin the output coverage track. Coverage
        within each bin (if larger than 1) will be summarized using sum().

    Returns:
      Numpy array of shape (self.width // bin_size, 2) where output[:, 0]
      represents coverage for intervals on the same strand as self and
      output[:, 1] represents coverage of intervals on the opposite strand.
    """
    # Split intervals based on strand.
    forward_intervals = []
    reverse_intervals = []
    for interval in intervals:
      if interval.negative_strand:
        reverse_intervals.append(interval)
      else:
        forward_intervals.append(interval)

    coverage = np.stack(
        [
            self.coverage(forward_intervals, bin_size=bin_size),
            self.coverage(reverse_intervals, bin_size=bin_size),
        ],
        axis=-1,
    )
    if self.negative_strand:
      return coverage[::-1, ::-1]
    else:
      return coverage

  def binary_mask_stranded(
      self, intervals: Sequence[Self], bin_size: int = 1
  ) -> np.ndarray:
    """Boolean mask True if any interval overlaps the bin: coverage > 0."""
    return self.coverage_stranded(intervals, bin_size=bin_size) > 0


_DEFAULT_REGEX = re.compile(r'(chr(?:X|Y|M|\d+)):(\d+):([ACGTN]*)>([ACGTN]*)')
_GTEX_REGEX = re.compile(
    r'(chr(?:X|Y|M|\d+))_(\d+)_([ACGTN]*)_([ACGTN]*)_?[a-zA-Z0-9]*'
)
_OPEN_TARGETS_REGEX = re.compile(r'((?:X|Y|M|\d+))_(\d+)_([ACGTN]*)_([ACGTN]*)')
_OPEN_TARGETS_BIGQUERY_REGEX = re.compile(
    r'((?:X|Y|M|\d+)):(\d+):([ACGTN]*):([ACGTN]*)'
)
_GNOMAD_REGEX = re.compile(r'((?:X|Y|M|\d+))-(\d+)-([ACGTN]*)-([ACGTN]*)')


class VariantFormat(enum.Enum):
  """A format for parsing a string into a Variant object.

  This is used to convert from a string to a formal Variant object.
  Note that it does not perform any validation (e.g. it does not verify that the
  reference allele corresponds to the reference genome or that the
  position is valid).

  Example formats:
    DEFAULT: chr22:1024:A>C
    GTEX: chr22_1024_A_C_b38 (build suffix is optional)
    OPEN_TARGETS: 22_1024_A_C (chr prefix is omitted)
    OPEN_TARGETS_BIGQUERY: 22:1024:A:C (chr prefix is omitted)
    GNOMAD: 22-1024-A-C (chr prefix is omitted)
  """

  DEFAULT = 'default'
  GTEX = 'gtex'
  OPEN_TARGETS = 'open_targets'
  OPEN_TARGETS_BIGQUERY = 'open_targets_bigquery'
  GNOMAD = 'gnomad'

  def to_regex(self) -> re.Pattern[str]:
    """Returns a regular expression for the variant format."""
    match self:
      case VariantFormat.DEFAULT:
        return _DEFAULT_REGEX
      case VariantFormat.GTEX:
        return _GTEX_REGEX
      case VariantFormat.OPEN_TARGETS:
        return _OPEN_TARGETS_REGEX
      case VariantFormat.OPEN_TARGETS_BIGQUERY:
        return _OPEN_TARGETS_BIGQUERY_REGEX
      case VariantFormat.GNOMAD:
        return _GNOMAD_REGEX


@dataclasses.dataclass
class Variant:
  """Represents a genomic variant/mutation.

  Differs from the Variant definition in a VCF file, which allows
  for multiple alternative bases and contains sample information. This
  `Variant` class does not include sample information or variant call
  quality information.

  Attributes:
    chromosome: The chromosome name (e.g., 'chr1', '1').
    position: The 1-based position of the variant on the chromosome.
    reference_bases: The reference base(s) at the variant position. Most
      frequently (not always!), these correspond to the sequence in the
      reference genome at positions: [position, ..., position +
      len(reference_bases) - 1]
    alternate_bases: The alternate base(s) that replace the reference. For
      example, if sequence='ACT', position=2, reference_bases='C',
      alternate_bases='TG', then the actual (alternate) sequence would be ATGT.
    name: An optional name for the variant (e.g., a dbSNP ID like rs206437).
    info: An optional dictionary for additional variant information.
  """

  chromosome: str
  position: int
  reference_bases: str
  alternate_bases: str
  name: str = dataclasses.field(default='', compare=False, hash=False)
  info: dict[str, Any] = dataclasses.field(
      default_factory=dict, repr=False, compare=False, hash=False
  )

  def __post_init__(self):
    """Validates the variant's position."""
    if self.position < 1:
      raise ValueError(f'Position has to be >=1. Found: {self.position}.')
    if not set(self.reference_bases).issubset(VALID_VARIANT_BASES):
      raise ValueError(
          f'Invalid reference bases: "{self.reference_bases}". Must only'
          ' contain "ACGTN".'
      )
    if not set(self.alternate_bases).issubset(VALID_VARIANT_BASES):
      raise ValueError(
          f'Invalid alternate bases: "{self.alternate_bases}". Must only'
          ' contain "ACGTN".'
      )

  def __str__(self):
    """Returns a string representation of the variant."""
    ref_alt = f'{self.reference_bases}>{self.alternate_bases}'
    return f'{self.chromosome}:{self.position}:{ref_alt}'

  def as_truncated_str(self, max_length: int = 50):
    """Truncates the variant str's ref and alt bases to the given max length."""

    def _truncate(s: str):
      if len(s) <= max_length:
        return s
      else:
        return s[: max_length // 2] + '...' + s[-max_length // 2 :]

    return (
        f'{self.chromosome}:{self.position}:'
        f'{_truncate(self.reference_bases)}>{_truncate(self.alternate_bases)}'
    )

  @property
  def start(self) -> int:
    """Returns the 0-based start position of the variant."""
    return self.position - 1

  @property
  def end(self) -> int:
    """Returns the 0-based end position of the variant."""
    return self.start + len(self.reference_bases)

  @property
  def reference_interval(self) -> Interval:
    """Returns an `Interval` for the variant's reference sequence."""
    return Interval(self.chromosome, self.start, self.end)

  def reference_overlaps(self, interval: Interval) -> bool:
    """Checks if the variant's reference overlaps with the interval."""
    return interval.overlaps(Interval(self.chromosome, self.start, self.end))

  def alternate_overlaps(self, interval: Interval) -> bool:
    """Checks if the variant's alternate overlaps with the interval."""
    return interval.overlaps(
        Interval(
            self.chromosome, self.start, self.start + len(self.alternate_bases)
        )
    )

  @property
  def is_snv(self) -> bool:
    """Return if the variant is a Single Nucleotide Variant (SNV)."""
    return len(self.reference_bases) == 1 and len(self.alternate_bases) == 1

  def copy(self) -> Self:
    """Returns a deep copy of the variant."""
    return copy.deepcopy(self)

  @classmethod
  def from_str(
      cls, string: str, variant_format: VariantFormat = VariantFormat.DEFAULT
  ) -> Self:
    """Creates a `Variant` from a string representation.

    Args:
      string: The string representation.
      variant_format: The format of the variant string. By default, this uses
        "chromosome:position:ref>alt" (for example, "chr1:1024:A>C"). See
        VariantFormat for alternate formatting options.

    Returns:
      A `Variant` object.
    """
    result = re.fullmatch(variant_format.to_regex(), string)
    if result is None:
      raise ValueError(f'Invalid format for variant string: {string}')

    chromosome, position, reference, alternate = result.groups()
    # Add chr prefix if not already present.
    if not chromosome.startswith('chr'):
      chromosome = f'chr{chromosome}'
    return cls(
        chromosome=chromosome,
        position=int(position),
        reference_bases=reference,
        alternate_bases=alternate,
    )

  def to_dict(self) -> dict[str, Any]:
    """Converts the variant to a dictionary."""
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, dictionary: Mapping[str, Any] | Self) -> Self:
    """Creates a `Variant` from a dictionary."""
    return cls(**dictionary)  # pytype: disable=bad-return-type

  def to_proto(self) -> dna_model_pb2.Variant:
    """Converts the variant to a protobuf message."""
    return dna_model_pb2.Variant(
        chromosome=self.chromosome,
        position=self.position,
        reference_bases=self.reference_bases,
        alternate_bases=self.alternate_bases,
    )

  @classmethod
  def from_proto(cls, variant: dna_model_pb2.Variant) -> Self:
    """Creates a `Variant` from a protobuf message."""
    return cls(
        chromosome=variant.chromosome,
        position=variant.position,
        reference_bases=variant.reference_bases,
        alternate_bases=variant.alternate_bases,
    )

  def split(self, anchor: int) -> tuple[Self | None, Self | None]:
    """Splits the variant into two at the anchor point.

    If the anchor point falls within the variant's reference sequence, the
    variant is split into two new variants: one upstream of the anchor and one
    downstream. If the anchor is outside the variant's reference sequence,
    the original variant is returned on the appropriate side, and None on the
    other.

    Example:
      position=       3
      ref:       ...[ A C ]...
      alt:       .....T G T C
      anchor=3         |
      returns:    (chr1:3:A>T, chr1:4:C>GTC)

    Args:
      anchor: The 0-based anchor point to split the variant.

    Returns:
      A tuple of the upstream and downstream variants. If the variant is only
      on one side of the anchorpoint, then None is returned.
    """
    if anchor <= self.start:
      return None, self.copy()
    elif anchor >= self.end:
      return self.copy(), None
    else:
      mid = anchor - self.start
      upstream, downstream = self.copy(), self.copy()
      upstream.reference_bases = self.reference_bases[:mid]
      upstream.alternate_bases = self.alternate_bases[:mid]

      downstream.position = anchor + 1
      downstream.reference_bases = self.reference_bases[mid:]
      downstream.alternate_bases = self.alternate_bases[mid:]
      return upstream, downstream


@dataclasses.dataclass
class Junction(Interval):
  """Represents a splice junction.

  A splice junction is a point in a pre-mRNA transcript where an intron is
  removed and exons are joined during RNA splicing. This class inherits from
  `Interval` and adds properties and methods specific to splice junctions.

  Attributes:
    chromosome: The chromosome name.
    start: The 0-based start position of the junction.
    end: The 0-based end position of the junction.
    strand: The strand of the junction ('+' or '-').
    name: An optional name for the junction.
    info: An optional dictionary to store additional information.
    k: An optional integer representing the number of reads supporting the
      splice junction.

  Raises:
    ValueError: If the strand is unstranded.
  """

  k: int | None = None

  def __post_init__(self):
    """Validates that the junction is stranded."""
    super().__post_init__()
    if self.strand == STRAND_UNSTRANDED:
      raise ValueError('Junctions must be stranded.')

  @property
  def acceptor(self) -> int:
    """Returns the acceptor site position."""
    return self.start if self.strand == STRAND_NEGATIVE else self.end

  @property
  def donor(self) -> int:
    """Returns the donor site position."""
    return self.end if self.strand == STRAND_NEGATIVE else self.start

  def dinucleotide_region(self) -> tuple[Interval, Interval]:
    """Returns the dinucleotide regions around acceptor and donor sites."""
    return (
        Interval(
            self.chromosome, self.start, self.start + 2, strand=self.strand
        ),
        Interval(self.chromosome, self.end - 2, self.end, strand=self.strand),
    )

  def acceptor_region(self, overhang: tuple[int, int] = (250, 250)) -> Interval:
    """Returns the region around the acceptor site with overhang."""
    return Interval(
        self.chromosome, self.acceptor, self.acceptor, strand=self.strand
    ).pad(start_pad=overhang[0], end_pad=overhang[1])

  def donor_region(self, overhang: tuple[int, int] = (250, 250)) -> Interval:
    """Returns the region around the donor site with overhang."""
    return Interval(
        self.chromosome, self.donor, self.donor, strand=self.strand
    ).pad(start_pad=overhang[0], end_pad=overhang[1])


def _split_intervals(
    intervals: Iterable[Interval], marker: int, bounds: list[tuple[int, int]]
):
  """Splits intervals into start and end points with markers."""
  for i in intervals:
    bounds.append((i.start, +marker))
    bounds.append((i.end, -marker))


def _group_by_chromosome(
    intervals: Iterable[Interval],
) -> dict[str, list[Interval]]:
  """Groups intervals by chromosome."""
  interval_map = collections.defaultdict(list)
  for i in intervals:
    interval_map[i.chromosome].append(i)
  return dict(interval_map)


def intersect_intervals(
    lhs: Iterable[Interval],
    rhs: Iterable[Interval],
    *,
    result_strand: str = '.',
) -> Iterator[Interval]:
  """Generates the intersection of two interval sets.

  Point ranges (width == 0) are considered to intersect any range which contains
  them.

  In these examples, the intersection is a point range (2,2)
  ```
      1  2  3  4
    ..|..|..|..|..
          <>        (start=2, end=2)
    ------->        (..., end=2)
  ```

  ```
      1  2  3  4
    ..|..|..|..|..
          <>        (start=2, end=2)
          <-------  (start=2, end=...)
  ```

  For consistency, this means that the following results in a point
  intersection:

  ```
      1  2  3  4
    ..|..|..|..|..
    ------->        (start=..., end=2)
          <-------  (start=2, end=...)
  ```

  Args:
    lhs: A set of intervals.
    rhs: A set of intervals.
    result_strand: The strand for the resulting intervals.

  Yields:
    The intersection of intervals. Overlapping intervals within either `lhs`
      or `rhs` are implicitly unioned.
  """

  def _intersect(lhs, rhs, chrom):
    """Calculates the intersection for a specific chromosome.

    Deconstructs two sets of intervals into (start, +k) and (end, -k) positions,
    where k is different for each set, then sorts all interval endpoints. By
    walking the sorted endpoints and accumulating the k's, we can work out when
    we enter or exit an interval from either set.

    This allows emitting intervals corresponding to the intersection, and with
    appropriate k's, detecting when we enter an interval in either set before
    exiting the previous.

    Args:
      lhs: The first list of `Interval` objects.
      rhs: The second list of `Interval` objects.
      chrom: The chromosome name.

    Yields:
      `Interval` objects representing the intersections.
    """
    bounds = []
    _split_intervals(lhs, 0x00001, bounds)
    _split_intervals(rhs, 0x10000, bounds)
    accum = 0
    start = None
    for pos, delta in sorted(bounds, key=lambda x: (x[0], -x[1])):
      old_accum = accum
      accum += delta
      if accum & 0xFFFF and accum & 0xFFFF0000:
        if start is None:
          start = pos
      elif old_accum & 0xFFFF and old_accum & 0xFFFF0000:
        yield Interval(chrom, start, pos, result_strand)
        start = None

  lhs = _group_by_chromosome(lhs)
  rhs = _group_by_chromosome(rhs)
  for chromosome in set(lhs) & set(rhs):
    yield from _intersect(lhs[chromosome], rhs[chromosome], chromosome)


def union_intervals(
    lhs: Iterable[Interval],
    rhs: Iterable[Interval],
    *,
    result_strand: str = '.',
) -> Iterator[Interval]:
  """Generates the union of two interval sets.

  Args:
    lhs: A non-overlapping set of intervals.
    rhs: A non-overlapping set of intervals.
    result_strand: The strand for the resulting intervals.

  Yields:
    The union of intervals. Any position covered by an interval in `lhs` or
    `rhs` is covered in the result.
  """

  def _union(lhs, rhs, chrom):
    """Calculates the union for a specific chromosome, analog of _intersect."""
    bounds = []
    _split_intervals(lhs, 0x00001, bounds)
    _split_intervals(rhs, 0x10000, bounds)
    accum = 0
    start = end = None
    for pos, delta in sorted(bounds, key=lambda x: (x[0], -x[1])):
      if accum == 0 and end is not None and end < pos:
        # Delay generating an interval until after the observed end point.
        # This merges abutting ranges.
        yield Interval(chrom, start, end, result_strand)
        start = end = None
      accum += delta
      if accum:
        if start is None:
          start = pos
      else:
        assert start is not None
        end = pos
    if end is not None:
      yield Interval(chrom, start, end, result_strand)

  lhs = _group_by_chromosome(lhs)
  rhs = _group_by_chromosome(rhs)
  for chromosome in set(lhs) | set(rhs):
    yield from _union(
        lhs.get(chromosome, []), rhs.get(chromosome, []), chromosome
    )


def merge_overlapping_intervals(
    intervals: Sequence[Interval],
) -> list[Interval]:
  """Merges overlapping intervals and returns a sorted list.

  Args:
    intervals: A sequence of intervals with the same strand.

  Returns:
    A new sorted list of merged intervals.
  """
  if not intervals:
    return []
  assert all(i.strand == intervals[0].strand for i in intervals)
  return list(union_intervals(intervals, [], result_strand=intervals[0].strand))
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import genome
from alphagenome.protos import dna_model_pb2
import numpy as np


class StrandTest(parameterized.TestCase):

  @parameterized.parameters(
      list(
          zip(
              genome.STRAND_OPTIONS,
              (
                  genome.Strand.POSITIVE,
                  genome.Strand.NEGATIVE,
                  genome.Strand.UNSTRANDED,
              ),
          )
      )
  )
  def test_from_str(self, strand_str, expected):
    strand = genome.Strand.from_str(strand_str)
    self.assertEqual(strand, expected)

  def test_invalid_strand_str(self):
    with self.assertRaises(ValueError):
      genome.Strand.from_str('foo')

  @parameterized.parameters(
      (genome.Strand.POSITIVE,),
      (genome.Strand.NEGATIVE,),
      (genome.Strand.UNSTRANDED,),
  )
  def test_from_proto(self, strand):
    proto = genome.Strand.to_proto(strand)
    round_trip = genome.Strand.from_proto(proto)
    self.assertEqual(strand, round_trip)

  def test_invalid_strand_proto(self):
    with self.assertRaises(ValueError):
      genome.Strand.from_proto(dna_model_pb2.Strand.STRAND_UNSPECIFIED)


class IntervalTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(chromosome='chr1', start=0, end=100, strand='-'),
      dict(chromosome='chr2', start=100, end=200, strand='.'),
      dict(chromosome='chr3', start=100, end=200, strand='+'),
  )
  def test_proto_roundtrip(self, chromosome, start, end, strand):
    interval = genome.Interval(chromosome, start, end, strand)
    proto = interval.to_proto()
    round_trip = genome.Interval.from_proto(proto)
    self.assertEqual(interval, round_trip)

  def test_init_valid(self):
    genome.Interval('chr1', 10, 10)
    genome.Interval(
        'chr1',
        10,
        20,
        name='test',
        info=dict(a=1, b='b', c=[1, 2], d=dict(e=1)),
    )

  def test_init_raises_value_error(self):
    with self.assertRaises(ValueError):
      genome.Interval('chr1', 5, 1)  # start < end

  def test_attributes(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    self.assertEqual(interval.start, 10)
    self.assertEqual(interval.end, 20)
    self.assertEqual(interval.chromosome, 'chr1')
    self.assertEqual(interval.name, '')
    self.assertIsInstance(interval.info, dict)
    self.assertEmpty(interval.info)
    interval.info['test'] = 10
    self.assertEqual(interval.info['test'], 10)
    self.assertTrue(interval.negative_strand)

    self.assertEqual(interval.width, 10)

  def test_copy(self):
    # make sure the original got unchanged
    interval = genome.Interval('chr1', 10, 20, strand='-')
    i2 = interval.copy()
    i2.info['test'] = 10
    self.assertEqual(i2.info['test'], 10)
    self.assertEmpty(interval.info)

  def test_serialization(self):
    interval = genome.Interval('chr1', 0, 100, '-')
    self.assertEqual(interval, genome.Interval.from_str('chr1:0-100:-'))
    self.assertEqual(str(interval), 'chr1:0-100:-')

  def test_serialization_no_strand(self):
    # Serialized intervals are allowed to be missing a strand, in which case
    # they are treated as unstranded. Serializing an interval always adds the
    # strand.
    interval = genome.Interval('chr1', 0, 100)
    self.assertEqual(interval, genome.Interval.from_str('chr1:0-100'))
    self.assertEqual(interval, genome.Interval.from_str('chr1:0-100:.'))
    self.assertEqual(str(interval), 'chr1:0-100:.')

  def test_from_to_string(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    self.assertIsInstance(str(interval), str)
    self.assertEqual(interval, genome.Interval.from_str(str(interval)))

  def test_from_to_string_negative_start(self):
    interval = genome.Interval('chr1', -10, 20, strand='-')
    self.assertIsInstance(str(interval), str)
    self.assertEqual(interval, genome.Interval.from_str(str(interval)))

  def test_from_to_string_negative_end(self):
    interval = genome.Interval('chr1', -20, -10, strand='-')
    self.assertIsInstance(str(interval), str)
    self.assertEqual(interval, genome.Interval.from_str(str(interval)))

  def test_overlaps_overlapping_at_start(self):
    self.assertTrue(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr1', 3, 7))
    )

  def test_overlaps_overlapping_at_end(self):
    self.assertTrue(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr1', 0, 2))
    )

  def test_overlaps_overlapping_contains(self):
    self.assertTrue(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr1', 0, 6))
    )

  def test_overlaps_nonoverlapping_at_start(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr1', 0, 1))
    )

  def test_overlaps_nonoverlapping_at_end(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr1', 5, 6))
    )

  def test_overlaps_nonoverlapping_different_chromosome(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).overlaps(genome.Interval('chr2', 0, 6))
    )

  def test_contains_small_within_larger(self):
    self.assertTrue(
        genome.Interval('chr1', 1, 5).contains(genome.Interval('chr1', 2, 3))
    )

  def test_contains_large_within_small(self):
    self.assertFalse(
        genome.Interval('chr1', 2, 3).contains(genome.Interval('chr1', 1, 5))
    )

  def test_contains_same_size(self):
    self.assertTrue(
        genome.Interval('chr1', 1, 5).contains(genome.Interval('chr1', 1, 5))
    )

  def test_contains_overlapping_end(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).contains(genome.Interval('chr1', 4, 9))
    )

  def test_contains_overlapping_start(self):
    self.assertFalse(
        genome.Interval('chr1', 4, 10).contains(genome.Interval('chr1', 1, 5))
    )

  def test_contains_non_overlapping_end(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).contains(genome.Interval('chr1', 6, 9))
    )

  def test_contains_non_overlapping_start(self):
    self.assertFalse(
        genome.Interval('chr1', 6, 9).contains(genome.Interval('chr1', 1, 5))
    )

  def test_contains_different_chromosome(self):
    self.assertFalse(
        genome.Interval('chr1', 1, 5).contains(genome.Interval('chr2', 1, 5))
    )

  def test_shift_dont_use_strand(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    i2 = interval.shift(10, use_strand=False)

    # original unchanged
    self.assertEqual(interval.start, 10)
    self.assertEqual(interval.end, 20)

    self.assertEqual(i2.start, 20)
    self.assertEqual(i2.end, 30)

  def test_shift_use_strand(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    i2 = interval.shift(10)  # use_strand = True by default.
    self.assertEqual(i2.start, 0)
    self.assertEqual(i2.end, 10)

    # Shift outside of the reference.
    self.assertFalse(interval.shift(20, use_strand=True).within_reference())

    i2 = interval.shift(15, use_strand=True).truncate()
    self.assertEqual(i2.start, 0)
    self.assertEqual(i2.end, 5)

    self.assertEqual(interval.center(), 15)

  def test_pad_does_not_mutate(self):
    interval = genome.Interval('chr1', 100, 200)
    self.assertIsNot(interval, interval.pad(0, 0))

  def test_pad_unstranded(self):
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '.').pad(20, 10, use_strand=False),
        genome.Interval('chr1', 80, 210, '.'),
    )
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '+').pad(20, 10, use_strand=False),
        genome.Interval('chr1', 80, 210, '+'),
    )
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '+').pad(20, 10, use_strand=False),
        genome.Interval('chr1', 80, 210, '+'),
    )

  def test_pad_stranded(self):
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '.').pad(20, 10, use_strand=True),
        genome.Interval('chr1', 80, 210, '.'),
    )
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '+').pad(20, 10, use_strand=True),
        genome.Interval('chr1', 80, 210, '+'),
    )
    # Negative strand interval padding behaves differently when use_strand=True
    self.assertEqual(
        genome.Interval('chr1', 100, 200, '-').pad(20, 10, use_strand=True),
        genome.Interval('chr1', 90, 220, '-'),
    )

  def test_boundary_shift_positive_strand(self):
    interval = genome.Interval('chr1', 10, 20, strand='+')
    resized = interval.boundary_shift(1, -2)
    self.assertEqual(resized.start, 11)
    self.assertEqual(resized.end, 18)

  def test_boundary_shift_negative_strand(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    resized = interval.boundary_shift(1, -2)
    self.assertEqual(resized.start, 12)
    self.assertEqual(resized.end, 19)

  def test_resize_positive_strand_odd_width(self):
    interval = genome.Interval('chr1', 10, 20, strand='+')
    i2 = interval.resize(11)
    self.assertEqual(i2.start, 9)
    self.assertEqual(i2.end, 20)

  def test_resize_positive_strand_even_width(self):
    interval = genome.Interval('chr1', 10, 20, strand='+')
    i2 = interval.resize(12)
    self.assertEqual(i2.start, 9)
    self.assertEqual(i2.end, 21)

  def test_resize_negative_strand_odd_width(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    i2 = interval.resize(11)
    self.assertEqual(i2.start, 10)
    self.assertEqual(i2.end, 21)

  def test_resize_negative_strand_even_width(self):
    interval = genome.Interval('chr1', 10, 20, strand='-')
    i2 = interval.resize(12)
    self.assertEqual(i2.start, 9)
    self.assertEqual(i2.end, 21)

    i2 = interval.resize(9)
    self.assertEqual(i2.start, 11)
    self.assertEqual(i2.end, 20)

  @parameterized.parameters(('+', '-'), ('-', '+'))
  def test_swap_strand(self, before, after):
    interval = genome.Interval('chr1', 10, 20, strand=before)
    self.assertEqual(interval.swap_strand().strand, after)
    self.assertEqual(interval.strand, before)

  @parameterized.parameters(('+', '.'), ('-', '.'), ('.', '.'))
  def test_unstranded(self, before, after):
    interval = genome.Interval('chr1', 10, 20, strand=before)
    self.assertEqual(interval.as_unstranded().strand, after)
    self.assertEqual(interval.strand, before)

  def test_swap_strand_unstranded(self):
    interval = genome.Interval('chr1', 10, 20, strand='.')
    with self.assertRaises(ValueError):
      interval.swap_strand()

  @parameterized.parameters(
      (0, True), (0, False), (1, True), (1, False), (2, True), (2, False)
  )
  def test_center_even(self, shift, use_strand):
    """Checks even-width intervals."""
    interval = genome.Interval('chr1', 10 + shift, 20 + shift, strand='-')
    self.assertEqual(interval.center(use_strand=use_strand), 15 + shift)

  @parameterized.parameters(0, 1, 2)
  def test_center_odd_positive_strand(self, shift):
    """Checks odd-width intervals."""
    interval = genome.Interval('chr1', 9 + shift, 20 + shift, strand='+')
    self.assertEqual(interval.center(use_strand=False), 15 + shift)
    self.assertEqual(interval.center(use_strand=True), 15 + shift)

  @parameterized.parameters(0, 1, 2)
  def test_center_odd_negative_strand(self, shift):
    interval = genome.Interval('chr1', 9 + shift, 20 + shift, strand='-')
    self.assertEqual(interval.center(use_strand=False), 15 + shift)
    self.assertEqual(interval.center(use_strand=True), 14 + shift)

  @parameterized.parameters(
      (10, 13, '+'),  # even -> odd
      (10, 14, '+'),  # even -> even
      (11, 13, '+'),  # odd -> odd
      (11, 14, '+'),  # odd -> even
      (10, 13, '-'),  # negative strand
      (10, 14, '-'),
      (11, 13, '-'),
      (11, 14, '-'),
  )
  def test_center_constant_at_resize(self, start_width, resize_width, strand):
    """Tests that the center remains the same if we resize."""
    interval = genome.Interval('chr1', 10, 10 + start_width, strand=strand)
    self.assertEqual(interval.resize(resize_width).center(), interval.center())

  def test_intersect_overlaps(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 3, 7)
    self.assertEqual(a.intersect(b), genome.Interval('chr1', 3, 5))

  def test_intersect_no_overlap(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 7, 10)
    self.assertIsNone(a.intersect(b))

  def test_coverage(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 3, 7)
    c = genome.Interval('chr1', 4, 7)
    d = genome.Interval('chr1', 1, 2)
    np.testing.assert_array_equal(a.coverage([b, c, d]), [1, 0, 1, 2])
    np.testing.assert_array_equal(a.coverage([b, c, d], bin_size=2), [1, 3])
    np.testing.assert_array_equal(a.coverage([b, c, d], bin_size=4), [4])

  def test_coverage_raises(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 3, 7)
    c = genome.Interval('chr1', 4, 7)
    d = genome.Interval('chr1', 1, 2)
    with self.assertRaises(ValueError):
      a.coverage([b, c, d], bin_size=0)
    with self.assertRaises(ValueError):
      a.coverage([b, c, d], bin_size=-1)
    with self.assertRaises(ValueError):
      a.coverage([b, c, d], bin_size=3)

  def test_overlap_ranges(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 3, 7)
    c = genome.Interval('chr1', 2, 4)
    d = genome.Interval('chr1', 0, 2)
    e = genome.Interval('chr1', 5, 10)
    f = genome.Interval('chr2', 1, 5)
    np.testing.assert_array_equal(
        a.overlap_ranges([b, c, d, e, f]),
        np.array(
            [
                (2, 4),
                (1, 3),
                (0, 1),
            ],
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        a.overlap_ranges([f]), np.empty((0, 2), dtype=np.int32)
    )

  def test_binary_mask(self):
    a = genome.Interval('chr1', 1, 5)
    b = genome.Interval('chr1', 3, 7)
    c = genome.Interval('chr1', 4, 7)
    d = genome.Interval('chr1', 1, 2)
    np.testing.assert_array_equal(
        a.binary_mask([b, c, d]), [True, False, True, True]
    )
    np.testing.assert_array_equal(
        a.binary_mask([b, c, d], bin_size=2), [True, True]
    )

  def test_binary_mask2(self):
    interval = genome.Interval('chr1', 0, 6)
    intervals = [
        genome.Interval('chr1', 1, 2),
        genome.Interval('chr1', 2, 3),
        genome.Interval('chr1', 3, 4),
    ]
    mask = interval.binary_mask(intervals, bin_size=1)
    self.assertSequenceEqual(
        [False, True, True, True, False, False], list(mask)
    )

    mask = interval.binary_mask(intervals, bin_size=2)
    self.assertSequenceEqual([True, True, False], list(mask))

  def test_coverage_stranded(self):
    a = genome.Interval('chr1', 1, 5)
    a_reversed = genome.Interval('chr1', 1, 5, strand='-')
    b = genome.Interval('chr1', 3, 7)
    c = genome.Interval('chr1', 4, 7)
    d = genome.Interval('chr1', 1, 2, strand='-')
    np.testing.assert_array_equal(
        a.coverage_stranded([b, c, d]), [[0, 1], [0, 0], [1, 0], [2, 0]]
    )
    np.testing.assert_array_equal(
        a_reversed.coverage_stranded([b, c, d]),
        [[0, 2], [0, 1], [0, 0], [1, 0]],
    )

  def test_binary_mask_stranded(self):
    interval = genome.Interval('chr1', 0, 6)
    intervals = [
        genome.Interval('chr1', 1, 2),
        genome.Interval('chr1', 2, 3),
        genome.Interval('chr1', 3, 4),
    ]

    mask = interval.binary_mask_stranded(intervals, bin_size=2)
    np.testing.assert_array_equal(
        [[True, False], [True, False], [False, False]], mask
    )

  def test_binary_mask_stranded2(self):
    interval = genome.Interval('chr1', 0, 6, strand='-')
    intervals = [
        genome.Interval('chr1', 1, 2, strand='+'),
        genome.Interval('chr1', 2, 3, strand='+'),
        genome.Interval('chr1', 3, 4, strand='-'),
    ]

    mask = interval.binary_mask_stranded(intervals, bin_size=2)
    np.testing.assert_array_equal(
        [[False, False], [True, True], [False, True]], mask
    )


class VariantTest(parameterized.TestCase):

  def test_proto_roundtrip(self):
    variant = genome.Variant('chr1', 10, 'C', 'T')
    proto = variant.to_proto()
    round_trip = genome.Variant.from_proto(proto)
    self.assertEqual(variant, round_trip)

  def test_init_valid(self):
    genome.Variant('chr1', 10, 'C', 'T')
    genome.Variant('chr1', 10, 'C', 'T', name='test')
    genome.Variant(
        'chr1',
        10,
        'C',
        'T',
        name='test',
        info=dict(a=1, b='b', c=[1, 2], d=dict(e=1)),
    )

  @parameterized.parameters(
      ('chr1', -20, 'C', 'T', 'Position has to be >=1.'),
      ('chr1', 1, 'Z', 'T', 'Invalid reference bases'),
      ('chr1', 1, 'A', 'Z', 'Invalid alternate bases'),
  )
  def test_init_raises_value_error(
      self, chromosome, position, ref_bases, alt_bases, expected_error
  ):
    with self.assertRaisesRegex(ValueError, expected_error):
      genome.Variant(chromosome, position, ref_bases, alt_bases)

  def test_attributes(self):
    v = genome.Variant('chr1', 10, 'C', 'T')
    self.assertEqual(v.start, 9)
    self.assertEqual(v.chromosome, 'chr1')
    self.assertEqual(v.position, 10)
    self.assertEqual(v.reference_bases, 'C')
    self.assertEqual(v.alternate_bases, 'T')

  def test_attributes_info_assignment(self):
    v = genome.Variant('chr1', 10, 'C', 'T')
    self.assertIsInstance(v.info, dict)
    v.info['test'] = 10
    self.assertEqual(v.info['test'], 10)

  def test_copy(self):
    # Make sure the original got unchanged.
    v = genome.Variant('chr1', 10, 'C', 'T', info=dict(test=10))
    v2 = v.copy()
    v.info['test'] = 20
    self.assertEqual(v2.info['test'], 10)
    self.assertEqual(v.info['test'], 20)

  @parameterized.parameters(
      ('chr22:1024:A>C', genome.VariantFormat.DEFAULT),
      ('chr22_1024_A_C_b38', genome.VariantFormat.GTEX),
      ('22_1024_A_C', genome.VariantFormat.OPEN_TARGETS),
      ('22:1024:A:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('22-1024-A-C', genome.VariantFormat.GNOMAD),
  )
  def test_from_str_single_base(self, string, variant_format):
    expected_variant = genome.Variant(
        chromosome='chr22',
        position=1024,
        reference_bases='A',
        alternate_bases='C',
    )
    actual_variant = genome.Variant.from_str(
        string, variant_format=variant_format
    )
    self.assertEqual(expected_variant.chromosome, actual_variant.chromosome)
    self.assertEqual(expected_variant.position, actual_variant.position)
    self.assertEqual(
        expected_variant.reference_bases, actual_variant.reference_bases
    )
    self.assertEqual(
        expected_variant.alternate_bases, actual_variant.alternate_bases
    )

  @parameterized.parameters(
      ('chrX:1024:AGTC>C', genome.VariantFormat.DEFAULT),
      ('chrX_1024_AGTC_C', genome.VariantFormat.GTEX),
      ('X_1024_AGTC_C', genome.VariantFormat.OPEN_TARGETS),
      ('X:1024:AGTC:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('X-1024-AGTC-C', genome.VariantFormat.GNOMAD),
  )
  def test_from_str_multiple_bases(self, string, variant_format):
    expected_variant = genome.Variant(
        chromosome='chrX',
        position=1024,
        reference_bases='AGTC',
        alternate_bases='C',
    )
    actual_variant = genome.Variant.from_str(
        string, variant_format=variant_format
    )
    self.assertEqual(expected_variant.chromosome, actual_variant.chromosome)
    self.assertEqual(expected_variant.position, actual_variant.position)
    self.assertEqual(
        expected_variant.reference_bases, actual_variant.reference_bases
    )
    self.assertEqual(
        expected_variant.alternate_bases, actual_variant.alternate_bases
    )

  @parameterized.parameters(
      ('chrM:1024:AGTC>', genome.VariantFormat.DEFAULT),
      ('chrM_1024_AGTC__hg38', genome.VariantFormat.GTEX),
      ('M_1024_AGTC_', genome.VariantFormat.OPEN_TARGETS),
      ('M:1024:AGTC:', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('M-1024-AGTC-', genome.VariantFormat.GNOMAD),
  )
  def test_from_str_deletion(self, string, variant_format):
    expected_variant = genome.Variant(
        chromosome='chrM',
        position=1024,
        reference_bases='AGTC',
        alternate_bases='',
    )
    actual_variant = genome.Variant.from_str(
        string, variant_format=variant_format
    )
    self.assertEqual(expected_variant.chromosome, actual_variant.chromosome)
    self.assertEqual(expected_variant.position, actual_variant.position)
    self.assertEqual(
        expected_variant.reference_bases, actual_variant.reference_bases
    )
    self.assertEqual(
        expected_variant.alternate_bases, actual_variant.alternate_bases
    )

  @parameterized.parameters(
      ('chrM:1024:>AGTC', genome.VariantFormat.DEFAULT),
      ('chrM_1024__AGTC_hg38', genome.VariantFormat.GTEX),
      ('M_1024__AGTC', genome.VariantFormat.OPEN_TARGETS),
      ('M:1024::AGTC', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('M-1024--AGTC', genome.VariantFormat.GNOMAD),
  )
  def test_from_str_insertion(self, string, variant_format):
    expected_variant = genome.Variant(
        chromosome='chrM',
        position=1024,
        reference_bases='',
        alternate_bases='AGTC',
    )
    actual_variant = genome.Variant.from_str(
        string, variant_format=variant_format
    )
    self.assertEqual(expected_variant.chromosome, actual_variant.chromosome)
    self.assertEqual(expected_variant.position, actual_variant.position)
    self.assertEqual(
        expected_variant.reference_bases, actual_variant.reference_bases
    )
    self.assertEqual(
        expected_variant.alternate_bases, actual_variant.alternate_bases
    )

  @parameterized.parameters(
      # Invalid chromosomes.
      ('chrR:1024:A>C', genome.VariantFormat.DEFAULT),
      ('chrR_1024_A_C', genome.VariantFormat.GTEX),
      ('R_1024_A_C', genome.VariantFormat.OPEN_TARGETS),
      ('R:1024:A:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('R-1024-A-C', genome.VariantFormat.GNOMAD),
      # Missing chromosomes.
      (':1024:A>C', genome.VariantFormat.DEFAULT),
      ('_1024_A_C', genome.VariantFormat.GTEX),
      ('_1024_A_C', genome.VariantFormat.OPEN_TARGETS),
      (':1024:A:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('-1024-A-C', genome.VariantFormat.GNOMAD),
      # Missing positions.
      ('chr22::A>C', genome.VariantFormat.DEFAULT),
      ('chr22__A_C', genome.VariantFormat.GTEX),
      ('22__A_C', genome.VariantFormat.OPEN_TARGETS),
      ('22::A:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('22--A-C', genome.VariantFormat.GNOMAD),
      # Missing chr prefixes.
      ('22:1024:A>C', genome.VariantFormat.DEFAULT),
      ('22_1024_A_C', genome.VariantFormat.GTEX),
      # Unexpected chr prefixes.
      ('chr22_1024_A_C', genome.VariantFormat.OPEN_TARGETS),
      ('chr22:1024:A:C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('chr22-1024-A-C', genome.VariantFormat.GNOMAD),
      # Unexpected builds.
      ('chr22:1024:A>C_b38', genome.VariantFormat.DEFAULT),
      ('22_1024_A_C_b', genome.VariantFormat.OPEN_TARGETS),
      ('22:1024:A:C_hg38', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      # Mismatched formats.
      ('22-1024-A-C_b38', genome.VariantFormat.GNOMAD),
      ('chr22_1024_A_C', genome.VariantFormat.DEFAULT),
      ('chr22:1024:A>C', genome.VariantFormat.GTEX),
      ('chr22:1024:A>C', genome.VariantFormat.OPEN_TARGETS),
      ('chr22:1024:A>C', genome.VariantFormat.OPEN_TARGETS_BIGQUERY),
      ('chr22:1024:A>C', genome.VariantFormat.GNOMAD),
  )
  def test_from_str_invalid(self, string, variant_format):
    with self.assertRaisesRegex(
        ValueError, f'Invalid format for variant string: {string}'
    ):
      genome.Variant.from_str(string, variant_format=variant_format)

  def test_from_to_string(self):
    v = genome.Variant('chr1', 10, 'C', 'T')
    self.assertIsInstance(str(v), str)
    self.assertEqual(v, genome.Variant.from_str(str(v)))

  def test_from_to_dict(self):
    v = genome.Variant('chr1', 10, 'C', 'T')
    d = v.to_dict()
    self.assertIsInstance(d, dict)
    self.assertEqual(v, genome.Variant.from_dict(d))

  def test_split_alternate_longer(self):
    # Case #1: alternate_bases longer than reference_bases.
    v = genome.Variant('chr1', 3, 'AC', 'TGTC')
    # Anchor before the variant.
    self.assertEqual(
        v.split(2), (None, genome.Variant('chr1', 3, 'AC', 'TGTC'))
    )
    # Anchor at the variant (between A and C in the reference).
    # Note: start=2, end=4.
    self.assertEqual(
        v.split(3),
        (
            genome.Variant('chr1', 3, 'A', 'T'),
            genome.Variant('chr1', 4, 'C', 'GTC'),
        ),
    )
    # Anchor after the variant.
    for split in [4, 5, 6]:
      self.assertEqual(
          v.split(split), (genome.Variant('chr1', 3, 'AC', 'TGTC'), None)
      )

  def test_split_reference_longer(self):
    # Case #2: reference_bases longer than alternate_bases.
    v = genome.Variant('chr1', 3, 'TGTC', 'AC')
    # Anchor before the variant.
    self.assertEqual(
        v.split(2), (None, genome.Variant('chr1', 3, 'TGTC', 'AC'))
    )
    # Anchor at the variant.
    self.assertEqual(
        v.split(3),
        (
            genome.Variant('chr1', 3, 'T', 'A'),
            genome.Variant('chr1', 4, 'GTC', 'C'),
        ),
    )
    self.assertEqual(
        v.split(4),
        (
            genome.Variant('chr1', 3, 'TG', 'AC'),
            genome.Variant('chr1', 5, 'TC', ''),
        ),
    )
    self.assertEqual(
        v.split(5),
        (
            genome.Variant('chr1', 3, 'TGT', 'AC'),
            genome.Variant('chr1', 6, 'C', ''),
        ),
    )
    # Anchor after the variant.
    self.assertEqual(
        v.split(6), (genome.Variant('chr1', 3, 'TGTC', 'AC'), None)
    )

  @parameterized.parameters(
      ('A', 'C', True),
      ('AC', 'A', False),
      ('A', 'AC', False),
      ('AC', 'GT', False),
      ('', 'A', False),
  )
  def test_is_snv(self, ref, alt, expected):
    v = genome.Variant('chr1', 10, ref, alt)
    self.assertEqual(v.is_snv, expected)


class JunctionTest(parameterized.TestCase):

  def test_init_valid(self):
    genome.Junction(chromosome='chr1', start=10, end=10, strand='+')
    genome.Junction(chromosome='chr1', start=10, end=20, strand='-', k=1)

  def test_unstranded_junction_raises_value_error(self):
    with self.assertRaises(ValueError):
      genome.Junction(chromosome='chr1', start=10, end=10)

  def test_invalid_start_end_raises_value_error(self):
    with self.assertRaises(ValueError):
      genome.Junction(chromosome='chr1', start=10, end=1, strand='+')

  def test_attributes(self):
    junction = genome.Junction(
        'chr1',
        10,
        20,
        strand='-',
        info=dict(a=1, b='b', c=[1, 2], d=dict(e=1)),
        k=1,
    )
    self.assertEqual(junction.start, 10)
    self.assertEqual(junction.end, 20)
    self.assertEqual(junction.chromosome, 'chr1')
    self.assertEqual(junction.name, '')
    self.assertIsInstance(junction.info, dict)
    self.assertEqual(junction.info['a'], 1)
    self.assertTrue(junction.negative_strand)
    self.assertEqual(junction.width, 10)
    self.assertEqual(junction.k, 1)

  def test_copy(self):
    junction = genome.Junction('chr1', 10, 20, strand='-', k=1)
    junction_copy = junction.copy()
    junction_copy.info['test'] = 10
    self.assertEqual(junction_copy.info['test'], 10)
    self.assertEmpty(junction.info)
    self.assertEqual(junction.k, junction_copy.k)

  def test_acceptor_donor(self):
    junction = genome.Junction('chr1', 10, 20, strand='-')
    self.assertEqual(junction.acceptor, 10)
    self.assertEqual(junction.donor, 20)

    junction = genome.Junction('chr1', 10, 20, strand='+')
    self.assertEqual(junction.acceptor, 20)
    self.assertEqual(junction.donor, 10)

  def test_dinucleotide_region(self):
    junction = genome.Junction('chr1', 10, 20, strand='-')
    self.assertEqual(
        junction.dinucleotide_region(),
        (
            genome.Interval('chr1', 10, 12, '-'),
            genome.Interval('chr1', 18, 20, '-'),
        ),
    )

  def test_acceptor_donor_region(self):
    junction = genome.Junction('chr1', 10, 20, strand='-')
    self.assertEqual(
        junction.acceptor_region(),
        genome.Interval('chr1', -240, 260, '-'),
    )
    self.assertEqual(
        junction.donor_region(),
        genome.Interval('chr1', -230, 270, '-'),
    )


class IntervalIntersectionTest(parameterized.TestCase):

  def _parse_intervals(self, intervals):
    if not intervals:
      return []
    return [genome.Interval.from_str(i) for i in intervals.split(',')]

  @parameterized.named_parameters(
      ('no_overlap_1', 'chr1:0-100', 'chr2:0-100', ''),
      ('no_overlap_2', 'chr1:0-100', 'chr1:200-300', ''),
      ('overlap_1', 'chr1:0-100', 'chr1:50-150', 'chr1:50-100'),
      (
          'overlap_2',
          'chr1:0-100,chr2:100-200',
          'chr2:50-150,chr1:50-150',
          'chr1:50-100,chr2:100-150',
      ),
      (
          'overlap_3',
          'chr1:0-100,chr1:150-200',
          'chr1:50-200',
          'chr1:50-100,chr1:150-200',
      ),
      (
          'point_intervals',
          'chr1:10-10,chr1:15-15,chr1:20-20',
          'chr1:5-15',
          'chr1:10-10,chr1:15-15',
      ),
      ('point_intervals_2', 'chr1:10-10,chr1:10-20', 'chr1:5-15', 'chr1:10-15'),
      ('point_intervals_3', 'chr1:0-10,chr1:10-10', 'chr1:5-15', 'chr1:5-10'),
      (
          'abutting_intervals',
          'chr1:10-20,chr1:20-30',
          'chr1:15-25',
          'chr1:15-25',
      ),
      ('abutting_intervals_2', 'chr1:0-100', 'chr1:100-200', 'chr1:100-100'),
  )
  def test_intersection(self, lhs, rhs, expected):
    with self.subTest('forward'):
      self.assertSameElements(
          self._parse_intervals(expected),
          list(
              genome.intersect_intervals(
                  self._parse_intervals(lhs), self._parse_intervals(rhs)
              )
          ),
      )
    with self.subTest('reverse'):
      self.assertSameElements(
          self._parse_intervals(expected),
          list(
              genome.intersect_intervals(
                  self._parse_intervals(rhs), self._parse_intervals(lhs)
              )
          ),
      )


class IntervalUnionTest(parameterized.TestCase):

  def _parse_intervals(self, intervals):
    if not intervals:
      return []
    return [genome.Interval.from_str(i) for i in intervals.split(',')]

  @parameterized.named_parameters(
      ('no_overlap_1', 'chr1:0-100', 'chr2:0-100', 'chr1:0-100,chr2:0-100'),
      ('no_overlap_2', 'chr1:0-100', 'chr1:200-300', 'chr1:0-100,chr1:200-300'),
      ('overlap_1', 'chr1:0-100', 'chr1:50-150', 'chr1:0-150'),
      (
          'overlap_2',
          'chr1:0-100,chr2:100-200',
          'chr2:50-150,chr1:50-150',
          'chr1:0-150,chr2:50-200',
      ),
      ('overlap_3', 'chr1:0-100,chr1:150-200', 'chr1:50-200', 'chr1:0-200'),
      (
          'point_intervals',
          'chr1:10-10,chr1:15-15,chr1:20-20',
          'chr1:5-15',
          'chr1:5-15,chr1:20-20',
      ),
      ('point_intervals_2', 'chr1:10-10,chr1:10-20', 'chr1:5-15', 'chr1:5-20'),
      ('point_intervals_3', 'chr1:0-10,chr1:10-10', 'chr1:5-15', 'chr1:0-15'),
      (
          'abutting_intervals',
          'chr1:10-20,chr1:20-30',
          'chr1:15-25',
          'chr1:10-30',
      ),
      ('abutting_intervals_2', 'chr1:0-100', 'chr1:100-200', 'chr1:0-200'),
  )
  def test_union(self, lhs, rhs, expected):
    with self.subTest('forward'):
      self.assertSameElements(
          self._parse_intervals(expected),
          list(
              genome.union_intervals(
                  self._parse_intervals(lhs), self._parse_intervals(rhs)
              )
          ),
      )
    with self.subTest('reverse'):
      self.assertSameElements(
          self._parse_intervals(expected),
          list(
              genome.union_intervals(
                  self._parse_intervals(rhs), self._parse_intervals(lhs)
              )
          ),
      )


class MergeIntervalsTest(parameterized.TestCase):

  def test_empty_list(self):
    self.assertEmpty(genome.merge_overlapping_intervals([]))

  def test_one_interval(self):
    intervals = [genome.Interval('chr1', 1, 100)]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals), intervals
    )

  def test_no_overlap(self):
    intervals = [
        genome.Interval('chr1', 1, 100),
        genome.Interval('chr1', 101, 200),
    ]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals), intervals
    )

  def test_interval_within(self):
    intervals = [
        genome.Interval('chr1', 1, 100),
        genome.Interval('chr1', 10, 100),
    ]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals), [intervals[0]]
    )

  def test_single_overlap(self):
    intervals = [
        genome.Interval('chr1', 1, 100),
        genome.Interval('chr1', 90, 200),
        genome.Interval('chr1', 300, 400),
    ]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals),
        [genome.Interval('chr1', 1, 200), intervals[-1]],
    )

  def test_multiple_overlap(self):
    intervals = [
        genome.Interval('chr1', 1, 100),
        genome.Interval('chr1', 100, 200),
        genome.Interval('chr1', 200, 300),
        genome.Interval('chr1', 500, 700),
        genome.Interval('chr1', 700, 800),
        genome.Interval('chr1', 750, 801),
    ]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals),
        [genome.Interval('chr1', 1, 300), genome.Interval('chr1', 500, 801)],
    )

  def test_multiple_overlap_unsorted(self):
    intervals = [
        genome.Interval('chr1', 1, 100),
        genome.Interval('chr1', 200, 300),
        genome.Interval('chr1', 700, 800),
        genome.Interval('chr1', 750, 801),
        genome.Interval('chr1', 500, 700),
        genome.Interval('chr1', 100, 200),
    ]
    self.assertListEqual(
        genome.merge_overlapping_intervals(intervals),
        [genome.Interval('chr1', 1, 300), genome.Interval('chr1', 500, 801)],
    )

  def test_info_field(self):
    original_intervals = [
        genome.Interval(
            'chr1', 1, 100, info={'transcript_type': 'protein_coding'}
        ),
        genome.Interval('chr1', 101, 200),
    ]
    merged_intervals = genome.merge_overlapping_intervals(original_intervals)
    self.assertListEqual(merged_intervals, original_intervals)
    for interval in merged_intervals:
      self.assertEmpty(interval.info)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Splice junction data container.

`JunctionData` stores splice junction data for a given transcript or interval.
"""

from collections.abc import Iterable, Sequence
import dataclasses
from typing import Any

from alphagenome import tensor_utils
from alphagenome import typing
from alphagenome.data import genome
from alphagenome.data import ontology
from alphagenome.protos import dna_model_pb2
from alphagenome.protos import tensor_pb2
from jaxtyping import Float, Shaped  # pylint: disable=g-multiple-import, g-importing-member
import numpy as np
import pandas as pd


JunctionMetadata = pd.DataFrame


@typing.jaxtyped
@dataclasses.dataclass(frozen=True)
class JunctionData:
  """Container for storing splice junction data.

  Attributes:
    junctions: A numpy array representing the splice junctions.
    values: A numpy array of floats representing the values associated with each
      junction for each track.
    metadata: A pandas DataFrame containing metadata for each track.
    interval: An optional `Interval` object representing the genomic region
      containing the junctions.
    uns: An optional dictionary to store additional unstructured data.

  Raises:
    ValueError: If the number of tracks in `values` does not match the number
      of rows in `metadata`, or if `metadata` contains duplicate names.
  """

  junctions: Shaped[np.ndarray, 'num_junctions']
  values: Float[np.ndarray, 'num_junctions num_tracks']
  metadata: JunctionMetadata
  interval: genome.Interval | None = None
  uns: dict[str, Any] | None = None

  def __post_init__(self):
    """Validates the consistency of the data."""
    if self.values.shape[1] != len(self.metadata):
      raise ValueError(
          f'Number of tracks {self.values.shape[1]} and '
          f'metadata {len(self.metadata)} do not match.'
      )

    if self.metadata['name'].duplicated().any():
      raise ValueError('Metadata contain duplicated names.')

  def __len__(self):
    """Returns the number of junctions."""
    return len(self.junctions)

  @property
  def num_tracks(self) -> int:
    """Returns the number of tracks."""
    return len(self.metadata)

  @property
  def names(self) -> np.ndarray:
    """Returns a list of track names (not necessarily unique)."""
    return self.metadata['name'].values

  @property
  def strands(self) -> np.ndarray:
    """Returns a list of track strands."""
    return np.array([j.strand for j in self.junctions])

  @property
  def possible_strands(self) -> np.ndarray:
    """All possible strands."""
    return np.unique(self.strands)

  @property
  def ontology_terms(self) -> Sequence[ontology.OntologyTerm | None] | None:
    """Returns a list of ontology terms (if available)."""
    if 'ontology_curie' in self.metadata.columns:
      return [
          ontology.from_curie(curie) if curie is not None else None
          for curie in self.metadata['ontology_curie'].values
      ]
    else:
      return None

  # Track order / subset wrangling:
  def filter_tracks(self, mask: np.ndarray | list[bool]) -> 'JunctionData':
    """Filters tracks by a boolean mask.

    Args:
      mask: A boolean mask to select tracks.

    Returns:
      A new `JunctionData` object with the filtered tracks.
    """
    return JunctionData(
        junctions=self.junctions,
        values=self.values[:, mask],
        metadata=self.metadata.loc[mask],
        interval=self.interval,
        uns=self.uns,
    )

  def filter_to_strand(self, strand: str) -> 'JunctionData':
    """Filters junctions to a specific DNA strand.

    Args:
      strand: The strand to filter by ('+' or '-').

    Returns:
      A new `JunctionData` object with junctions on the specified strand.
    """
    mask = self.strands == strand
    return JunctionData(
        junctions=self.junctions[mask],
        values=self.values[mask, :],
        metadata=self.metadata,
        interval=self.interval,
        uns=self.uns,
    )

  def normalize_values(self, total_k: float = 10.0) -> 'JunctionData':
    """Normalizes the values by the k value."""
    values = self.values * total_k / self.values.sum()
    return JunctionData(
        junctions=self.junctions,
        values=values,
        metadata=self.metadata,
        interval=self.interval,
        uns=self.uns,
    )

  def filter_to_positive_strand(self) -> 'JunctionData':
    """Filters junctions to the positive DNA strand."""
    return self.filter_to_strand(genome.STRAND_POSITIVE)

  def filter_to_negative_strand(self) -> 'JunctionData':
    """Filters junctions to the negative DNA strand."""
    return self.filter_to_strand(genome.STRAND_NEGATIVE)

  def filter_by_tissue(self, tissue: str) -> 'JunctionData':
    """Filters tracks by GTEx tissue type.

    Args:
      tissue: The GTEx tissue type to filter by.

    Returns:
      A new `JunctionData` object with tracks from the specified tissue.

    Raises:
      ValueError: If the metadata does not contain a 'gtex_tissue' column.
    """
    if 'gtex_tissue' not in self.metadata.columns:
      raise ValueError(
          'Metadata does not contain gtex_tissue column. '
          f'Got {set(self.metadata.columns)}.'
      )
    return self.filter_tracks(self.metadata['gtex_tissue'] == tissue)

  def filter_by_name(self, name: str) -> 'JunctionData':
    """Filters tracks by name."""
    return self.filter_tracks(self.metadata['name'] == name)

  def filter_by_ontology(self, ontology_curie: str) -> 'JunctionData':
    """Filters tracks by ontology term.

    Args:
      ontology_curie: The ontology term CURIE to filter by.

    Returns:
      A new `JunctionData` object with tracks associated with the specified
        ontology term.

    Raises:
      ValueError: If the metadata does not contain an 'ontology_curie' column.
    """
    if 'ontology_curie' not in self.metadata.columns:
      raise ValueError(
          'Metadata does not contain ontology_curie column. '
          f'Got {set(self.metadata.columns)}.'
      )
    return self.filter_tracks(self.metadata['ontology_curie'] == ontology_curie)

  def intersect_with_interval(
      self, interval: genome.Interval
  ) -> 'JunctionData':
    """Returns the intersection of the junctions and the interval."""
    mask = np.array([j.overlaps(interval) for j in self.junctions])
    return JunctionData(
        junctions=self.junctions[mask],
        values=self.values[mask, :],
        metadata=self.metadata,
        interval=self.interval,
        uns=self.uns,
    )

  def to_protos(
      self,
      *,
      bytes_per_chunk: int = 0,
      compression_type: tensor_pb2.CompressionType = (
          tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE
      ),
  ) -> tuple[dna_model_pb2.JunctionData, Sequence[tensor_pb2.TensorChunk]]:
    """Converts the `JunctionData` to protobuf messages.

    Args:
      bytes_per_chunk: The maximum number of bytes per tensor chunk.
      compression_type: The compression type to use for the tensor chunks.

    Returns:
      A tuple containing the `JunctionData` protobuf message and a sequence of
        `TensorChunk` protobuf messages.
    """
    tensor, chunks = tensor_utils.pack_tensor(
        self.values,
        bytes_per_chunk=bytes_per_chunk,
        compression_type=compression_type,
    )

    return (
        dna_model_pb2.JunctionData(
            junctions=[j.to_proto() for j in self.junctions],
            values=tensor,
            metadata=metadata_to_proto(self.metadata).metadata,
            interval=self.interval.to_proto() if self.interval else None,
        ),
        chunks,
    )


def metadata_to_proto(
    metadata: JunctionMetadata,
) -> dna_model_pb2.JunctionsMetadata:
  """Converts junction metadata to a JunctionsMetadata.

  Args:
    metadata: A pandas DataFrame containing junction metadata.

  Returns:
    A `JunctionsMetadata` protobuf message.
  """
  names = metadata['name']
  default_values = [None] * len(names)

  columns = zip(
      metadata['name'],
      metadata.get('ontology_curie', default_values),
      metadata.get('biosample_type', default_values),
      metadata.get('biosample_name', default_values),
      metadata.get('biosample_life_stage', default_values),
      metadata.get('gtex_tissue', default_values),
      strict=True,
  )

  metadata_protos = []

  for (
      name,
      ontology_curie,
      biosample_type,
      biosample_name,
      biosample_life_stage,
      gtex_tissue,
  ) in columns:
    if biosample_type is not None:
      biosample_proto = dna_model_pb2.Biosample(
          name=biosample_name,
          type=dna_model_pb2.BiosampleType.Value(
              f'BIOSAMPLE_TYPE_{biosample_type.upper()}'
          ),
          stage=biosample_life_stage,
      )
    else:
      biosample_proto = None

    metadata_protos.append(
        dna_model_pb2.JunctionMetadata(
            name=name,
            ontology_term=ontology.from_curie(ontology_curie).to_proto()
            if ontology_curie
            else None,
            biosample=biosample_proto,
            gtex_tissue=gtex_tissue,
        )
    )

  return dna_model_pb2.JunctionsMetadata(metadata=metadata_protos)


def metadata_from_proto(
    proto: dna_model_pb2.JunctionsMetadata,
) -> JunctionMetadata:
  """Create JunctionMetadata from a dna_model_pb2.JunctionsMetadata.

  Args:
    proto: A `JunctionsMetadata` protobuf message.

  Returns:
    A pandas DataFrame containing junction metadata.
  """
  metadata = []
  for junction_proto in proto.metadata:
    junction_metadata = {
        'name': junction_proto.name,
    }

    if junction_proto.HasField('ontology_term'):
      junction_metadata['ontology_curie'] = ontology.from_proto(
          junction_proto.ontology_term
      ).ontology_curie

    if junction_proto.HasField('biosample'):
      junction_metadata['biosample_name'] = junction_proto.biosample.name
      junction_metadata['biosample_type'] = (
          dna_model_pb2.BiosampleType.Name(junction_proto.biosample.type)
          .removeprefix('BIOSAMPLE_TYPE_')
          .lower()
      )

    if junction_proto.HasField('gtex_tissue'):
      junction_metadata['gtex_tissue'] = junction_proto.gtex_tissue

    metadata.append(junction_metadata)

  if metadata:
    return pd.DataFrame(metadata)
  else:
    return pd.DataFrame(columns=['name'])


def from_protos(
    proto: dna_model_pb2.JunctionData,
    chunks: Iterable[tensor_pb2.TensorChunk] = (),
    *,
    interval: genome.Interval | None = None,
) -> JunctionData:
  """Converts a `JunctionData` protobuf to a `JunctionData` object.

  Args:
    proto: A `JunctionData` protobuf message.
    chunks: A sequence of `TensorChunk` protobuf messages.
    interval: Optional `Interval` object representing the genomic region
      containing the junctions. Only used if the proto does not have an
      interval.

  Returns:
    A `JunctionData` object.
  """
  values = tensor_utils.unpack_proto(proto.values, chunks)
  values = tensor_utils.upcast_floating(values)

  metadata = metadata_from_proto(
      dna_model_pb2.JunctionsMetadata(metadata=proto.metadata)
  )

  if proto.HasField('interval'):
    interval = genome.Interval.from_proto(proto.interval)

  return JunctionData(
      junctions=np.array(
          [genome.Interval.from_proto(j) for j in proto.junctions]
      ),
      values=values,
      metadata=metadata,
      interval=interval,
  )


def get_junctions_to_plot(
    *,
    predictions: JunctionData,
    name: str,
    strand: str,
    k_threshold: float | None = 0.0,
) -> list[genome.Junction]:
  """Gets a list of junctions to plot.

  Filters the junctions in the `predictions` by ontology term and strand, and
  applies a threshold on the `k` value (read count).

  Args:
    predictions: A `JunctionData` object containing junction predictions.
    name: The name to filter by.
    strand: The strand to filter by ('+' or '-').
    k_threshold: The minimum `k` value for a junction to be included. If None,
      use 5% of the maximum value.

  Returns:
    A list of `Junction` objects to plot.

  Raises:
    ValueError: If more than one track is found for the specified ontology term.
  """
  filtered = predictions.filter_by_name(name)
  if filtered.num_tracks > 1:
    raise ValueError(
        f'Expected only one ontology term, got {filtered.num_tracks}.'
    )
  if k_threshold is None:
    k_threshold = filtered.values.max() * 0.05
  # Round k for better visualization.
  filtered_junctions = []
  for interval, k in zip(filtered.junctions, filtered.values, strict=True):
    # Filter by threshold and strand.
    if interval.strand != strand:
      continue
    k = k.item()
    if k >= k_threshold:
      k = round(k, 2)

      filtered_junctions.append(
          genome.Junction(
              interval.chromosome,
              interval.start,
              interval.end,
              interval.strand,
              k=k,
          )
      )
  return filtered_junctions
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import genome
from alphagenome.data import junction_data
import numpy as np
import pandas as pd


class JunctionDataTest(parameterized.TestCase):

  def _assert_junction_data_equal(
      self,
      actual: junction_data.JunctionData,
      expected: junction_data.JunctionData,
      msg: ...,
  ) -> None:
    pd.testing.assert_frame_equal(actual.metadata, expected.metadata)
    np.testing.assert_array_equal(actual.junctions, expected.junctions)
    np.testing.assert_array_equal(actual.values, expected.values)
    self.assertEqual(actual.interval, expected.interval, msg)
    self.assertEqual(actual.uns, expected.uns, msg)

  def setUp(self):
    super().setUp()
    self.addTypeEqualityFunc(
        junction_data.JunctionData, self._assert_junction_data_equal
    )

  @parameterized.parameters([None, genome.Interval('chr1', 0, 100)])
  def test_proto_roundtrip(self, interval: genome.Interval | None):
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
        'biosample_name': ['Liver', 'Kidney'],
        'biosample_type': ['tissue', 'cell_line'],
        'gtex_tissue': ['liver', 'kidney'],
    })
    values = np.arange(8).reshape((4, 2)).astype(np.float32)
    junctions = junction_data.JunctionData(
        junctions, values, metadata, interval
    )
    proto, chunks = junctions.to_protos()
    round_trip = junction_data.from_protos(proto, chunks)
    self.assertEqual(junctions, round_trip)

  def test_from_protos_with_interval(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4).reshape((2, 2)).astype(np.float32)
    proto, chunks = junction_data.JunctionData(
        junctions, values, metadata
    ).to_protos()
    interval = genome.Interval('chr1', 0, 100)
    round_trip = junction_data.from_protos(proto, chunks, interval=interval)
    expected = junction_data.JunctionData(junctions, values, metadata, interval)
    self.assertEqual(round_trip, expected)

  def test_invalid_metadata_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar', 'baz']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.zeros((4, 2), dtype=np.float32)

    with self.assertRaisesRegex(
        ValueError, 'Number of tracks .* do not match.'
    ):
      junction_data.JunctionData(junctions, values, metadata)

  def test_invalid_junctions_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar', 'baz']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.zeros((4, 3), dtype=np.float32)

    with self.assertRaises(TypeError):
      junction_data.JunctionData(junctions, values, metadata)

  def test_duplicate_name_raises(self):
    metadata = pd.DataFrame({'name': ['foo', 'foo']})
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '+'),
    ])
    values = np.zeros((2, 2), dtype=np.float32)

    with self.assertRaisesRegex(
        ValueError, 'Metadata contain duplicated names'
    ):
      junction_data.JunctionData(junctions, values, metadata)

  def test_filter_by_ontology(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4).reshape((2, 2)).astype(np.float32)
    filtered = junction_data.JunctionData(
        junctions, values, metadata
    ).filter_by_ontology('UBERON:0000005')

    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 10, 11, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame(
            {'name': ['foo'], 'ontology_curie': ['UBERON:0000005']}
        ),
        values=np.array([[0], [2]], dtype=np.float32),
    )
    self.assertEqual(filtered, expected)

  def test_filter_to_strand(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr2', 10, 11, '-'),
        genome.Interval('chr2', 1, 2, '+'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)

    with self.subTest('positive_strand'):
      filtered = junction_data.JunctionData(
          junctions, values, metadata
      ).filter_to_positive_strand()

      expected = junction_data.JunctionData(
          junctions=np.array([
              genome.Interval('chr1', 10, 11, '+'),
              genome.Interval('chr2', 1, 2, '+'),
          ]),
          metadata=pd.DataFrame({'name': ['foo', 'bar']}),
          values=np.array([[0, 1], [6, 7]], dtype=np.float32),
      )
      self.assertEqual(filtered, expected)

    with self.subTest('negative_strand'):
      filtered = junction_data.JunctionData(
          junctions, values, metadata
      ).filter_to_negative_strand()
      expected = junction_data.JunctionData(
          junctions=np.array([
              genome.Interval('chr1', 10, 11, '-'),
              genome.Interval('chr2', 10, 11, '-'),
          ]),
          metadata=pd.DataFrame({'name': ['foo', 'bar']}),
          values=np.array([[2, 3], [4, 5]], dtype=np.float32),
      )
      self.assertEqual(filtered, expected)

  def test_filter_by_tissue(self):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'gtex_tissue': ['Brain_Cerebellum', 'Adipose_Subcutaneous'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
    ])
    values = np.arange(4).reshape((2, 2)).astype(np.float32)
    filtered = junction_data.JunctionData(
        junctions, values, metadata
    ).filter_by_tissue('Brain_Cerebellum')

    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 10, 11, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame(
            {'name': ['foo'], 'gtex_tissue': ['Brain_Cerebellum']}
        ),
        values=np.array([[0], [2]], dtype=np.float32),
    )

    self.assertEqual(filtered, expected)

  def test_intersect_with_interval(self):
    metadata = pd.DataFrame({'name': ['foo', 'bar']})
    junctions = np.array([
        genome.Interval('chr1', 18, 20, '+'),
        genome.Interval('chr1', 15, 18, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr1', 1, 2, '+'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)
    interval = genome.Interval('chr1', 8, 17)
    junctions = junction_data.JunctionData(junctions, values, metadata)
    filtered = junctions.intersect_with_interval(interval)
    expected = junction_data.JunctionData(
        junctions=np.array([
            genome.Interval('chr1', 15, 18, '+'),
            genome.Interval('chr1', 10, 11, '-'),
        ]),
        metadata=pd.DataFrame({'name': ['foo', 'bar']}),
        values=np.array([[2, 3], [4, 5]], dtype=np.float32),
    )
    self.assertEqual(filtered, expected)

  @parameterized.parameters([
      dict(
          name='foo',
          k_threshold=0.0,
          strand='+',
          expected=[
              genome.Junction('chr1', 10, 11, '+', k=0),
              genome.Junction('chr2', 10, 11, '+', k=4),
          ],
      ),
      dict(
          name='foo',
          k_threshold=0.0,
          strand='-',
          expected=[
              genome.Junction('chr1', 10, 11, '-', k=2),
              genome.Junction('chr2', 10, 11, '-', k=6),
          ],
      ),
      dict(
          name='bar',
          k_threshold=4,
          strand='+',
          expected=[
              genome.Junction('chr2', 10, 11, '+', k=5),
          ],
      ),
  ])
  def test_get_junctions_to_plot(self, name, k_threshold, strand, expected):
    metadata = pd.DataFrame({
        'name': ['foo', 'bar'],
        'ontology_curie': ['UBERON:0000005', 'UBERON:0000006'],
    })
    junctions = np.array([
        genome.Interval('chr1', 10, 11, '+'),
        genome.Interval('chr1', 10, 11, '-'),
        genome.Interval('chr2', 10, 11, '+'),
        genome.Interval('chr2', 10, 11, '-'),
    ])
    values = np.arange(8).reshape((4, 2)).astype(np.float32)
    predictions = junction_data.JunctionData(junctions, values, metadata)

    with self.subTest('test_junctions'):
      actual = junction_data.get_junctions_to_plot(
          predictions=predictions,
          name=name,
          strand=strand,
          k_threshold=k_threshold,
      )
      self.assertEqual(actual, expected)
    with self.subTest('test_normalize_values'):
      self.assertEqual(
          predictions.normalize_values(total_k=10.0).values.sum(), 10.0
      )


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Handling of biological ontologies."""

from collections.abc import Sequence
import dataclasses
import enum

from alphagenome.protos import dna_model_pb2
import immutabledict


class OntologyType(enum.IntEnum):
  """Supported ontology types.

  CLO: Cell Line Ontology.
  UBERON: Uber-anatomy ontology.
  CL: Cell Ontology.
  EFO: Experimental Factor Ontology.
  NTR: New Term Requested.
  """

  CLO = 1
  UBERON = 2
  CL = 3
  EFO = 4
  NTR = 5


_ONTOLOGY_TYPE_TO_PROTO_ENUM = immutabledict.immutabledict({
    OntologyType.CLO: dna_model_pb2.OntologyType.ONTOLOGY_TYPE_CLO,
    OntologyType.UBERON: dna_model_pb2.OntologyType.ONTOLOGY_TYPE_UBERON,
    OntologyType.CL: dna_model_pb2.OntologyType.ONTOLOGY_TYPE_CL,
    OntologyType.EFO: dna_model_pb2.OntologyType.ONTOLOGY_TYPE_EFO,
    OntologyType.NTR: dna_model_pb2.OntologyType.ONTOLOGY_TYPE_NTR,
})


@dataclasses.dataclass(frozen=True)
class OntologyTerm:
  """A single biological ontology term.

  Attributes:
    type: The ontology type.
    id: The ID of the term within the ontology.
  """

  type: OntologyType
  id: int

  @property
  def ontology_curie(self) -> str:
    """Returns the CURIE (Compact Uniform Resource Identifier) for the term."""
    return f'{self.type.name}:{self.id:07d}'

  def to_proto(self) -> dna_model_pb2.OntologyTerm:
    """Converts the ontology term to a protobuf message."""
    return dna_model_pb2.OntologyTerm(
        ontology_type=_ONTOLOGY_TYPE_TO_PROTO_ENUM[self.type], id=self.id
    )


def from_curie(ontology_curie: str) -> OntologyTerm:
  """Creates an `OntologyTerm` from a CURIE.

  Args:
    ontology_curie: The CURIE (Compact Uniform Resource Identifier) for the
      ontology term.

  Returns:
    An `OntologyTerm` object.
  """
  try:
    ontology_type, local_id = ontology_curie.split(':')
  except ValueError as e:
    raise ValueError(
        f'Invalid {ontology_curie=}. CURIEs must be of the form <type>:<id>.'
    ) from e
  try:
    ontology_type = OntologyType[ontology_type]
  except KeyError as e:
    raise ValueError(f'Cannot parse {ontology_type=}') from e
  return OntologyTerm(ontology_type, int(local_id))


def from_curies(ontology_curies: Sequence[str]) -> Sequence[OntologyTerm]:
  """Creates a list of `OntologyTerm` objects from a list of CURIEs.

  Args:
    ontology_curies: A list of CURIEs (Compact Uniform Resource Identifiers).

  Returns:
    A list of `OntologyTerm` objects.
  """
  return [from_curie(curie) for curie in ontology_curies]


def from_proto(proto: dna_model_pb2.OntologyTerm) -> OntologyTerm:
  """Creates an `OntologyTerm` from a protobuf message.

  Args:
    proto: An `OntologyTerm` protobuf message.

  Returns:
    An `OntologyTerm` object.
  """
  return OntologyTerm(
      OntologyType(proto.ontology_type),
      proto.id,
  )
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import ontology


class OntologyTest(parameterized.TestCase):

  def test_ontology_term_by_curie(self):
    term = ontology.from_curie('UBERON:0000005')
    self.assertEqual(term.ontology_curie, 'UBERON:0000005')
    self.assertEqual(term.type, ontology.OntologyType.UBERON)
    self.assertEqual(term.id, 5)

  @parameterized.parameters(
      ('UBERON:0000005',),
      ('CL:0000005',),
      ('EFO:0000005',),
      ('NTR:0000512',),
  )
  def test_proto_roundtrip(self, curie: str):
    term = ontology.from_curie(curie)
    proto = term.to_proto()
    round_trip = ontology.from_proto(proto)
    self.assertEqual(term, round_trip)

  def test_ontology_terms_from_curies(self):
    terms = ontology.from_curies(['UBERON:0000005', 'CL:0000005'])
    self.assertEqual(
        terms,
        [
            ontology.OntologyTerm(ontology.OntologyType.UBERON, 5),
            ontology.OntologyTerm(ontology.OntologyType.CL, 5),
        ],
    )

  @parameterized.named_parameters(
      ('invalid_curie', 'invalid:0000005', 'Cannot parse ontology_type'),
      ('lowercase_curie', 'uberon:0000005', 'Cannot parse ontology_type'),
      ('too_many_colons', 'UBERON:0000005:0000005', 'Invalid ontology_curie'),
      ('missing_colon', 'foo_bar', "Invalid ontology_curie='foo_bar'"),
      (
          'invalid_id',
          'UBERON:foo',
          r"invalid literal for int\(\) with base 10: 'foo'",
      ),
  )
  def test_invalid_curie_raises_error(self, curie: str, expected_error: str):
    with self.assertRaisesRegex(ValueError, expected_error):
      ontology.from_curie(curie)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Track data container analogous to AnnData."""

from collections.abc import Iterable, Sequence
import copy
import dataclasses
import enum
from typing import Any, Union

from alphagenome import tensor_utils
from alphagenome import typing
from alphagenome.data import genome
from alphagenome.data import ontology
from alphagenome.protos import dna_model_pb2
from alphagenome.protos import tensor_pb2
from jaxtyping import Bool, Float32, Int32  # pylint: disable=g-multiple-import, g-importing-member
import numpy as np
import pandas as pd

# Required columns: name, strand.
# Optional standardized columns: cell_type, assay, padding.
TrackMetadata = pd.DataFrame


@enum.unique
class AggregationType(enum.Enum):
  """Aggregation types for downsampling/upsampling track resolutions.

  SUM: Sum pooling, where values within a bin are summed. This is recommended
    for continuous tracks where the total value within a bin is meaningful (e.g.
    read counts, coverage).
  MAX: Max pooling, where the maximum value within a bin is selected. This is
    recommended for binary tracks (e.g., gene masks, regions of interest).
  """

  SUM = 'sum'
  MAX = 'max'


@typing.jaxtyped
@dataclasses.dataclass(frozen=True)
class TrackData:
  """Container for storing track values and metadata.

  `TrackData` stores multiple genomic tracks at the same resolution, stacked
  into an ND matrix of shape (positional_bins, num_tracks). It also contains
  metadata information as a pandas DataFrame with `num_tracks` rows.

  Metadata DataFrame has two main required columns:

    * name: The name of the track.
    * strand: The strand of the track ('+', '-', or '.').

  Other columns are optional.

  Valid shapes of `TrackData.values` are:

    * [positional_bins]
    * [positional_bins, num_tracks]
    * [positional_bins, positional_bins, num_tracks]
    * ...

  `TrackData` can store both model predictions and raw data. It can
  optionally hold information about the `genome.Interval` from which the data
  were derived and `.uns` for storing additional unstructured data.

  In addition to being a container, `TrackData` provides functionality for
  common aggregation and slicing operations.

  Attributes:
    values: A numpy array of floats or integers representing the track values.
      Positional axes have the same length. Example valid shapes are:
      [num_tracks], [positional_bins, num_tracks], and [positional_bins,
      positional_bins, num_tracks].
    metadata: A pandas DataFrame containing metadata for each track. The
      DataFrame must have at least two columns: 'name' and 'strand'.
    resolution: The resolution of the track data in base pairs.
    interval: An optional `Interval` object representing the genomic region.
    uns: An optional dictionary to store additional unstructured data.

  Raises:
    ValueError: If the number of tracks in `values` does not match the  number
      of rows in `metadata`, or if `metadata` contains duplicate (name, strand)
      pairs, or if the positional axes have different lengths, or if the
      interval width does not match the expected width.
  """

  # Use Union due to https://github.com/patrick-kidger/jaxtyping/issues/73.
  values: Union[
      Float32[np.ndarray, '*positional_bins num_tracks'],
      Int32[np.ndarray, '*positional_bins num_tracks'],
      Bool[np.ndarray, '*positional_bins num_tracks'],
  ]
  metadata: TrackMetadata
  resolution: int = 1
  interval: genome.Interval | None = None
  uns: dict[str, Any] | None = (
      # Unstructured data dict, analagous to anndata.AnnData.uns.
      None
  )

  def __post_init__(self):
    """Validates the consistency of the data."""
    if self.values.shape[-1] != len(self.metadata):
      raise ValueError(
          f'value number of tracks {self.values.shape[-1]} and '
          f'metadata {len(self.metadata)} do not match.'
      )

    if self.positional_axes:
      if len(set(np.array(self.values.shape)[self.positional_axes])) != 1:
        raise ValueError('All positional axes must have the same length.')

      if self.interval and self.interval.width != self.width:
        raise ValueError(
            f'Interval width must match expected width. {self.interval.width=},'
            f' {self.width=}'
        )

    if not {'name', 'strand'}.issubset(self.metadata.columns):
      raise ValueError('Metadata must contain columns "name" and "strand".')

    if self.metadata[['name', 'strand']].duplicated().any():
      raise ValueError(
          'Metadata contain duplicated values for (name, strand) tuples.'
      )

  @property
  def positional_axes(self) -> list[int]:
    """Returns a list of the positional axes."""
    return list(range(self.values.ndim - 1))

  @property
  def num_tracks(self) -> int:
    """Returns the number of tracks."""
    return self.values.shape[-1]

  @property
  def width(self) -> int:
    """Returns the interval width covered by the tracks."""
    if self.positional_axes:
      return self.values.shape[0] * self.resolution
    else:
      return 0

  @property
  def names(self) -> np.ndarray:
    """Returns an array of track names (not necessarily unique)."""
    return self.metadata['name'].values

  @property
  def strands(self) -> np.ndarray:
    """Returns an array of track strands."""
    return self.metadata['strand'].values

  @property
  def ontology_terms(self) -> Sequence[ontology.OntologyTerm | None] | None:
    """Returns a list of ontology terms (if available)."""
    if 'ontology_curie' in self.metadata.columns:
      return [
          ontology.from_curie(curie) if curie is not None else None
          for curie in self.metadata['ontology_curie'].values
      ]
    else:
      return None

  def copy(self) -> 'TrackData':
    """Returns a deep copy of the `TrackData` object."""
    if self.interval:
      interval = self.interval.copy()
    else:
      interval = None
    return TrackData(
        self.values.copy(),
        resolution=self.resolution,
        metadata=self.metadata.copy(),
        interval=interval,
        uns=copy.deepcopy(self.uns),
    )

  def bin_index(self, relative_position: int) -> int:
    """Returns the bin index for a relative position.

    Args:
      relative_position: The relative position within the interval.

    Returns:
      The corresponding bin index.
    """
    return relative_position // self.resolution

  def slice_by_positions(self, start: int, end: int) -> 'TrackData':
    """Slices the track data along the positional axes.

    The slicing follows Python slicing conventions (0 indexed, and includes
    elements up to end-1).

    Args:
      start: The 1-bp resolution start position for slicing.
      end: The 1-bp resolution end position for slicing.

    Returns:
      A new `TrackData` object with the sliced values.

    Raises:
      ValueError: If (end - start) is greater than the width, or if (end -
      start) is not divisible by the resolution.
    """
    if (end - start) > self.width:
      raise ValueError(
          'When slicing track data, (end - start) must be less than or '
          'equal to width.'
      )

    if (end - start) % self.resolution != 0:
      raise ValueError(
          f'end - start needs to be to be divisible by {self.resolution=}'
      )

    sl = slice(self.bin_index(start), self.bin_index(end))
    slice_list = [slice(None)] * self.values.ndim
    for i in self.positional_axes:
      slice_list[i] = sl

    interval = self.interval
    if interval:
      interval = genome.Interval(
          interval.chromosome,
          interval.start + start,
          interval.start + end,
          strand=interval.strand,
          name=interval.name,
          info=interval.info,
      )

    return TrackData(
        self.values[tuple(slice_list)],
        resolution=self.resolution,
        metadata=self.metadata,
        interval=interval,
        uns=self.uns,
    )

  def slice_by_interval(
      self, interval: genome.Interval, match_resolution: bool = False
  ) -> 'TrackData':
    """Slices the track data using a `genome.Interval`.

    Args:
      interval: The interval to slice to.
      match_resolution: If True, the interval will first be extended to make
        sure the width is divisible by resolution.

    Returns:
      A new `TrackData` object sliced to the interval.

    Raises:
      ValueError: If `.interval` is not specified or if the specified interval
        is not fully contained within the current interval.
    """
    if self.interval is None:
      raise ValueError(
          '.interval is needs to be specified for slice_by_interval.'
      )
    if not self.interval.contains(interval):
      raise ValueError(
          f'Interval {self.interval=} does not fully contain {interval=}.'
      )
    start = interval.start - self.interval.start
    end = interval.end - self.interval.start

    if match_resolution and self.resolution != 1:
      start = int(np.floor(start / self.resolution) * self.resolution)
      end = int(np.ceil(end / self.resolution) * self.resolution)
    return self.slice_by_positions(start, end)

  def pad(self, start_pad: int, end_pad: int) -> 'TrackData':
    """Pads the track data along positional axes.

    Args:
      start_pad: The amount of padding to add at the beginning.
      end_pad: The amount of padding to add at the end.

    Returns:
      A new `TrackData` object with padded values.

    Raises:
      ValueError: If `start_pad` or `end_pad` is not divisible by the
      resolution.
    """
    if start_pad == 0 and end_pad == 0:
      return self
    if start_pad % self.resolution != 0:
      raise ValueError(f'start_pad needs to be divisible by {self.resolution}')
    if end_pad % self.resolution != 0:
      raise ValueError(f'end_pad needs to be divisible by {self.resolution}')

    pad = [(0, 0)] * self.values.ndim
    for axis in self.positional_axes:
      pad[axis] = (start_pad // self.resolution, end_pad // self.resolution)

    return TrackData(
        np.pad(self.values, tuple(pad)),
        resolution=self.resolution,
        metadata=self.metadata,
        interval=None,  # Padding invalidates the interval.
        uns=self.uns,
    )

  def resize(self, width: int) -> 'TrackData':
    """Resizes the track data by cropping or padding with a fixed center.

    Args:
      width: The desired width in base pairs.

    Returns:
      A new `TrackData` object with resized values.

    Raises:
      ValueError: If `width` is not divisible by the resolution.
    """
    if width == self.width:
      return self
    elif width > self.width:
      if width % self.resolution != 0:
        raise ValueError(f'width needs to be divisible by {self.resolution}')
      pad_amount = (width - self.width) // self.resolution
      pad_start = (pad_amount // 2 + pad_amount % 2) * self.resolution
      pad_end = (pad_amount // 2) * self.resolution
      return self.pad(pad_start, pad_end)
    else:
      crop_amount = (self.width - width) // self.resolution
      start = (crop_amount // 2 + crop_amount % 2) * self.resolution
      return self.slice_by_positions(start, start + width)

  def upsample(
      self,
      resolution: int,
      aggregation_type: AggregationType = AggregationType.SUM,
  ) -> 'TrackData':
    """Upsamples the track data to a higher resolution by repeating existing values.

    Args:
      resolution: The desired resolution in base pairs.
      aggregation_type: The aggregation method to use for pooling the values.

    Returns:
      A new `TrackData` object with upsampled values.

    Raises:
      ValueError: If `resolution` is not lower than the current resolution
        or not divisible by the current resolution.
    """
    if resolution == self.resolution:
      return self
    if resolution > self.resolution:
      raise ValueError(f'Resolution must be lower than {self.resolution}')
    repeat = self.resolution // resolution
    if self.resolution % resolution != 0:
      raise ValueError(f'Resolution not divisible by {resolution}')

    values = self.values
    for axis in self.positional_axes:
      values = np.repeat(values, repeat, axis=axis)
      match aggregation_type:
        case AggregationType.SUM:
          values = values / repeat
        case AggregationType.MAX:
          pass
    return TrackData(
        values,
        resolution=resolution,
        metadata=self.metadata,
        interval=self.interval,
        uns=self.uns,
    )

  def downsample(
      self,
      resolution: int,
      aggregation_type: AggregationType = AggregationType.SUM,
  ) -> 'TrackData':
    """Downsamples the track data to a lower resolution using sum pooling.

    Args:
      resolution: The desired resolution in base pairs.
      aggregation_type: The aggregation method to use for pooling the values.

    Returns:
      A new `TrackData` object with downsampled values.

    Raises:
      ValueError: If `resolution` is not greater than the current resolution
        or not divisible by the current resolution.
    """
    if resolution == self.resolution:
      return self
    if resolution < self.resolution:
      raise ValueError(f'Resolution must be greater than {self.resolution}')
    if resolution % self.resolution != 0:
      raise ValueError(f'Resolution not divisible by {resolution}')
    pool_width = resolution // self.resolution

    values = self.values
    for axis in self.positional_axes:
      # Bring axis of interest to the front, reshape and aggregate, and reswap
      values = np.swapaxes(values, 0, axis)
      shape = list(values.shape)
      reshaped_values = values.reshape(
          [shape[0] // pool_width, pool_width] + shape[1:]
      )
      match aggregation_type:
        case AggregationType.SUM:
          values = reshaped_values.sum(axis=1)
        case AggregationType.MAX:
          values = reshaped_values.max(axis=1)
      values = np.swapaxes(values, 0, axis)

    return TrackData(
        values,
        resolution=resolution,
        metadata=self.metadata,
        interval=self.interval,
        uns=self.uns,
    )

  def change_resolution(
      self,
      resolution: int,
      aggregation_type: AggregationType = AggregationType.SUM,
  ) -> 'TrackData':
    """Changes the resolution of the track data.

    Args:
      resolution: The desired resolution in base pairs.
      aggregation_type: The aggregation method to use for pooling the values.

    Returns:
      A new `TrackData` object with the new resolution.
    """
    if resolution >= self.resolution:
      return self.downsample(resolution, aggregation_type)
    else:
      return self.upsample(resolution, aggregation_type)

  def filter_tracks(self, mask: np.ndarray | list[bool]) -> 'TrackData':
    """Filters tracks by a boolean mask.

    Args:
      mask: A boolean mask to select tracks.

    Returns:
      A new `TrackData` object with the filtered tracks.
    """
    return TrackData(
        self.values[..., mask],
        resolution=self.resolution,
        metadata=self.metadata.iloc[mask],
        interval=self.interval,
        uns=self.uns,
    )

  def filter_to_positive_strand(self) -> 'TrackData':
    """Filters tracks to the positive DNA strand."""
    return self.filter_tracks(self.strands == genome.STRAND_POSITIVE)

  def filter_to_negative_strand(self) -> 'TrackData':
    """Filters tracks to the negative DNA strand."""
    return self.filter_tracks(self.strands == genome.STRAND_NEGATIVE)

  def filter_to_nonnegative_strand(self) -> 'TrackData':
    """Filters tracks to the non-negative DNA strands (positive and unstranded)."""
    return self.filter_tracks(self.strands != genome.STRAND_NEGATIVE)

  def filter_to_nonpositive_strand(self) -> 'TrackData':
    """Filters tracks to the non-positive DNA strands (negative and unstranded)."""
    return self.filter_tracks(self.strands != genome.STRAND_POSITIVE)

  def filter_to_stranded(self) -> 'TrackData':
    """Filters tracks to stranded tracks (excluding unstranded)."""
    return self.filter_tracks(self.strands != genome.STRAND_UNSTRANDED)

  def filter_to_unstranded(self) -> 'TrackData':
    """Filters tracks to unstranded tracks."""
    return self.filter_tracks(self.strands == genome.STRAND_UNSTRANDED)

  def select_tracks_by_index(
      self, idx: np.ndarray | Sequence[int]
  ) -> 'TrackData':
    """Selects tracks by numerical index.

    Args:
      idx: A list or array of numerical indices to select tracks.

    Returns:
      A new `TrackData` object with the selected tracks.
    """
    return TrackData(
        self.values[..., idx],
        resolution=self.resolution,
        metadata=self.metadata.iloc[idx],
        interval=self.interval,
        uns=self.uns,
    )

  def select_tracks_by_name(
      self, names: np.ndarray | Sequence[str]
  ) -> 'TrackData':
    """Selects tracks by name.

    Args:
      names: A list or array of track names to select.

    Returns:
      A new `TrackData` object with the selected tracks.
    """
    track_idx = pd.Series(np.arange(self.num_tracks), index=self.names)
    return self.select_tracks_by_index(track_idx.loc[names].values)

  def groupby(self, column: str) -> dict[str, 'TrackData']:
    """Splits tracks into groups based on a metadata column.

    This method splits the tracks in the `TrackData` object into separate
    `TrackData` objects based on the unique values in the specified metadata
    column. It returns a dictionary where the keys are the  unique values in
    the column, and the values are new `TrackData` objects containing the
    tracks corresponding to each key.

    Args:
      column: The name of the metadata column to split by.

    Returns:
      A dictionary mapping unique values in the column to `TrackData` objects
      containing the corresponding tracks.
    """
    output = {}
    for key in self.metadata[column].unique():
      mask = (self.metadata[column] == key).values
      output[key] = self.filter_tracks(mask)
    return output

  def _reverse_complement_idx(self) -> np.ndarray:
    """Gets indices for reverse complementing the tracks.

    Returns:
      An array of indices that reorders the tracks to achieve reverse
      complementation.

    Raises:
      ValueError: If not all stranded tracks have both '+' and '-' strands,
         or if the number of '+' and '-' stranded tracks is not equal.
    """
    df_strands = pd.DataFrame({
        'name': self.names,
        'strand': self.strands,
        'old_idx': np.arange(self.num_tracks),
    })
    df_strands = df_strands[df_strands.strand != genome.STRAND_UNSTRANDED]
    df_strands.sort_values(['strand', 'name'], inplace=True)
    if np.all(df_strands.groupby('name').size() != 2):
      raise ValueError('Not all stranded tracks have both + and - strand.')
    if (df_strands.strand == genome.STRAND_POSITIVE).sum() != (
        df_strands.strand == genome.STRAND_NEGATIVE
    ).sum():
      raise ValueError(
          'We need to have the exact same number of + and - stranded tracks'
      )
    new_idx = df_strands.old_idx.values.reshape((2, -1))[::-1].ravel()
    # Swap strands by idx.
    idx = np.arange(self.num_tracks)
    idx[df_strands.old_idx.values] = new_idx
    return idx

  def reverse_complement(self) -> 'TrackData':
    """Reverse complements the track data and interval if present.

    Returns:
      A new `TrackData` object with reverse complemented tracks.
    """
    if self.interval:
      # Note that the interval needs to be stranded in order to perform
      # this operation.
      interval = self.interval.swap_strand()
    else:
      interval = None

    idx = self._reverse_complement_idx()
    slices = [slice(None)] * self.values.ndim
    slices[-1] = idx
    for axis in self.positional_axes:
      slices[axis] = slice(None, None, -1)

    return TrackData(
        self.values[tuple(slices)],
        resolution=self.resolution,
        metadata=self.metadata.iloc[idx],
        interval=interval,
        uns=self.uns,
    )

  def _check_track_data_compatibility(self, other: 'TrackData') -> None:
    """Checks if two `TrackData` objects are compatible for sum/diff.

    Args:
      other: The other `TrackData` object to compare.

    Raises:
      TypeError: If `other` is not a `TrackData` object.
      ValueError: If the intervals, resolutions, shapes, or metadata
        shapes don't match between the two objects.
    """
    if not isinstance(other, TrackData):
      raise TypeError(
          f'Unsupported type "{type(other)}". Must be a TrackData object'
      )
    if self.interval != other.interval:
      raise ValueError('Intervals must match for the two TrackData objects.')
    if self.resolution != other.resolution:
      raise ValueError('Resolutions must match for the two TrackData objects.')
    if self.values.shape != other.values.shape:
      raise ValueError('Shapes must match for the two TrackData objects.')
    if self.metadata.shape != other.metadata.shape:
      raise ValueError(
          'Metadata shapes must match for the two TrackData objects.'
      )

  def __add__(self, other: 'TrackData') -> 'TrackData':
    """Adds the values of two `TrackData` objects.

    Args:
      other: The `TrackData` object to add.

    Returns:
      A new `TrackData` object with the summed values.

    Raises:
      ValueError: If the objects are not compatible (see
        `_check_track_data_compatibility`).
      TypeError: If `other` is not a `TrackData` object.
    """
    self._check_track_data_compatibility(other)
    new_values = self.values + other.values
    return TrackData(
        values=new_values,
        metadata=self.metadata,
        resolution=self.resolution,
        interval=self.interval,
        uns=self.uns,
    )

  def __sub__(self, other: 'TrackData') -> 'TrackData':
    """Subtracts the values of two `TrackData` objects.

    Args:
      other: The `TrackData` object to subtract.

    Returns:
      A new `TrackData` object with the difference of the values.

    Raises:
      ValueError: If the objects are not compatible (see
        `_check_track_data_compatibility`).
      TypeError: If `other` is not a `TrackData` object.
    """
    self._check_track_data_compatibility(other)
    new_values = self.values - other.values
    return TrackData(
        values=new_values,
        metadata=self.metadata,
        resolution=self.resolution,
        interval=self.interval,
        uns=self.uns,
    )

  def to_protos(
      self,
      *,
      bytes_per_chunk: int = 0,
      compression_type: tensor_pb2.CompressionType = (
          tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE
      ),
  ) -> tuple[dna_model_pb2.TrackData, Sequence[tensor_pb2.TensorChunk]]:
    """Serializes `TrackData` to protobuf messages.

    Args:
      bytes_per_chunk: The maximum number of bytes per tensor chunk.
      compression_type: The compression type to use for the tensor chunks.

    Returns:
      A tuple containing the `TrackData` protobuf message and a sequence of
      `TensorChunk` protobuf messages.
    """
    tensor, chunks = tensor_utils.pack_tensor(
        self.values,
        bytes_per_chunk=bytes_per_chunk,
        compression_type=compression_type,
    )
    return (
        dna_model_pb2.TrackData(
            values=tensor,
            metadata=metadata_to_proto(self.metadata).metadata,
            resolution=self.resolution,
            interval=self.interval.to_proto() if self.interval else None,
        ),
        chunks,
    )


def concat(
    track_datas: Sequence[TrackData],
    extra_metadata_name_and_keys: (
        tuple[str, Sequence[str | int | float]] | None
    ) = None,
) -> TrackData:
  """Concatenates multiple `TrackData` objects along the track dimension.

  This function combines multiple `TrackData` objects into a single object
  by concatenating their values and metadata. The resulting `TrackData`
  object will have the same resolution and interval as the input objects.

  Args:
    track_datas: A sequence of `TrackData` objects to concatenate. All objects
      must have the same resolution, interval, and width.
    extra_metadata_name_and_keys: An optional tuple specifying a new metadata
      column to add. The first element is the column name, and the second is a
      sequence of values to populate the column.

  Returns:
    A new `TrackData` object containing the concatenated data.

  Raises:
    ValueError: If the input `TrackData` objects have different resolutions,
      intervals, or widths, or if the length of
      `extra_metadata_name_and_keys[1]` does not match the length of
      `track_datas`.
  """
  if len(set(x.resolution for x in track_datas)) != 1:
    raise ValueError('Track data contain multiple resolutions')
  if len(set(str(x.interval) for x in track_datas)) != 1:
    raise ValueError('Track data contain multiple intervals')
  if len(set(x.width for x in track_datas)) != 1:
    raise ValueError('Track data are of different width')
  if extra_metadata_name_and_keys:
    if len(extra_metadata_name_and_keys[1]) != len(track_datas):
      raise ValueError(
          'Second element of new_metadata_name_and_keys must be the same'
          ' length as track_datas'
      )

  concatenated_metadata = (
      pd.concat(
          [x.metadata for x in track_datas],
          keys=extra_metadata_name_and_keys[1]
          if extra_metadata_name_and_keys
          else None,
          names=[extra_metadata_name_and_keys[0]]
          if extra_metadata_name_and_keys
          else None,
      )
      .reset_index(level=0, drop=extra_metadata_name_and_keys is None)
      .reset_index(drop=True)
  )
  return TrackData(
      np.concatenate(
          [x.values for x in track_datas], axis=track_datas[0].values.ndim - 1
      ),
      resolution=track_datas[0].resolution,
      metadata=concatenated_metadata,
      interval=track_datas[0].interval,
      uns=None,
  )


def interleave(
    track_datas: Sequence[TrackData], name_prefixes: Sequence[str]
) -> TrackData:
  """Interleaves multiple `TrackData` objects by alternating rows.

  This function combines multiple `TrackData` objects into a single object
  by interleaving their rows and metadata. This interleaves operation alternates
  between the trackdatas, like shuffling cards, i.e., 'abcd' interleaved with
  'efgh' would be "aebfcgdh". The resulting `TrackData` object will have the
  same resolution and interval as the input objects, but the number of tracks
  will be the sum of the tracks in the input objects.

  Args:
    track_datas: A sequence of `TrackData` objects to interleave. All objects
      must have the same shape, resolution, and interval. The order in this list
      will determine the interleaving order.
    name_prefixes: A sequence of name prefixes to add to the track names in the
      metadata to ensure uniqueness of (name, strand) pairs.

  Returns:
    A new `TrackData` object containing the interleaved data.

  Raises:
    ValueError: If the input `TrackData` objects have different shapes,
      resolutions, or intervals.
  """
  # Checks on the track data.
  shapes = set(data.values.shape for data in track_datas)
  if len(shapes) != 1:
    raise ValueError(
        'Cannot interleave track data which have different shapes. '
        f'Detected shapes: {shapes}'
    )

  if any(data.resolution != track_datas[0].resolution for data in track_datas):
    raise ValueError(
        'Cannot interleave track data which have different resolutions. '
        f'Detected shapes: {shapes}'
    )

  if any(data.interval != track_datas[0].interval for data in track_datas):
    raise ValueError(
        'Cannot interleave track data which have different intervals. '
    )

  # Interleave arrays.
  shape = list(track_datas[0].values.shape)
  shape[-1] = shape[-1] * len(track_datas)
  interleaved_data = np.empty(tuple(shape), dtype=track_datas[0].values.dtype)

  for i, data in enumerate(track_datas):
    interleaved_data[..., i :: len(track_datas)] = data.values

  # Interleave metadata.
  metadatas = []
  for prefix, data in zip(name_prefixes, track_datas):
    metadata = data.metadata.copy()
    metadata['name'] = prefix + metadata['name']
    metadatas.append(metadata)

  # Assign a new index idx that, when sorted, will produce an interleave.
  interleaved_metadata = (
      pd.concat([
          metadata.assign(
              idx=np.arange(
                  stop=(len(metadata) * len(track_datas)),
                  step=len(track_datas),
              )
              + i
          )
          for i, metadata in enumerate(metadatas)
      ])
      .sort_values('idx')
      .drop('idx', axis=1)
      .reset_index(drop=True)
  )

  return TrackData(
      values=interleaved_data,
      metadata=interleaved_metadata,
      resolution=track_datas[0].resolution,
      interval=track_datas[0].interval,
      uns={'num_interleaved_trackdatas': len(track_datas)},
  )


def metadata_to_proto(
    metadata: TrackMetadata,
) -> dna_model_pb2.TracksMetadata:
  """Converts track metadata to a `TracksMetadata` protobuf message.

  Args:
    metadata: A pandas DataFrame containing track metadata.

  Returns:
    A `TracksMetadata` protobuf message.
  """
  names = metadata['name']
  default_values = [None] * len(names)

  columns = zip(
      metadata['name'],
      metadata['strand'],
      metadata.get('ontology_curie', default_values),
      metadata.get('biosample_type', default_values),
      metadata.get('biosample_name', default_values),
      metadata.get('biosample_life_stage', default_values),
      metadata.get('transcription_factor', default_values),
      metadata.get('histone_mark', default_values),
      metadata.get('gtex_tissue', default_values),
      metadata.get('Assay title', default_values),
      metadata.get('data_source', default_values),
      metadata.get('genetically_modified', default_values),
      metadata.get('endedness', default_values),
      metadata.get('nonzero_mean', default_values),
      strict=True,
  )

  metadata_protos = []
  for (
      name,
      strand,
      ontology_curie,
      biosample_type,
      biosample_name,
      biosample_life_stage,
      transcription_factor,
      histone_mark,
      gtex_tissue,
      assay,
      data_source,
      genetically_modified,
      endedness,
      nonzero_mean,
  ) in columns:
    if biosample_type:
      biosample = dna_model_pb2.Biosample(
          name=biosample_name,
          type=dna_model_pb2.BiosampleType.Value(
              f'BIOSAMPLE_TYPE_{biosample_type.upper()}'
          ),
          stage=biosample_life_stage,
      )
    else:
      biosample = None
    if endedness is not None:
      match endedness:
        case 'paired':
          endedness = dna_model_pb2.Endedness.ENDEDNESS_PAIRED
        case 'single':
          endedness = dna_model_pb2.Endedness.ENDEDNESS_SINGLE
        case _:
          raise ValueError(f'Unknown endedness: {endedness}')

    metadata_protos.append(
        dna_model_pb2.TrackMetadata(
            name=name,
            strand=genome.Strand.from_str(strand).to_proto()
            if strand
            else None,
            ontology_term=ontology.from_curie(ontology_curie).to_proto()
            if ontology_curie
            else None,
            biosample=biosample,
            transcription_factor_code=transcription_factor
            if isinstance(transcription_factor, str)
            else None,
            histone_mark_code=histone_mark
            if isinstance(histone_mark, str)
            else None,
            gtex_tissue=gtex_tissue,
            assay=assay,
            data_source=data_source,
            genetically_modified=genetically_modified,
            endedness=endedness,
            nonzero_mean=nonzero_mean,
        )
    )

  return dna_model_pb2.TracksMetadata(metadata=metadata_protos)


def metadata_from_proto(
    proto: dna_model_pb2.TracksMetadata,
) -> TrackMetadata:
  """Creates track metadata from a `TracksMetadata` protobuf message.

  Args:
    proto: A `TracksMetadata` protobuf message.

  Returns:
    A pandas DataFrame containing track metadata.
  """
  metadata = []
  for track_proto in proto.metadata:
    track_metadata = {
        'name': track_proto.name,
        'strand': str(genome.Strand.from_proto(track_proto.strand)),
    }

    if track_proto.HasField('assay'):
      track_metadata['Assay title'] = track_proto.assay

    if track_proto.HasField('ontology_term'):
      track_metadata['ontology_curie'] = ontology.from_proto(
          track_proto.ontology_term
      ).ontology_curie

    if track_proto.HasField('biosample'):
      track_metadata['biosample_name'] = track_proto.biosample.name
      track_metadata['biosample_type'] = (
          dna_model_pb2.BiosampleType.Name(track_proto.biosample.type)
          .removeprefix('BIOSAMPLE_TYPE_')
          .lower()
      )
      if track_proto.biosample.HasField('stage'):
        track_metadata['biosample_life_stage'] = track_proto.biosample.stage

    if track_proto.HasField('transcription_factor_code'):
      track_metadata['transcription_factor'] = (
          track_proto.transcription_factor_code
      )

    if track_proto.HasField('histone_mark_code'):
      track_metadata['histone_mark'] = track_proto.histone_mark_code

    if track_proto.HasField('gtex_tissue'):
      track_metadata['gtex_tissue'] = track_proto.gtex_tissue

    if track_proto.HasField('data_source'):
      track_metadata['data_source'] = track_proto.data_source

    if track_proto.HasField('endedness'):
      track_metadata['endedness'] = (
          dna_model_pb2.Endedness.Name(track_proto.endedness)
          .removeprefix('ENDEDNESS_')
          .lower()
      )

    if track_proto.HasField('genetically_modified'):
      track_metadata['genetically_modified'] = track_proto.genetically_modified

    if track_proto.HasField('nonzero_mean'):
      track_metadata['nonzero_mean'] = track_proto.nonzero_mean

    metadata.append(track_metadata)
  if metadata:
    return pd.DataFrame(metadata)
  else:
    return pd.DataFrame(columns=['name', 'strand'])


def from_protos(
    proto: dna_model_pb2.TrackData,
    chunks: Iterable[tensor_pb2.TensorChunk] = (),
    *,
    interval: genome.Interval | None = None,
) -> TrackData:
  """Creates a `TrackData` object from protobuf messages.

  Args:
    proto: A `TrackData` protobuf message.
    chunks: A sequence of `TensorChunk` protobuf messages.
    interval: Optional `Interval` object representing the genomic region
      containing the tracks. Only used if the proto does not have an interval.

  Returns:
    A `TrackData` object.
  """
  metadata = metadata_from_proto(
      dna_model_pb2.TracksMetadata(metadata=proto.metadata)
  )

  values = tensor_utils.unpack_proto(proto.values, chunks)
  values = tensor_utils.upcast_floating(values)
  resolution = proto.resolution if proto.HasField('resolution') else 1
  if proto.HasField('interval'):
    interval = genome.Interval.from_proto(proto.interval)

  return TrackData(values, metadata, resolution=resolution, interval=interval)
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome import tensor_utils
from alphagenome.data import genome
from alphagenome.data import track_data
from alphagenome.protos import dna_model_pb2
import jaxtyping
import ml_dtypes
import numpy as np
import pandas as pd


class TrackDataInitTest(parameterized.TestCase):

  @parameterized.product(copy=[True, False], include_ontologies=[True, False])
  def test_valid_init_properties(self, copy: bool, include_ontologies: bool):
    values = np.arange(15).reshape((5, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    if include_ontologies:
      metadata['ontology_curie'] = [
          'UBERON:0000005',
          'UBERON:0000007',
          None,
      ]
    tdata = track_data.TrackData(values, metadata)
    if copy:
      tdata = tdata.copy()
    self.assertListEqual(tdata.positional_axes, [0])
    self.assertEqual(tdata.num_tracks, 3)
    self.assertEqual(tdata.width, 5)
    self.assertEqual(tdata.resolution, 1)
    self.assertListEqual(list(tdata.names), ['first', 'first', 'second'])
    self.assertListEqual(list(tdata.strands), ['+', '-', '.'])
    if include_ontologies:
      self.assertEqual(
          [
              o.ontology_curie if o is not None else None
              for o in tdata.ontology_terms
          ],
          metadata['ontology_curie'].tolist(),
      )
    else:
      self.assertIsNone(tdata.ontology_terms)

  @parameterized.product(
      include_ontologies=[True, False],
      bytes_per_chunk=[4, 8],
      dtypes=[np.float32, np.int32],
      resolution=[1, 128],
      include_interval=[True, False],
      include_biosample=[True, False],
      include_transcription_factor=[True, False],
      include_histone_mark=[True, False],
      include_gtex_tissue=[True, False],
      include_endedness=[True, False],
      include_genetically_modified=[True, False],
      include_data_source=[True, False],
      include_nonzero_mean=[True, False],
      override_interval=[True, False],
  )
  def test_proto_roundtrip(
      self,
      include_ontologies: bool,
      bytes_per_chunk: int,
      dtypes: np.dtype,
      resolution: int,
      include_interval: bool,
      include_biosample: bool,
      include_transcription_factor: bool,
      include_histone_mark: bool,
      include_gtex_tissue: bool,
      include_endedness: bool,
      include_genetically_modified: bool,
      include_data_source: bool,
      include_nonzero_mean: bool,
      override_interval: bool,
  ):
    df = pd.DataFrame({
        'name': [f'track_{i}' for i in range(7)],
        'strand': ['.', '+', '-', '.', '+', '-', '.'],
        'Assay title': ['foo', 'bar', 'baz', 'qux', 'quux', 'wuz', 'buz'],
    })
    if include_ontologies:
      df['ontology_curie'] = [
          'UBERON:0000005',
          'UBERON:0000007',
          'UBERON:0000007',
          'UBERON:0000007',
          None,
          None,
          None,
      ]
    if include_biosample:
      df['biosample_name'] = [f'biosample_{i}' for i in range(6)] + [None]
      df['biosample_type'] = [
          'primary_cell',
          'in_vitro_differentiated_cells',
          'cell_line',
          'tissue',
          'technical_sample',
          'organoid',
          None,
      ]
      df['biosample_life_stage'] = [
          'adult',
          'adult',
          None,
          'newborn',
          'child',
          'embryonic',
          None,
      ]
    if include_transcription_factor:
      df['transcription_factor'] = [
          'BCLAF1',
          'BRF2',
          'CBFA2T3',
          'CEBPB',
          'COPS2',
          'POLR2AphosphoS5',
          None,
      ]
    if include_histone_mark:
      df['histone_mark'] = [
          'H2AFZ',
          'H2AK5AC',
          'H2BK120AC',
          'H2BK12AC',
          'H2BK20AC',
          'H2BK5AC',
          None,
      ]
    if include_gtex_tissue:
      df['gtex_tissue'] = [
          'Liver',
          '',
          '',
          'Brain_Hippocampus',
          'Pancreas',
          'Artery_Aorta',
          None,
      ]
    if include_data_source:
      df['data_source'] = [
          'encode',
          'encode',
          'encode',
          'fantom',
          'fantom',
          'gtex',
          None,
      ]
    if include_endedness:
      df['endedness'] = [
          'paired',
          'single',
          'paired',
          'single',
          'paired',
          'single',
          None,
      ]
    if include_genetically_modified:
      df['genetically_modified'] = [
          True,
          False,
          True,
          False,
          True,
          False,
          None,
      ]
    if include_nonzero_mean:
      df['nonzero_mean'] = [1.1, None, 1.1, 1.1, 1.1, 0.6, None]

    values = np.array(
        [
            [0.0, 0.2, 0.3, 0.4, 0.5, 0.1, 0.1],
            [0.1, 0.3, 0.5, 0.6, 0.7, 0.1, 0.1],
            [0.2, 0.4, 0.7, 0.8, 0.9, 0.1, 0.1],
        ],
        dtype=dtypes,
    )
    expected_interval = (
        genome.Interval('chr1', 0, values.shape[0] * resolution)
        if include_interval or override_interval
        else None
    )

    metadata = track_data.TrackData(
        values=values,
        metadata=df,
        resolution=resolution,
        interval=genome.Interval('chr1', 0, values.shape[0] * resolution)
        if include_interval
        else None,
    )

    proto, chunks = metadata.to_protos(bytes_per_chunk=bytes_per_chunk)
    roundtrip = track_data.from_protos(
        proto,
        chunks,
        interval=genome.Interval('chr1', 0, values.shape[0] * resolution)
        if override_interval
        else None,
    )

    np.testing.assert_array_equal(roundtrip.values, values)
    pd.testing.assert_frame_equal(roundtrip.metadata, df)
    self.assertEqual(roundtrip.resolution, resolution)
    self.assertEqual(roundtrip.interval, expected_interval)

  @parameterized.product(
      bytes_per_chunk=[0, 4, 8], dtype=[ml_dtypes.bfloat16, np.float16]
  )
  def test_from_low_precision_proto(self, bytes_per_chunk, dtype):
    values = np.array(
        [
            [0.0, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.3, 0.5, 0.6, 0.7],
            [0.2, 0.4, 0.7, 0.8, 0.9],
        ],
        dtype=dtype,
    )
    metadata = pd.DataFrame({
        'name': ['track_0', 'track_1', 'track_2', 'track_3', 'track_4'],
        'strand': ['.'] * 5,
    })
    tensor, chunks = tensor_utils.pack_tensor(
        values, bytes_per_chunk=bytes_per_chunk
    )
    proto = dna_model_pb2.TrackData(
        values=tensor,
        metadata=track_data.metadata_to_proto(metadata).metadata,
    )
    roundtrip = track_data.from_protos(proto, chunks)
    np.testing.assert_array_equal(roundtrip.values, values.astype(np.float32))
    pd.testing.assert_frame_equal(roundtrip.metadata, metadata)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_valid_positional_axis(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata)
    self.assertLen(tdata.positional_axes, num_positional)

  def test_invalid_init(self):
    values = np.arange(12).reshape((2, 2, 3)).astype(np.int32)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    with self.assertRaises(ValueError):
      # Missing strand
      track_data.TrackData(values, metadata[['name', 'other']])
    with self.assertRaises(ValueError):
      # Missing name
      track_data.TrackData(values, metadata[['strand', 'other']])
    with self.assertRaises(ValueError):
      # Not matching number of tracks
      track_data.TrackData(values[:, :, :2], metadata)
    with self.assertRaises(ValueError):
      # Not matching positional axis
      track_data.TrackData(values[:1], metadata)
    with self.assertRaises(ValueError):
      # Not matching interval width
      track_data.TrackData(
          values, metadata, interval=genome.Interval('chr1', 0, 3)
      )

  def test_invalid_value_types_raises(self):
    values = np.array(['foo', 'bar', 'baz'], dtype=str)
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    with self.assertRaises(jaxtyping.TypeCheckError):
      track_data.TrackData(values, metadata)


class TrackDataSlicingTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_slice_by_positions(self, num_positional: int):
    # Values are [0,1,2] if num_positional=0, [[0,1,2],[3,4,5]] if
    # num_positional=1, etc.
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    interval = genome.Interval('chr1', 0, 4)
    tdata = track_data.TrackData(
        values, metadata, resolution=2, interval=interval
    )
    assert tdata.interval is not None
    self.assertIsNotNone(tdata.interval)
    self.assertEqual(tdata.interval.start, 0)
    self.assertEqual(tdata.interval.end, 4)
    # Note that track data with no positional axes has a width of 0 and so
    # cannot be sliced in this way.
    if num_positional:
      # Slicing to the full width (no-op).
      tdata2 = tdata.slice_by_positions(0, 4)
      assert tdata2.interval is not None
      self.assertEqual(tdata2.width, tdata.width)
      # Slicing to half the width.
      tdata2 = tdata.slice_by_positions(0, 2)
      self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
      self.assertEqual(tdata2.interval.start, 0)
      self.assertEqual(tdata2.interval.end, 2)
      self.assertEqual(tdata2.width, tdata2.interval.width)
      self.assertEqual(tdata2.width, 2)
      # Fails because (end - start) is not evenly divisible by resolution.
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 3)
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 1)
    # Fails because there are no positional axes to slice into.
    else:
      self.assertEqual(tdata.width, 0)
      with self.assertRaises(ValueError):
        tdata.slice_by_positions(0, 4)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_slice_by_interval(self, num_positional: int):
    # Values are [0,1,2] if num_positional=0, [[0,1,2],[3,4,5]] if
    # num_positional=1, etc.
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    interval = genome.Interval('chr1', 1, 5)
    tdata = track_data.TrackData(
        values, metadata, resolution=2, interval=interval
    )
    assert tdata.interval is not None

    if num_positional:
      # Slicing to the full width (no-op).
      tdata2 = tdata.slice_by_interval(interval)
      assert tdata2.interval is not None
      self.assertEqual(tdata2.width, tdata.width)
      # Slicing to half the width.
      tdata2 = tdata.slice_by_interval(genome.Interval('chr1', 1, 3))
      self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 3)
      self.assertEqual(tdata2.width, tdata2.interval.width)
      self.assertEqual(tdata2.width, 2)
      # Fails because (end - start) is not evenly divisible by resolution.
      with self.assertRaises(ValueError):
        tdata.slice_by_interval(genome.Interval('chr1', 1, 4))
      with self.assertRaises(ValueError):
        tdata.slice_by_interval(genome.Interval('chr1', 1, 2))

      # Same would work if we set match_resolution=True.
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 1, 4), match_resolution=True
      )
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 5)
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 2, 5), match_resolution=True
      )
      self.assertEqual(tdata2.interval.start, 1)
      self.assertEqual(tdata2.interval.end, 5)
      tdata2 = tdata.slice_by_interval(
          genome.Interval('chr1', 3, 5), match_resolution=True
      )
      self.assertEqual(tdata2.interval.start, 3)
      self.assertEqual(tdata2.interval.end, 5)
    else:
      # Fails because there are no positional axes to slice into.
      self.assertEqual(tdata.width, 0)
      with self.assertRaises(ValueError):
        tdata.slice_by_interval(interval)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_pad(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    if num_positional:
      self.assertEqual(tdata.width, 4)
    tdata2 = tdata.pad(0, 0)
    self.assertEqual(tdata2.width, tdata.width)
    tdata2 = tdata.pad(2, 0)
    self.assertEqual(tdata2.values.shape, tuple([3] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 6)
    with self.assertRaises(ValueError):
      tdata.pad(1, 1)

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_resize(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(
        values,
        metadata,
        resolution=2,
        interval=(genome.Interval('chr1', 0, 4) if num_positional else None),
    )
    if num_positional:
      self.assertEqual(tdata.width, 4)
    tdata2 = tdata.resize(4)
    self.assertEqual(tdata2.width, tdata.width)
    tdata2 = tdata.resize(6)
    self.assertEqual(tdata2.values.shape, tuple([3] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 6)
    tdata2 = tdata.resize(2)
    self.assertEqual(tdata2.values.shape, tuple([1] * num_positional + [3]))
    if num_positional:
      self.assertEqual(tdata2.width, 2)
    # Pad and crop to reach the same original array.
    tdata2 = tdata.resize(6).resize(4)
    if num_positional:
      self.assertEqual(tdata2.width, 4)
    self.assertTrue(np.all(tdata2.values == tdata.values))
    if num_positional:
      with self.assertRaises(ValueError):
        tdata.resize(5)


class TrackDataUpDownSampleTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=1, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=2, aggregation_type=track_data.AggregationType.SUM),
      dict(num_positional=0, aggregation_type=track_data.AggregationType.MAX),
      dict(num_positional=1, aggregation_type=track_data.AggregationType.MAX),
      dict(num_positional=2, aggregation_type=track_data.AggregationType.MAX),
  ])
  def test_upsample(
      self, num_positional: int, aggregation_type: track_data.AggregationType
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.upsample(resolution=1, aggregation_type=aggregation_type)
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(tdata2.values.shape, tuple([4] * num_positional + [3]))
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())
    with self.assertRaises(ValueError):
      tdata.upsample(resolution=4)

  @parameterized.parameters([
      dict(
          num_positional=0,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          aggregation_type=track_data.AggregationType.MAX,
      ),
  ])
  def test_downsample(
      self, num_positional: int, aggregation_type: track_data.AggregationType
  ):
    values = (
        np.arange(4**num_positional * 3)
        .reshape([4] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=1)
    tdata2 = tdata.downsample(resolution=2, aggregation_type=aggregation_type)
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [3]))
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaises(ValueError):
      tdata.downsample(resolution=1)

  @parameterized.parameters([
      dict(
          num_positional=0,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          resolution=1,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=1,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=2,
          resolution=4,
          aggregation_type=track_data.AggregationType.SUM,
      ),
      dict(
          num_positional=0,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          resolution=1,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=0,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=1,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
      dict(
          num_positional=2,
          resolution=4,
          aggregation_type=track_data.AggregationType.MAX,
      ),
  ])
  def test_change_resolution(
      self,
      num_positional: int,
      resolution: int,
      aggregation_type: track_data.AggregationType,
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.float32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.change_resolution(
        resolution=resolution, aggregation_type=aggregation_type
    )
    self.assertEqual(tdata2.width, tdata.width)
    self.assertEqual(
        tdata2.values.shape,
        tuple([tdata2.width // resolution] * num_positional + [3]),
    )
    if aggregation_type == track_data.AggregationType.SUM:
      self.assertEqual(tdata2.values.sum(), tdata.values.sum())
    elif aggregation_type == track_data.AggregationType.MAX:
      self.assertEqual(tdata2.values.max(), tdata.values.max())


class TrackDataTrackSubsetTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_tracks(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_tracks([False, True, False])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['first'])
    self.assertListEqual(list(tdata2.strands), ['-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0, strand='+'),
      dict(num_positional=1, strand='+'),
      dict(num_positional=2, strand='+'),
      dict(num_positional=0, strand='-'),
      dict(num_positional=1, strand='-'),
      dict(num_positional=2, strand='-'),
      dict(num_positional=0, strand='.'),
      dict(num_positional=1, strand='.'),
      dict(num_positional=2, strand='.'),
  ])
  def test_filter_to_strand(self, num_positional: int, strand: str):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    if strand == '+':
      tdata2 = tdata.filter_to_positive_strand()
      name = 'first'
      other = 'foo'
    elif strand == '-':
      tdata2 = tdata.filter_to_negative_strand()
      name = 'first'
      other = 'foo'
    elif strand == '.':
      tdata2 = tdata.filter_to_unstranded()
      name = 'second'
      other = 'bar'
    else:
      raise ValueError(f'Invalid strand: {strand}')
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), [name])
    self.assertListEqual(list(tdata2.strands), [strand])
    self.assertEqual(tdata2.metadata['other'].iloc[0], other)
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_nonpositive_nonnegative_strand(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_to_nonpositive_strand()
    self.assertListEqual(list(tdata2.strands), ['-', '.'])
    tdata2 = tdata.filter_to_nonnegative_strand()
    self.assertListEqual(list(tdata2.strands), ['+', '.'])

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_filter_to_stranded(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.filter_to_stranded()
    self.assertEqual(tdata2.num_tracks, 2)
    self.assertListEqual(list(tdata2.names), ['first', 'first'])
    self.assertListEqual(list(tdata2.strands), ['+', '-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [2]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_select_tracks_by_index(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.select_tracks_by_index([1])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['first'])
    self.assertListEqual(list(tdata2.strands), ['-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_select_tracks_by_name(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.select_tracks_by_name(['first'])
    self.assertEqual(tdata2.num_tracks, 2)
    self.assertListEqual(list(tdata2.names), ['first', 'first'])
    self.assertListEqual(list(tdata2.strands), ['+', '-'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'foo')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [2]))
    tdata2 = tdata.select_tracks_by_name(['second'])
    self.assertEqual(tdata2.num_tracks, 1)
    self.assertListEqual(list(tdata2.names), ['second'])
    self.assertListEqual(list(tdata2.strands), ['.'])
    self.assertEqual(tdata2.metadata['other'].iloc[0], 'bar')
    self.assertEqual(tdata2.values.shape, tuple([2] * num_positional + [1]))

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_groupby(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2_dict = tdata.groupby('other')
    self.assertListEqual(list(tdata2_dict.keys()), ['foo', 'bar'])
    self.assertListEqual(list(tdata2_dict['foo'].names), ['first', 'first'])
    self.assertListEqual(list(tdata2_dict['bar'].names), ['second'])
    self.assertEqual(tdata2_dict['foo'].num_tracks, 2)
    self.assertEqual(tdata2_dict['bar'].num_tracks, 1)
    self.assertEqual(tdata2_dict['foo'].width, tdata.width)
    self.assertEqual(tdata2_dict['bar'].width, tdata.width)


class TrackDataReverseComplementTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_reverse_complement(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    tdata2 = tdata.reverse_complement()
    if num_positional == 0:
      self.assertTrue(np.all(tdata2.values[[1, 0, 2]] == tdata.values))
    elif num_positional == 1:
      self.assertTrue(np.all(tdata2.values[::-1, [1, 0, 2]] == tdata.values))
    elif num_positional == 2:
      self.assertTrue(
          np.all(tdata2.values[::-1, ::-1, [1, 0, 2]] == tdata.values)
      )
    self.assertListEqual(list(tdata2.names), list(tdata.names))
    self.assertListEqual(list(tdata2.strands), ['-', '+', '.'])

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
  ])
  def test_reverse_complement_raises(self, num_positional: int):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata = pd.DataFrame({
        'name': ['first', 'third', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata, resolution=2)
    with self.assertRaises(ValueError):
      # Not matching number of strands by name
      tdata.reverse_complement()


class TrackDataConcatTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(num_positional=0),
      dict(num_positional=1),
      dict(num_positional=2),
      dict(num_positional=0, new_metadata_values=['tdata1', 'tdata2']),
      dict(num_positional=0, new_metadata_values=['tdata1', None]),
  ])
  def test_concat(
      self, num_positional: int, new_metadata_values: list[str] | None = None
  ):
    values = (
        np.arange(2**num_positional * 3)
        .reshape([2] * num_positional + [3])
        .astype(np.int32)
    )
    metadata1 = pd.DataFrame({
        'name': ['first', 'first', 'second'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata = track_data.TrackData(values, metadata1, resolution=2, uns={'a': 1})
    metadata2 = pd.DataFrame({
        'name': ['third', 'third', 'fourth'],
        'strand': ['+', '-', '.'],
        'other': ['foo', 'foo', 'bar'],
    })
    tdata2 = track_data.TrackData(values, metadata2, resolution=2, uns={'a': 1})
    with self.assertRaises(ValueError):
      track_data.concat([tdata, tdata])
    tdata3 = track_data.concat(
        [tdata, tdata2],
        ('new_column', new_metadata_values) if new_metadata_values else None,
    )
    self.assertEqual(tdata3.num_tracks, 6)
    self.assertEqual(tdata3.width, tdata.width)
    self.assertIsNone(tdata3.uns)
    self.assertEqual(tdata3.values.shape, tuple([2] * num_positional + [6]))
    self.assertLen(tdata3.metadata, 6)
    if new_metadata_values:
      # Expect error if the column already exists.
      with self.assertRaises(ValueError):
        track_data.concat([tdata, tdata2], ('name', new_metadata_values))
      self.assertSequenceEqual(
          list(tdata3.metadata['new_column'].unique()), new_metadata_values
      )
    else:
      self.assertNotIn('new_column', tdata3.metadata.columns)


class TrackDataInterleaveTest(absltest.TestCase):

  def test_interleave(self):
    values_1 = np.array(
        [
            [0.0, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.3, 0.5, 0.6, 0.7],
            [0.2, 0.4, 0.7, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    metadata_1 = pd.DataFrame({
        'name': ['track_0', 'track_1', 'track_2', 'track_3', 'track_4'],
        'strand': '.',
        'gtex_tissue': ['BLADDER', 'LIVER', 'LIVER', 'STOMACH', 'STOMACH'],
        'padding': [False, False, False, False, True],
    })
    values_2 = -1 * values_1
    metadata_2 = metadata_1.copy()
    data_1 = track_data.TrackData(values=values_1, metadata=metadata_1)
    data_2 = track_data.TrackData(values=values_2, metadata=metadata_2)
    track_datas = [data_1, data_2]
    name_prefixes = ['REF_', 'ALT_']
    interleaved_track_data = track_data.interleave(track_datas, name_prefixes)
    expected_values = np.array(
        [
            [0.0, -0.0, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5],
            [0.1, -0.1, 0.3, -0.3, 0.5, -0.5, 0.6, -0.6, 0.7, -0.7],
            [0.2, -0.2, 0.4, -0.4, 0.7, -0.7, 0.8, -0.8, 0.9, -0.9],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        interleaved_track_data.values, expected_values
    )
    expected_metadata = pd.DataFrame({
        'name': [
            'REF_track_0',
            'ALT_track_0',
            'REF_track_1',
            'ALT_track_1',
            'REF_track_2',
            'ALT_track_2',
            'REF_track_3',
            'ALT_track_3',
            'REF_track_4',
            'ALT_track_4',
        ],
        'strand': ['.', '.', '.', '.', '.', '.', '.', '.', '.', '.'],
        'gtex_tissue': [
            'BLADDER',
            'BLADDER',
            'LIVER',
            'LIVER',
            'LIVER',
            'LIVER',
            'STOMACH',
            'STOMACH',
            'STOMACH',
            'STOMACH',
        ],
        'padding': [
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            True,
        ],
    })
    pd.testing.assert_frame_equal(
        interleaved_track_data.metadata, expected_metadata
    )


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for working with transcripts."""

import collections
import copy
import dataclasses
import functools
import sys
from typing import Any

from alphagenome.data import genome
import pandas as pd


MITOCHONDRIAL_CHROMS = ['M', 'chrM', 'MT']


@dataclasses.dataclass(frozen=True)
class Transcript:
  """Represents transcript object containing attributes from a GTF file.

  A transcript is a region of DNA that encodes a single RNA molecule. The
  Transcript dataclass contains attributes that describe the structure and
  content of a transcript, namely:

  Attributes:
    exons: A list of `genome.Interval`s representing exons within transcript.
      Each `Transcript` must contain exons.
    cds: An optional list of `genome.Interval`s representing coding sequences
      (CDS) within a transcript. CDS include start codon and exclude top codon.
    start_codon: An optional list of `genome.Interval`s representing a single
      start codon. Start codons can be split by introns, therefore might have
      more than one genomic interval. Some coding transcripts are missing start
      codons, e.g., ENST00000455638.6.
    stop_codon: An optional list of `genome.Interval`s representing a single
      stop codon. Stop codon can be split by introns, therefore might have more
      than one genomic interval. Some transcripts coding transcripts are missing
      stop codons, e.g., ENST00000574051.5.
    transcript_id: An optional string representing a transcript id.
    gene_id: An optional string representing a protein id.
    protein_id: An optional string representing a protein id which is encoded by
      the transcript.
    uniprot_id: An optional UniprotKB-AC id string.
    info: a dictionary of additional information on a transcript.
    chromosome: chromosome name on which the transcript is present. Must be the
      same for all genomic intervals within a transcript.
    is_mitochondrial: whether the transcript is on the mitochondria chromosome.
    strand_int: strand on which transcript is present as an int. -1 for negative
      strand +1 for positive strand
    strand: strand (positive or negative) on which transcript is present. Must
      be the same for all genomic intervals within a transcript.
    is_negative_strand: a boolean value indicating whether transcript is on
      negative strand.
    is_positive_strand: a boolean value indicating whether transcript is on
      positive strand.
    transcript_interval: a genomic interval of a transcript.
    selenocysteines: a list of intervals where selenocysteines are present
      within a transcript.
    selenocysteine_pos_in_protein: a list of 0-based positions of
      selenocysteines in protein encoded by the transcript.
    is_coding: a value indicating whether a `Transcript` contains coding
      sequences (CDS) or not.
    cds_including_stop_codon: a list of CDS and stop_codon intervals with
      overlapping intervals merged.
    utr5: A list of genomic intervals representing 5' untranslated region. 5'
      UTR doesn't include start codon. There may be no 5' UTR present in the
      transcript or UTRs can be split by introns.
    utr3: A list of genomic intervals representing 3' untranslated region. 3'
      UTR doesn't include stop codon. There may be no 3' UTR present in the
      transcript or UTRs can be split by introns.
    splice_regions: a list of splice regions within a transcript.
    splice_donor_sites: a list of splice donor sites. Commonly, the RNA sequence
      that is removed ends with AG at its 3′ end.
    splice_acceptor_sites: a list of splice acceptor sites. Commonly, the RNA
      sequence that is removed begins with the dinucleotide GU at its 5′ end.
    splice_donors: a list of splice donors. The first nucleotide of the intron
      (0-based).
    splice_acceptors: a list of splice acceptors. The last nucleotide of the
      intron (0-based).
  """

  exons: list[genome.Interval]
  cds: list[genome.Interval] | None = None
  start_codon: list[genome.Interval] | None = None
  stop_codon: list[genome.Interval] | None = None
  transcript_id: str | None = dataclasses.field(compare=False, default=None)
  gene_id: str | None = dataclasses.field(compare=False, default=None)
  protein_id: str | None = dataclasses.field(compare=False, default=None)
  uniprot_id: str | None = dataclasses.field(compare=False, default=None)
  info: dict[str, Any] = dataclasses.field(
      default_factory=dict, repr=False, compare=False, hash=False
  )

  def offset_in_cds(self, genome_position: int) -> int | None:
    """Return the offset within the set of CDS exons of `genome_position`.

    Args:
      genome_position: A coordinate presumed to be on the same chromosome as
        this transcript.

    Returns:
      The offset of `genome_position` from the start of the CDS, accounting for
      strand, or None, if `genome_position` does not overlap the CDS.
    """
    offset = 0
    for cds_exon in self.cds_including_stop_codon[:: self.strand_int]:
      if cds_exon.start <= genome_position < cds_exon.end:
        if self.is_positive_strand:
          return offset + genome_position - cds_exon.start
        else:
          return offset + cds_exon.end - genome_position - 1
      offset += cds_exon.width
    return None

  @property
  def chromosome(self) -> str:
    """Gets the chromosome name on which the transcript is present.

    Returns:
      The chromosome name.
    """
    return self.exons[0].chromosome

  @property
  def is_mitochondrial(self) -> bool:
    """Gets whether the transcript is on the mitochondria chromosome.

    Returns:
      True if the transcript is on the mitochondria chromosome, False otherwise.
    """
    return self.chromosome in MITOCHONDRIAL_CHROMS

  # TODO: b/376466056 - Unify strand representations.
  @property
  def strand_int(self) -> int:
    """Gets the strand as an integer.

    Returns:
      -1 for negative strand, +1 for positive strand, 0 for unknown.
    """
    return {genome.STRAND_NEGATIVE: -1, genome.STRAND_POSITIVE: +1}.get(
        self.strand, 0
    )

  @property
  def strand(self) -> str:
    """Gets the strand on which the transcript is present.

    Returns:
      The strand (positive or negative).
    """
    return self.exons[0].strand

  @property
  def is_positive_strand(self) -> bool:
    return self.strand == genome.STRAND_POSITIVE

  @property
  def is_negative_strand(self) -> bool:
    return self.strand == genome.STRAND_NEGATIVE

  @functools.cached_property
  def transcript_interval(self) -> genome.Interval:
    """Gets a genomic interval of a transcript.

    Returns:
      A genomic interval of a transcript where transcript start is equal to the
      first exon start and transcript end is equal to the last exon end.
    """
    return genome.Interval(
        self.chromosome,
        self.exons[0].start,
        self.exons[-1].end,
        strand=self.strand,
    )

  @functools.cached_property
  def selenocysteines(self) -> list[genome.Interval]:
    if 'selenocysteines' not in self.info:
      return []
    return self.info['selenocysteines']

  @functools.cached_property
  def selenocysteine_pos_in_protein(self) -> list[int]:
    # 0-based
    selenocystein_pos = []
    for selenocysteine in self.selenocysteines:
      if selenocysteine.info['cds_offset'] is None:
        raise ValueError(
            'Transcript cannot be translated due to '
            'bad input data of selenocysteines.'
        )
      selenocystein_pos.append(selenocysteine.info['cds_offset'] // 3)
    return selenocystein_pos

  @functools.cached_property
  def introns(self) -> list[genome.Junction]:
    """Get a list of intron intervals.

    Returns:
      A list of genomic intervals representing introns, where a single intron
      junction is an interval spanning between two adjacent exons.
    """
    intron_intervals = []
    for i in range(1, len(self.exons)):
      intron_intervals.append(
          genome.Junction(
              self.chromosome,
              self.exons[i - 1].end,
              self.exons[i].start,
              strand=self.strand,
          )
      )
    return intron_intervals

  @functools.cached_property
  def is_coding(self) -> bool:
    return bool(self.cds)

  @functools.cached_property
  def cds_including_stop_codon(self) -> list[genome.Interval]:
    """Obtains coding sequences including stop codon.

    By default gtf files exclude stop codons from CDS while gff include stop
    codons within coding sequences.
    """
    if not self.is_coding:
      return []
    return genome.merge_overlapping_intervals(
        self.cds + (self.stop_codon or [])
    )

  @functools.cached_property
  def utr5(self) -> list[genome.Interval]:
    return self._get_utr(self.strand != genome.STRAND_NEGATIVE)

  @functools.cached_property
  def utr3(self) -> list[genome.Interval]:
    return self._get_utr(self.strand == genome.STRAND_NEGATIVE)

  def _get_utr(self, before: bool) -> list[genome.Interval]:
    """Gets the UTRs located before/after first/last coding sequence."""
    utrs = []
    if not self.cds:
      return utrs

    merged_cds_stop = genome.merge_overlapping_intervals(
        self.cds + (self.stop_codon or [])
    )

    if before:
      start, end = 0, merged_cds_stop[0].start
    else:
      start, end = merged_cds_stop[-1].end, sys.maxsize

    valid_interval = genome.Interval(
        self.chromosome, start, end, strand=self.strand
    )

    for exon in filter(lambda x: x.overlaps(valid_interval), self.exons):
      intersect = valid_interval.intersect(exon)
      if intersect:
        utrs.append(intersect)
    return utrs

  # TODO: b/376465275 - deal with cases where exon shorter than 3 bp length
  # TODO: b/376465275 - deal with cases where intron is shorther than 4 bp
  @functools.cached_property
  def splice_regions(self) -> list[genome.Interval]:
    """Obtains and returns splice regions of a transcript.

    splice region (SO:0001630) is "within 1-3 bases of the exon or 3-8 bases of
    the intron.
    """
    if not self.introns:
      return []
    splice_regions = []

    for intron, prev_exon, next_exon in zip(
        self.introns, self.exons[:-1], self.exons[1:]
    ):
      if prev_exon.width > 2:
        splice_regions.append(
            genome.Interval(
                self.chromosome,
                intron.start - 3,
                intron.start,
                strand=self.strand,
            )
        )

      if next_exon.width > 2:
        splice_regions.append(
            genome.Interval(
                self.chromosome, intron.end, intron.end + 3, strand=self.strand
            )
        )

      if intron.width > 4:
        splice_regions.append(
            genome.Interval(
                self.chromosome,
                intron.start + 2,
                min(intron.start + 8, intron.end - 2),
                strand=self.strand,
            )
        )
        splice_regions.append(
            genome.Interval(
                self.chromosome,
                max(intron.end - 8, intron.start + 2),
                intron.end - 2,
                strand=self.strand,
            )
        )
    return genome.merge_overlapping_intervals(splice_regions)

  @functools.cached_property
  def splice_donor_sites(self) -> list[genome.Interval]:
    return self._get_splice_sites(False, intron_overhang=2, exon_overhang=0)

  @functools.cached_property
  def splice_acceptor_sites(self) -> list[genome.Interval]:
    return self._get_splice_sites(True, intron_overhang=2, exon_overhang=0)

  @functools.cached_property
  def splice_donors(self) -> list[genome.Interval]:
    # To be consistent with the splice sites defined by intron start and end,
    # the overhang for donor and acceptor are different.
    return self._get_splice_sites(  # pytype: disable=bad-return-type  # enable-cached-property
        False, intron_overhang=1, exon_overhang=0
    )

  @functools.cached_property
  def splice_acceptors(self) -> list[genome.Interval]:
    return self._get_splice_sites(  # pytype: disable=bad-return-type  # enable-cached-property
        True, intron_overhang=0, exon_overhang=1
    )

  # TODO: b/376465275 - deal with cases where intron shorter than 4 bp length.
  def _get_splice_sites(
      self, acceptor: bool, intron_overhang: int, exon_overhang: int
  ) -> list[genome.Interval]:
    """Obtains splice acceptor/donor intervals.

    https://www.nature.com/scitable/topicpage/rna-splicing-introns-exons-and-spliceosome-12375/#:~:text=Introns%20are%20removed%20from%20primary,AG%20at%20its%203%E2%80%B2%20end
    Introns are removed from primary transcripts by cleavage at conserved
    sequences called splice sites. These sites are found at the 5′ and 3′
    ends of introns. Most commonly, the RNA sequence that is removed begins with
    the dinucleotide GU at its 5′ end, and ends with AG at its 3′ end.

    if - strand, the end two bases of intron are splice donor bases,
    if +, then the start two bases.

    Args:
      acceptor: value indicating whether splice acceptor or donor should be
        obtained.
      intron_overhang: bases into the intron.
      exon_overhang: bases into the exon.

    Returns:
      List of intervals of splice acceptor/donor sites.
    """
    if not self.introns:
      return []
    splice_sites = []
    for intron in self.introns:  # pylint:disable=not-an-iterable
      if intron.width < 4:
        continue
      if self.is_negative_strand != acceptor:
        splice = genome.Interval(
            self.chromosome,
            intron.end - intron_overhang,
            intron.end + exon_overhang,
            strand=self.strand,
        )
      else:
        splice = genome.Interval(
            self.chromosome,
            intron.start - exon_overhang,
            intron.start + intron_overhang,
            strand=self.strand,
        )
      splice_sites.append(splice)
    return splice_sites

  def __post_init__(self):
    if not self.exons:
      raise ValueError('Transcript must contain at least one exon.')

    for exon in self.exons:
      if exon.strand != self.strand or exon.chromosome != self.chromosome:
        raise ValueError(
            'Transcript intervals are inconsistent. All intervals of a '
            'transcript should have same strand and chromosome.'
        )

    if self.cds:
      # first exons can be part of UTR. Searching for the first coding exon.
      index = 0
      for exon in self.exons:
        # if overlaps, will check whether exon contains it in the latter loop.
        if exon.overlaps(self.cds[0]):
          break
        index += 1
      if index == len(self.exons) or len(self.cds) + index > len(self.exons):
        raise ValueError(
            'The number of coding exons must be the same as CDS '
            'and CDS cannot be outside of the exon intervals.'
        )

      # checks each subsequent exon is coding
      for seq, exon in zip(self.cds, self.exons[index : index + len(self.cds)]):
        if not exon.contains(seq):
          raise ValueError(
              'The number of coding exons must be the same as CDS '
              'and CDS cannot be outside of the exon intervals.'
          )
        if seq.strand != self.strand:
          raise ValueError(
              'Transcript intervals are inconsistent. All intervals of a '
              'transcript should have same strand and chromosome.'
          )

    for sc in self.selenocysteines:  # pylint:disable=not-an-iterable
      sc_pos = sc.end - 1 if sc.negative_strand else sc.start
      sc.info['cds_offset'] = self.offset_in_cds(sc_pos)

  def __len__(self):
    return self.transcript_interval.width

  @classmethod
  def from_gtf_df(
      cls,
      transcript_df: pd.DataFrame,
      ignore_info: bool = True,
      fix_truncation: bool = False,
  ) -> 'Transcript':
    """Initialises Trancript object from a given transcript dataframe.

    Args:
      transcript_df: Dataframe representing a transcript. The dataframe must
        contain a single transcript.
      ignore_info: If True, other columns in transcript_df won't be added to the
        info field, except transcript_type and selenocysteines.
      fix_truncation: Whether or not apply truncation fixation to CDS.

    Returns:
      Initialised Transcript object.
    Raises:
      ValueError: if the dataframe provided is invalid (no or more than one
      transcript, transcript has inconsistent strand or chromosome,
      transcript doesn't contain exons, CDS are not within exons, etc.)
    """
    if transcript_df.empty:
      raise ValueError('transcript_df is empty')
    if 'Feature' not in transcript_df:
      raise ValueError('transcript_df must contain Feature column.')

    if (
        'transcript_id' in transcript_df
        and len(transcript_df.transcript_id.unique()) > 1
    ):
      raise ValueError('transcript_df should only contain a single transcript.')

    # Convert rows to genome.Interval list.
    transcript_df = transcript_df.sort_values(by='Start')
    intervals_per_feature = collections.defaultdict(list)
    exon_row = None
    for _, row in transcript_df.iterrows():
      interval = genome.Interval.from_pyranges_dict(
          row, ignore_info=True
      )  # pytype: disable=wrong-arg-types  # pandas-drop-duplicates-overloads
      if row.Feature in ['CDS', 'stop_codon']:
        interval.info['frame'] = int(row.Frame)
      if exon_row is None and row.Feature == 'exon':
        exon_row = row
      intervals_per_feature[row.Feature].append(interval)

    if exon_row is None:
      raise ValueError('transcript_df must contain at least one exon')

    # Seed info.
    if ignore_info:
      info = {}
    else:
      skip = list(genome.PYRANGES_INTERVAL_COLUMNS) + [
          'Feature',
          'transcript_type',
          'Selenocysteines',
          'gene_type',
      ]
      info = {k: v for k, v in exon_row.items() if k not in skip}

    if 'transcript_type' in exon_row:
      info['transcript_type'] = exon_row['transcript_type']

    if 'Selenocysteine' in intervals_per_feature:
      info['selenocysteines'] = intervals_per_feature['Selenocysteine']

    if 'gene_type' in exon_row:
      info['gene_type'] = exon_row['gene_type']

    transcript_obj = cls(
        exons=intervals_per_feature['exon'],
        cds=intervals_per_feature.get('CDS', None),
        start_codon=intervals_per_feature.get('start_codon', None),
        stop_codon=intervals_per_feature.get('stop_codon', None),
        transcript_id=exon_row.get('transcript_id', None),
        gene_id=exon_row.get('gene_id', None),
        protein_id=exon_row.get('protein_id', None),
        uniprot_id=exon_row.get('uniprot_id', None),
        info=info,
    )
    if fix_truncation:
      return Transcript.fix_truncation(transcript_obj)
    return transcript_obj

  @classmethod
  def fix_truncation(cls, transcript: 'Transcript') -> 'Transcript':
    """Fixes CDS start and stop positions to be within coding frame.

    Args:
      transcript: a transcript to fix.

    Returns:
      New transcript with set start/stop codons and fixed CDS if the total
      length of CDS is > 6. Returns a copy of original transcript otherwise.
    """
    cds = sorted(
        (transcript.cds or []) + (transcript.stop_codon or []),
        key=lambda x: x.start,
    )
    cdna_len = sum(seq.width for seq in cds)
    if cdna_len < 7:
      return copy.deepcopy(transcript)

    positive_strand = transcript.is_positive_strand
    try:
      frame = cds[0 if positive_strand else -1].info['frame']
    except KeyError as key_error:
      raise KeyError(
          'CDS intervals are missing frame information,'
          ' truncations cannot be deduced.'
      ) from key_error
    frame_last = (cdna_len - frame) % 3

    cds, start_codon = cls._fix_coding_frame(
        five_prime=True,
        beginning=positive_strand,
        frame=frame,
        cds_transcript=cds,
    )

    cds, stop_codon = cls._fix_coding_frame(
        five_prime=False,
        beginning=not positive_strand,
        frame=frame_last,
        cds_transcript=cds,
    )

    return cls(
        exons=[exon.copy() for exon in transcript.exons],
        cds=cds,
        start_codon=start_codon,
        stop_codon=stop_codon,
        transcript_id=transcript.transcript_id,
        gene_id=transcript.gene_id,
        protein_id=transcript.protein_id,
        uniprot_id=transcript.uniprot_id,
        info={**transcript.info, 'truncation_fixed': True},
    )

  @classmethod
  def _fix_coding_frame(
      cls,
      five_prime: bool,
      beginning: bool,
      frame: int,
      cds_transcript: list[genome.Interval],
  ) -> tuple[list[genome.Interval], list[genome.Interval]]:
    """Fixes coding frame for a transcript and returns a new start/stop codon.

    Args:
      five_prime: a value indicating whether a 5' end to be fixed.
      beginning: indicates whether the beginning or the end of the transript to
        be fixed.
      frame: a current coding frame (0, 1, 2). For fixing 5' end, it is a
        position at which the first full codon starts within a cds. For fixing
        3' end, this indicates where the last full codon ends within a cds.
      cds_transcript: a list of coding sequence intervals.

    Returns:
      A pair of lists where the first item is a list of CDS with fixed coding
      frame and the second item is a start/stop codon.
    """

    def shorten_intervals(
        cds_transcript: list[genome.Interval],
        beginning: bool,
        frame: int,
    ) -> list[genome.Interval]:
      cds = [interval.copy() for interval in cds_transcript]
      index = 0 if beginning else -1
      while frame > 0:
        if cds[index].width > frame:
          if beginning:
            cds[index].start += frame
          else:
            cds[index].end -= frame
          frame = 0
        else:
          frame -= cds[index].width
          del cds[index]
      return cds

    # Fix CDS coding frame.
    fixed_cds = shorten_intervals(cds_transcript, beginning, frame)

    # Set codon.
    codon_bases = 3
    fixed_codon = []
    for seq in fixed_cds if beginning else fixed_cds[::-1]:
      if codon_bases == 0:
        break
      start, end = seq.start, seq.end
      if seq.width > codon_bases and beginning:
        end = seq.start + codon_bases
      elif seq.width > codon_bases:
        start = seq.end - codon_bases
      interval = genome.Interval(seq.chromosome, start, end, strand=seq.strand)
      fixed_codon.append(interval)
      codon_bases -= interval.width

    if five_prime:
      fixed_cds[0 if beginning else -1].info['frame'] = 0
    else:
      # Remove newly set stop interval from cds.
      fixed_cds = shorten_intervals(fixed_cds, beginning, 3)
    return fixed_cds, fixed_codon


class _RangeExtractor:
  """Range extractor from gtf df."""

  def __init__(self, df: pd.DataFrame):
    self._df_start_end = {
        chromosome: (dfc, dfc['Start'].values, dfc['End'].values)
        for chromosome, dfc in df.groupby('Chromosome')
    }
    self._df_empty = df.iloc[:0]

  def extract(self, interval: genome.Interval) -> pd.DataFrame:
    """Finds all rows that contain the input Interval.

    Args:
      interval: query Interval

    Returns:
    a dataframe containing genome intervals that contain the query Interval
    """
    if interval.chromosome not in self._df_start_end:
      return self._df_empty
    else:
      dfc, start, end = self._df_start_end[interval.chromosome]
      start_contained = (interval.start <= start) & (start <= interval.end)
      end_contained = (interval.start <= end) & (end <= interval.end)
      interval_contained = (interval.start >= start) & (end >= interval.end)
      return dfc[start_contained | end_contained | interval_contained]


class TranscriptExtractor:
  """Transcript extractor from gtf."""

  def __init__(self, gtf_df: pd.DataFrame) -> None:
    """Init.

    Args:
      gtf_df: pd.DataFrame of GENCODE GTF entries containing transcript
        annotation. Must contain columns 'Chromosome', 'Start', 'End', 'Strand',
        'Feature', and 'transcript_id'.
    """
    self._transcript_extractor = _RangeExtractor(
        gtf_df[gtf_df.Feature == 'transcript'][
            ['Chromosome', 'Start', 'End', 'Strand', 'transcript_id']
        ]
    )
    self._transcript_indexed_gtf = gtf_df.set_index('transcript_id')
    self._transcript_from_id_cache = None

  def cache_transcripts(self) -> None:
    """Speed up extract() by converting GTF to dictionary of Transcripts.

    This may take ca 11 minutes on the full human genome GTF of 84k protein
    coding transcripts and 15 s on chr22 (1.5k transcripts).

    Running cache_transcripts() will speed up .extract() by ca 5-10x:
    (11 ms vs 65 ms tested on chr22, or 15 ms vs 160 ms on whole genome).
    """
    self._transcript_from_id_cache = self._transcripts_from_gtf(
        self._transcript_indexed_gtf.reset_index()
    )

  def _transcripts_from_gtf(
      self,
      gtf_df: pd.DataFrame,
  ) -> dict[str, Transcript]:
    return (
        {  # pytype: disable=bad-return-type  # pandas-drop-duplicates-overloads
            transcript_id: (
                Transcript.fix_truncation(
                    Transcript.from_gtf_df(gtf_subset, ignore_info=False)
                )
            )
            for transcript_id, gtf_subset in gtf_df.groupby('transcript_id')
        }
    )

  def extract(self, interval: genome.Interval) -> list[Transcript]:
    """Extract transcripts overlapping an interval.

    Args:
      interval: Interval used to overlap with transcripts.

    Returns:
      List of transcript overlapping `interval`.
    """
    gtf_df_within_interval = self._transcript_extractor.extract(interval)
    if gtf_df_within_interval.empty:
      return []

    transcript_ids = gtf_df_within_interval.transcript_id.dropna().unique()
    if self._transcript_from_id_cache is not None:
      return [
          self._transcript_from_id_cache[transcript_id]
          for transcript_id in transcript_ids
      ]
    else:
      transcript_gtfs = self._transcript_indexed_gtf.loc[
          transcript_ids
      ].reset_index()
      return list(self._transcripts_from_gtf(transcript_gtfs).values())
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library of tools for interpreting sequences and model predictions."""
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""In-silico mutagenesis (ISM) functions for sequence interpretation."""

from collections.abc import Sequence

from alphagenome.data import genome
import numpy as np


def ism_variants(
    interval: genome.Interval,
    sequence: str,
    vocabulary: str = 'ACGT',
    skip_n: bool = False,
) -> list[genome.Variant]:
  """Create a list of all possible single nucleotide variants for an interval.

  Args:
    interval: Interval for which to generate the variants.
    sequence: Sequence extracted from the reference genome at the `interval`.
      Needs to have the same length as `interval.width`.
    vocabulary: Vocabulary of possible alternative bases contained in
      `sequence`.
    skip_n: If True, skip the N bases.

  Returns:
    List of all possible single nucleotide variants for a genomic interval.
  """
  if len(sequence) != interval.width:
    raise ValueError('Sequence must have the same length as interval.')
  variants = []
  for position in range(interval.width):
    reference_base = sequence[position]
    if skip_n and reference_base == 'N':
      continue
    for alternative_base in vocabulary:
      if reference_base == alternative_base:
        continue
      variants.append(
          genome.Variant(
              chromosome=interval.chromosome,
              reference_bases=reference_base,
              alternate_bases=alternative_base,
              position=interval.start + position + 1,
          )
      )
  return variants


def ism_matrix(
    variant_scores: Sequence[float],
    variants: Sequence[genome.Variant],
    interval: genome.Interval | None = None,
    multiply_by_sequence: bool = True,
    vocabulary: str = 'ACGT',
) -> np.ndarray:
  """Construct the ISM (position, base) matrix from individual ISM scores.

  This function returns the relative effect of the variants compared to the
  per-position average: score[position, base] - mean(score[position, :]]).

  Args:
    variant_scores: Variant effect scores corresponding to the variants. These
      could be obtained from the score_variants() output summarised to a single
      scalar. Summarisation could be for example be obtained by selecting a
      specific variant scorer output and extract a specific value from the
      (variant, track) matrix.
    variants: Sequence of variants used to transform into the ISM matrix.
    interval: Interval for which to get the contribution scores. All variants
      need to be contained within that interval. If None, it will be
      automatically inferred from variants.
    multiply_by_sequence: If True, only return non-zero values at
      one-hot-encoded reference genome sequence bases.
    vocabulary: Vocabulary of possible alternative bases contained in
      `sequence`. The order determines the column order of the returned matrix.

  Returns:
    Matrix of shape (interval.width, 4) containing variant scores.
  """
  if len(variants) != len(variant_scores):
    raise ValueError(
        'Variants and variant_scores need to have the same length.'
    )
  if interval is None:
    interval = genome.Interval(
        chromosome=variants[0].chromosome,
        start=min(variant.start for variant in variants),
        end=max(variant.end for variant in variants),
    )
  scores = np.zeros((interval.width, 4), dtype=np.float32)
  filled = np.zeros((interval.width, 4), dtype=bool)
  base_index = {base: i for i, base in enumerate(vocabulary)}

  for variant, score in zip(variants, variant_scores, strict=True):
    if len(variant.alternate_bases) != 1 or len(variant.reference_bases) != 1:
      # Only looking for single nucleotide variants.
      continue
    if not interval.contains(variant.reference_interval):
      continue
    position = variant.start - interval.start
    scores[position, base_index[variant.alternate_bases]] = score
    filled[position, base_index[variant.alternate_bases]] = True

  # Check that all positions were covered by variants.
  if (filled.sum(axis=-1) == 0).any():
    missing_positions = list(
        np.where(filled.sum(axis=-1) == 0)[0] + interval.start + 1
    )
    raise ValueError(
        'No variants were found for the (1-based) positions on chromosome '
        f'{interval.chromosome}: {missing_positions}'
    )
  elif (filled.sum(axis=-1) == 4).any():
    full_positions = list(
        np.where(filled.sum(axis=-1) == 4)[0] + interval.start + 1
    )
    raise ValueError(
        'Some variants were found with 4 different alternative bases for the'
        ' position instead of 3. List of positions on chromosome '
        f'{interval.chromosome}: {full_positions}'
    )
  elif (filled.sum(axis=-1) != 3).any():
    missing_positions = list(
        np.where(filled.sum(axis=-1) != 3)[0] + interval.start + 1
    )
    raise ValueError(
        'Some variants were found with only 1 or 2 alternative bases for the'
        ' position instead of 3. List of positions on chromosome '
        f'{interval.chromosome}: {missing_positions}'
    )

  scores -= np.mean(scores, axis=-1, where=filled, keepdims=True)
  if multiply_by_sequence:
    scores = scores * (~filled)
  return scores
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import genome
from alphagenome.interpretation import ism
import numpy as np


class IsmTest(parameterized.TestCase):

  def test_ism_variants(self):
    sequence = 'ACG'
    interval = genome.Interval('chr1', 0, len(sequence))
    variants = ism.ism_variants(interval, sequence=sequence)
    expected = [
        genome.Variant('chr1', 1, 'A', 'C'),
        genome.Variant('chr1', 1, 'A', 'G'),
        genome.Variant('chr1', 1, 'A', 'T'),
        genome.Variant('chr1', 2, 'C', 'A'),
        genome.Variant('chr1', 2, 'C', 'G'),
        genome.Variant('chr1', 2, 'C', 'T'),
        genome.Variant('chr1', 3, 'G', 'A'),
        genome.Variant('chr1', 3, 'G', 'C'),
        genome.Variant('chr1', 3, 'G', 'T'),
    ]
    self.assertEqual(variants, expected)

  def test_ism_variants_length_mismatch(self):
    sequence = 'ACG'
    interval = genome.Interval('chr1', 0, 2)
    with self.assertRaises(ValueError):
      ism.ism_variants(interval, sequence=sequence)

  @parameterized.parameters([True, False])
  def test_ism_variants_with_interval_with_n(self, skip_n):
    sequence = 'NCG'
    interval = genome.Interval('chr1', 0, len(sequence))
    variants = ism.ism_variants(interval, sequence=sequence, skip_n=skip_n)
    expected_n = [
        genome.Variant('chr1', 1, 'N', 'A'),
        genome.Variant('chr1', 1, 'N', 'C'),
        genome.Variant('chr1', 1, 'N', 'G'),
        genome.Variant('chr1', 1, 'N', 'T'),
    ]
    expected = [
        genome.Variant('chr1', 2, 'C', 'A'),
        genome.Variant('chr1', 2, 'C', 'G'),
        genome.Variant('chr1', 2, 'C', 'T'),
        genome.Variant('chr1', 3, 'G', 'A'),
        genome.Variant('chr1', 3, 'G', 'C'),
        genome.Variant('chr1', 3, 'G', 'T'),
    ]
    self.assertEqual(variants, expected if skip_n else expected_n + expected)

  @parameterized.parameters(dict(multiply_by_sequence=[True, False]))
  def test_ism_scores(self, multiply_by_sequence):
    # 'ACG'
    variants = [
        genome.Variant('chr1', 1, 'A', 'C'),
        genome.Variant('chr1', 1, 'A', 'G'),
        genome.Variant('chr1', 1, 'A', 'T'),
        genome.Variant('chr1', 2, 'C', 'A'),
        genome.Variant('chr1', 2, 'C', 'G'),
        genome.Variant('chr1', 2, 'C', 'T'),
        genome.Variant('chr1', 3, 'G', 'A'),
        genome.Variant('chr1', 3, 'G', 'C'),
        genome.Variant('chr1', 3, 'G', 'T'),
    ]
    ism_matrix = ism.ism_matrix(
        variant_scores=[1] * len(variants),
        variants=variants,
        multiply_by_sequence=multiply_by_sequence,
    )
    if multiply_by_sequence:
      expect = np.array(
          [
              [-1, 0, 0, 0],
              [0, -1, 0, 0],
              [0, 0, -1, 0],
          ],
          dtype=np.float32,
      )
      np.testing.assert_array_equal(ism_matrix, expect)
    else:
      expect = (
          np.array(
              [
                  [0, 1, 1, 1],
                  [1, 0, 1, 1],
                  [1, 1, 0, 1],
              ],
              dtype=np.float32,
          )
          - 1
      )
      np.testing.assert_array_equal(ism_matrix, expect)

  def test_ism_scores_subset(self):
    variants = [
        genome.Variant('chr1', 1, 'A', 'C'),
        genome.Variant('chr1', 1, 'A', 'G'),
        genome.Variant('chr1', 1, 'A', 'T'),
        genome.Variant('chr1', 2, 'C', 'A'),
        genome.Variant('chr1', 2, 'C', 'G'),
        genome.Variant('chr1', 2, 'C', 'T'),
        genome.Variant('chr1', 3, 'G', 'A'),
        genome.Variant('chr1', 3, 'G', 'C'),
        genome.Variant('chr1', 3, 'G', 'T'),
    ]
    ism_matrix = ism.ism_matrix(
        variant_scores=[1] * len(variants),
        variants=variants,
        interval=genome.Interval('chr1', 1, 3),
        multiply_by_sequence=False,
    )

    expect = (
        np.array(
            [
                [1, 0, 1, 1],
                [1, 1, 0, 1],
            ],
            dtype=np.float32,
        )
        - 1
    )
    np.testing.assert_array_equal(ism_matrix, expect)

  def test_ism_scores_missing_variants(self):
    variants = [
        genome.Variant('chr1', 1, 'A', 'C'),
        genome.Variant('chr1', 1, 'A', 'G'),
        genome.Variant('chr1', 1, 'A', 'T'),
        genome.Variant('chr1', 2, 'C', 'A'),
        genome.Variant('chr1', 2, 'C', 'G'),
        genome.Variant('chr1', 2, 'C', 'T'),
        genome.Variant('chr1', 3, 'G', 'A'),
        genome.Variant('chr1', 3, 'G', 'C'),
        genome.Variant('chr1', 3, 'G', 'T'),
    ]
    with self.assertRaises(ValueError):
      # Out of bounds.
      ism.ism_matrix(
          variant_scores=[1] * len(variants),
          variants=variants,
          interval=genome.Interval('chr1', 1, 4),
          multiply_by_sequence=False,
      )


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Models library for interacting with AlphaGenome models."""
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Client implementation for interacting with a DNA model server."""

from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
import concurrent.futures
import enum
import functools
import random
import time
from typing import TypeVar

from alphagenome import tensor_utils
from alphagenome.data import genome
from alphagenome.data import junction_data
from alphagenome.data import ontology
from alphagenome.data import track_data
from alphagenome.models import dna_output
from alphagenome.models import interval_scorers as interval_scorers_lib
from alphagenome.models import variant_scorers as variant_scorers_lib
from alphagenome.protos import dna_model_pb2
from alphagenome.protos import dna_model_service_pb2
from alphagenome.protos import dna_model_service_pb2_grpc
from alphagenome.protos import tensor_pb2
import anndata
import grpc
import numpy as np
import pandas as pd
import tqdm.auto


# Supported DNA sequence lengths.
SEQUENCE_LENGTH_2KB = 2**11  # 2_048
SEQUENCE_LENGTH_16KB = 2**14  # 16_384
SEQUENCE_LENGTH_100KB = 2**17  # 131_072
SEQUENCE_LENGTH_500KB = 2**19  # 524_288
SEQUENCE_LENGTH_1MB = 2**20  # 1_048_576

SUPPORTED_SEQUENCE_LENGTHS = {
    'SEQUENCE_LENGTH_2KB': SEQUENCE_LENGTH_2KB,
    'SEQUENCE_LENGTH_16KB': SEQUENCE_LENGTH_16KB,
    'SEQUENCE_LENGTH_100KB': SEQUENCE_LENGTH_100KB,
    'SEQUENCE_LENGTH_500KB': SEQUENCE_LENGTH_500KB,
    'SEQUENCE_LENGTH_1MB': SEQUENCE_LENGTH_1MB,
}

# Maximum width of an in silico mutagenesis (ISM) interval request.
# This controls the behavior of `score_ism_variants` in the client.
# When a user inputs an ISM interval that is wider than this value,
# the client will automatically split the interval into chunks of this width.
MAX_ISM_INTERVAL_WIDTH = 10

# Maximum number of variant scorers per request.
MAX_VARIANT_SCORERS_PER_REQUEST = 20

# Default maximum number of workers to use for parallel requests.
_DEFAULT_MAX_WORKERS = 5

_VALID_SEQUENCE_CHARACTERS = frozenset('ACGTN')

RetryableFunction = TypeVar('RetryableFunction')


def retry_rpc(
    function: RetryableFunction,
    *,
    max_attempts: int = 5,
    initial_backoff: float = 1.25,
    backoff_multiplier: float = 1.5,
    retry_status_codes: Container[grpc.StatusCode] = frozenset(
        [grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.StatusCode.UNAVAILABLE]
    ),
    jitter: float = 0.2,
) -> RetryableFunction:
  """Decorator that retries when an RPC fails.

  gRPC currently doesn't support retries for streaming RPCs. This decorator is
  an implementation of the retry logic from https://grpc.io/docs/guides/retry.

  Arguments:
    function: Callable to retry.
    max_attempts: Maximum number of attempts to make.
    initial_backoff: Initial backoff time in seconds.
    backoff_multiplier: Backoff multiplier to apply on each retry.
    retry_status_codes: Set of status codes to retry on.
    jitter: Jitter to apply to the backoff time. For example, a jitter of 0.2
      and an initial backoff of 1.5 will result in a backoff time between 1.2
      and 1.8 seconds.

  Returns:
    A decorator that retries the function on retryable RPC errors.
  """
  if backoff_multiplier < 1.0:
    raise ValueError('Backoff multiplier must be >= 1.0.')

  @functools.wraps(function)
  def wrapper(*args, **kwargs):
    attempt = 0
    current_backoff = initial_backoff + (
        random.uniform(-jitter, jitter) * initial_backoff
    )
    while True:
      try:
        attempt += 1
        return function(*args, **kwargs)
      except grpc.RpcError as e:
        error_code = e.code()  # pytype: disable=attribute-error
        if error_code not in retry_status_codes or attempt >= max_attempts:
          raise e
        time.sleep(current_backoff)
        current_backoff *= backoff_multiplier

  return wrapper


@enum.unique
class ModelVersion(enum.Enum):
  """Enumeration of all available model versions.

  A fold is a part of the genome that is held out from training, and is used for
  model validation.

  Folds are numbered from 0 to 3, and represent disjoint subsets of the genome.

  A model version that is designated FOLD_#, where # is an integer from 0 to 3,
  indicates that the model was trained with that particular fold held out.

  The ALL_FOLDS version refers to the distilled model that was trained on
  an ensemble of teacher models trained on all folds.
  """

  ALL_FOLDS = enum.auto()  # Default model version if None explicitly set.
  FOLD_0 = enum.auto()
  FOLD_1 = enum.auto()
  FOLD_2 = enum.auto()
  FOLD_3 = enum.auto()


Output = dna_output.Output
OutputMetadata = dna_output.OutputMetadata
OutputType = dna_output.OutputType
VariantOutput = dna_output.VariantOutput


class Organism(enum.Enum):
  """Enumeration of all the available organisms."""

  HOMO_SAPIENS = dna_model_pb2.ORGANISM_HOMO_SAPIENS
  MUS_MUSCULUS = dna_model_pb2.ORGANISM_MUS_MUSCULUS

  def to_proto(self) -> dna_model_pb2.Organism:
    return self.value


PredictResponse = TypeVar(
    'PredictResponse',
    dna_model_service_pb2.PredictSequenceResponse,
    dna_model_service_pb2.PredictIntervalResponse,
)


def _read_tensor_chunks(
    responses: Iterator[
        PredictResponse
        | dna_model_service_pb2.PredictVariantResponse
        | dna_model_service_pb2.ScoreVariantResponse
        | dna_model_service_pb2.ScoreIntervalResponse
    ],
    chunk_count: int,
) -> Iterable[tensor_pb2.TensorChunk]:
  """Helper to read a sequence of tensor chunks from a response iterator."""
  for _ in range(chunk_count):
    try:
      response = next(responses)
    except StopIteration as e:
      raise ValueError('Expected tensor_chunk, got end of stream') from e
    if response.WhichOneof('payload') != 'tensor_chunk':
      raise ValueError(
          f'Expected tensor_chunk, got "{response.WhichOneof("payload")}"'
          ' payload'
      )
    yield response.tensor_chunk


def _make_output_data(
    output: dna_model_pb2.Output,
    responses: Iterator[
        PredictResponse | dna_model_service_pb2.PredictVariantResponse
    ],
    interval: genome.Interval | None = None,
) -> track_data.TrackData | np.ndarray | junction_data.JunctionData:
  """Helper to create an output data object from an output proto."""
  match output.WhichOneof('payload'):
    case 'track_data':
      return track_data.from_protos(
          output.track_data,
          _read_tensor_chunks(responses, output.track_data.values.chunk_count),
          interval=interval,
      )
    case 'data':
      chunks = _read_tensor_chunks(responses, output.data.chunk_count)
      values = tensor_utils.unpack_proto(output.data, chunks)
      return tensor_utils.upcast_floating(values)
    case 'junction_data':
      return junction_data.from_protos(
          output.junction_data,
          _read_tensor_chunks(
              responses, output.junction_data.values.chunk_count
          ),
          interval=interval,
      )
    case _:
      raise ValueError(
          f'Unsupported output type: {output.WhichOneof("payload")}'
      )


def construct_output_metadata(
    responses: Iterator[dna_model_service_pb2.MetadataResponse],
) -> OutputMetadata:
  """Constructs an OutputMetadata from a stream of responses."""
  metadata = {}
  for response in responses:
    for metadata_proto in response.output_metadata:
      match metadata_proto.WhichOneof('payload'):
        case 'tracks':
          metadata[metadata_proto.output_type] = track_data.metadata_from_proto(
              metadata_proto.tracks
          )
        case 'junctions':
          metadata[metadata_proto.output_type] = (
              junction_data.metadata_from_proto(metadata_proto.junctions)
          )
        case _:
          raise ValueError(
              'Unsupported metadata type:'
              f' {metadata_proto.WhichOneof("payload")}'
          )

  return OutputMetadata(
      atac=metadata.get(dna_model_pb2.OUTPUT_TYPE_ATAC),
      cage=metadata.get(dna_model_pb2.OUTPUT_TYPE_CAGE),
      dnase=metadata.get(dna_model_pb2.OUTPUT_TYPE_DNASE),
      rna_seq=metadata.get(dna_model_pb2.OUTPUT_TYPE_RNA_SEQ),
      chip_histone=metadata.get(dna_model_pb2.OUTPUT_TYPE_CHIP_HISTONE),
      chip_tf=metadata.get(dna_model_pb2.OUTPUT_TYPE_CHIP_TF),
      splice_sites=metadata.get(dna_model_pb2.OUTPUT_TYPE_SPLICE_SITES),
      splice_site_usage=metadata.get(
          dna_model_pb2.OUTPUT_TYPE_SPLICE_SITE_USAGE
      ),
      splice_junctions=metadata.get(dna_model_pb2.OUTPUT_TYPE_SPLICE_JUNCTIONS),
      contact_maps=metadata.get(dna_model_pb2.OUTPUT_TYPE_CONTACT_MAPS),
      procap=metadata.get(dna_model_pb2.OUTPUT_TYPE_PROCAP),
  )


def _construct_output(
    output_dict: Mapping[
        dna_model_pb2.OutputType,
        track_data.TrackData | np.ndarray | junction_data.JunctionData,
    ],
):
  """Helper to construct an Output dataclass from a mapping of output types."""
  output = Output(
      atac=output_dict.get(dna_model_pb2.OUTPUT_TYPE_ATAC),
      cage=output_dict.get(dna_model_pb2.OUTPUT_TYPE_CAGE),
      dnase=output_dict.get(dna_model_pb2.OUTPUT_TYPE_DNASE),
      rna_seq=output_dict.get(dna_model_pb2.OUTPUT_TYPE_RNA_SEQ),
      chip_histone=output_dict.get(dna_model_pb2.OUTPUT_TYPE_CHIP_HISTONE),
      chip_tf=output_dict.get(dna_model_pb2.OUTPUT_TYPE_CHIP_TF),
      splice_sites=output_dict.get(dna_model_pb2.OUTPUT_TYPE_SPLICE_SITES),
      splice_site_usage=output_dict.get(
          dna_model_pb2.OUTPUT_TYPE_SPLICE_SITE_USAGE
      ),
      splice_junctions=output_dict.get(
          dna_model_pb2.OUTPUT_TYPE_SPLICE_JUNCTIONS
      ),
      contact_maps=output_dict.get(dna_model_pb2.OUTPUT_TYPE_CONTACT_MAPS),
      procap=output_dict.get(dna_model_pb2.OUTPUT_TYPE_PROCAP),
  )
  return output


def _make_output(
    responses: Iterator[PredictResponse],
    *,
    interval: genome.Interval | None = None,
) -> Output:
  """Helper to load an Output dataclass from a stream of response protos."""
  outputs = {}

  for response in responses:
    match response.WhichOneof('payload'):
      case 'output':
        outputs[response.output.output_type] = _make_output_data(
            response.output, responses, interval=interval
        )
      case 'tensor_chunk':
        raise ValueError('Received tensor chunk before output proto.')
      case _:
        raise ValueError(
            f'Unsupported response type: {response.WhichOneof("payload")}'
        )

  return _construct_output(outputs)


def _make_variant_output(
    responses: Iterator[dna_model_service_pb2.PredictVariantResponse],
) -> VariantOutput:
  """Helper to load an Output dataclass from a stream of response protos."""
  ref_outputs = {}
  alt_outputs = {}

  for response in responses:
    match response.WhichOneof('payload'):
      case 'reference_output':
        ref_outputs[response.reference_output.output_type] = _make_output_data(
            response.reference_output, responses
        )
      case 'alternate_output':
        alt_outputs[response.alternate_output.output_type] = _make_output_data(
            response.alternate_output, responses
        )
      case 'tensor_chunk':
        raise ValueError('Received tensor chunk before output proto.')
      case _:
        raise ValueError(
            f'Unsupported response type: {response.WhichOneof("payload")}'
        )

  return VariantOutput(
      reference=_construct_output(ref_outputs),
      alternate=_construct_output(alt_outputs),
  )


def _construct_anndata_from_proto(
    scorer_metadata: Sequence[dna_model_pb2.GeneScorerMetadata] | None,
    track_metadata: Sequence[dna_model_pb2.TrackMetadata],
    values: np.ndarray,
    interval: genome.Interval,
    variant: dna_model_pb2.Variant | None = None,
) -> anndata.AnnData:
  """Helper to construct `AnnData` from a scoring proto."""
  obs = None
  if scorer_metadata:
    metadata = []
    for gene_proto in scorer_metadata:
      scorer_metadata = {
          'gene_id': gene_proto.gene_id,
      }
      if gene_proto.HasField('strand'):
        scorer_metadata['strand'] = str(
            genome.Strand.from_proto(gene_proto.strand)
        )

      if gene_proto.HasField('name'):
        scorer_metadata['gene_name'] = gene_proto.name
      if gene_proto.HasField('type'):
        scorer_metadata['gene_type'] = gene_proto.type
      if gene_proto.HasField('junction_start'):
        scorer_metadata['junction_Start'] = gene_proto.junction_start
      if gene_proto.HasField('junction_end'):
        scorer_metadata['junction_End'] = gene_proto.junction_end

      metadata.append(scorer_metadata)

    obs = pd.DataFrame(metadata)
    obs.index = obs.index.map(str)

  var = track_data.metadata_from_proto(
      dna_model_pb2.TracksMetadata(metadata=track_metadata)
  )
  var.index = var.index.map(str)

  uns = {'interval': interval}
  if variant is not None:
    uns['variant'] = genome.Variant.from_proto(variant)
  layers = None
  if values.shape[0] > 1:
    layers = {'quantiles': values[1]}

  return anndata.AnnData(
      X=values[0],
      obs=obs,
      var=var,
      uns=uns,
      layers=layers,
  )


def _construct_score_variant(
    output: dna_model_pb2.ScoreVariantOutput,
    responses: Iterator[
        dna_model_service_pb2.ScoreVariantResponse
        | dna_model_service_pb2.ScoreIsmVariantResponse
    ],
    interval: genome.Interval,
) -> anndata.AnnData:
  """Returns `AnnData`  of variant scores from a ScoreVariantOutput proto."""
  # dna_model_pb2.ScoreVariantOutput currently has ONLY VariantData with values
  # and metadata.
  chunks = _read_tensor_chunks(
      responses, output.variant_data.values.chunk_count
  )
  values = tensor_utils.unpack_proto(output.variant_data.values, chunks)
  values = tensor_utils.upcast_floating(values)
  anndata_scores = _construct_anndata_from_proto(
      output.variant_data.metadata.gene_metadata,
      output.variant_data.metadata.track_metadata,
      values,
      interval=interval,
      variant=output.variant_data.metadata.variant,
  )
  return anndata_scores


def _make_score_variant_output(
    responses: Iterator[
        dna_model_service_pb2.ScoreVariantResponse
        | dna_model_service_pb2.ScoreIsmVariantResponse
    ],
    interval: genome.Interval,
) -> list[anndata.AnnData]:
  """Returns a list of `AnnData` variant scores from a stream of responses."""

  anndata_scores = []
  for response in responses:
    match response.WhichOneof('payload'):
      case 'output':
        anndata_scores.append(
            _construct_score_variant(
                response.output, responses, interval=interval
            )
        )
      case 'tensor_chunk':
        raise ValueError('Received tensor chunk before output proto.')
      case _:
        raise ValueError(
            f'Unsupported response type: {response.WhichOneof("payload")}'
        )
  return anndata_scores


def _construct_score_interval(
    output: dna_model_pb2.ScoreIntervalOutput,
    responses: Iterator[dna_model_service_pb2.ScoreIntervalResponse],
    interval: genome.Interval,
) -> anndata.AnnData:
  """Returns `AnnData` of interval scores from a ScoreIntervalOutput proto."""
  chunks = _read_tensor_chunks(
      responses, output.interval_data.values.chunk_count
  )
  values = tensor_utils.unpack_proto(output.interval_data.values, chunks)
  values = tensor_utils.upcast_floating(values)
  anndata_scores = _construct_anndata_from_proto(
      output.interval_data.metadata.gene_metadata,
      output.interval_data.metadata.track_metadata,
      values,
      interval=interval,
  )
  return anndata_scores


def _make_interval_output(
    responses: Iterator[dna_model_service_pb2.ScoreIntervalResponse],
    interval: genome.Interval,
) -> list[anndata.AnnData]:
  """Returns a list of `AnnData` interval scores from a stream of responses."""

  anndata_scores = []
  for response in responses:
    match response.WhichOneof('payload'):
      case 'output':
        anndata_scores.append(
            _construct_score_interval(
                response.output,
                responses,
                interval=interval,
            )
        )
      case 'tensor_chunk':
        raise ValueError('Received tensor chunk before output proto.')
      case _:
        raise ValueError(
            f'Unsupported response type: {response.WhichOneof("payload")}'
        )
  return anndata_scores


def _convert_ontologies_to_protos(
    ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
) -> Sequence[dna_model_pb2.OntologyTerm] | None:
  """Convert ontology terms or curies to unique list of OntologyTerm protos."""
  if ontology_terms is None:
    return None
  else:
    protos = []
    for term in dict.fromkeys(ontology_terms):
      if isinstance(term, ontology.OntologyTerm):
        protos.append(term.to_proto())
      else:
        protos.append(ontology.from_curie(term).to_proto())
    return protos


def validate_sequence_length(length: int):
  """Validate that the input sequence length is supported by the model."""
  if length not in SUPPORTED_SEQUENCE_LENGTHS.values():
    raise ValueError(
        f'Sequence length {length} not supported by the model.'
        f' Supported lengths: {[*SUPPORTED_SEQUENCE_LENGTHS.values()]}'
    )


class DnaClient:
  """Client for interacting with a DNA model server.

  Attributes:
    channel: gRPC channel to the DNA model server.
    metadata: Metadata to send with each request.
    model_version: Optional model version to use for the DNA model server. If
      none provided, the default model version will be used.
  """

  def __init__(
      self,
      *,
      channel: grpc.Channel,
      model_version: ModelVersion | None = None,
      metadata: Sequence[tuple[str, str]] = (),
  ):
    self._channel = channel
    self._metadata = metadata
    self._model_version = (
        model_version.name if model_version is not None else None
    )

  @retry_rpc
  def predict_sequence(
      self,
      sequence: str,
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
      interval: genome.Interval | None = None,
  ) -> Output:
    """Generate predictions for a given DNA sequence.

    Args:
      sequence: DNA sequence to make prediction for.
      organism: Organism to use for the prediction.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.
      interval: Optional interval from which the sequence was derived. This is
        used as the interval in the output TrackData.

    Returns:
      Output for the provided DNA sequence.
    """
    if not (unique_values := set(sequence)).issubset(
        _VALID_SEQUENCE_CHARACTERS
    ):
      invalid_characters = ','.join(unique_values - _VALID_SEQUENCE_CHARACTERS)
      raise ValueError(
          'Invalid sequence, must only contain the characters "ACGTN". Found'
          f' invalid characters: "{invalid_characters}"'
      )
    validate_sequence_length(len(sequence))
    requested_outputs = [o.to_proto() for o in dict.fromkeys(requested_outputs)]
    request = dna_model_service_pb2.PredictSequenceRequest(
        sequence=sequence,
        organism=organism.to_proto(),
        ontology_terms=_convert_ontologies_to_protos(ontology_terms),
        requested_outputs=requested_outputs,
        model_version=self._model_version,
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).PredictSequence(iter([request]), metadata=self._metadata)
    return _make_output(responses, interval=interval)

  def predict_sequences(
      self,
      sequences: Sequence[str],
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
      intervals: Sequence[genome.Interval] | None = None,
  ) -> list[Output]:
    """Generate predictions for a given DNA sequence.

    Args:
      sequences: DNA sequences to make predictions for.
      organism: Organism to use for the prediction.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.
      intervals: Optional intervals from which the sequences were derived. This
        is used as the interval in the output TrackData. Must be the same length
        as `sequences` if provided.

    Returns:
      Outputs for the provided DNA sequences.
    """
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(
              self.predict_sequence,
              sequence=sequence,
              organism=organism,
              ontology_terms=ontology_terms,
              requested_outputs=requested_outputs,
              interval=interval,
          )
          for sequence, interval in zip(
              sequences, intervals or [None] * len(sequences), strict=True
          )
      ]
      futures_as_completed = tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      )
      for future in futures_as_completed:
        if (exception := future.exception()) is not None:
          executor.shutdown(wait=False, cancel_futures=True)
          raise exception

      return [future.result() for future in futures]

  @retry_rpc
  def predict_interval(
      self,
      interval: genome.Interval,
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
  ) -> Output:
    """Generate predictions for a given DNA interval.

    Args:
      interval: DNA interval to make prediction for.
      organism: Organism to use for the prediction.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.

    Returns:
      Output for the provided DNA interval.
    """
    validate_sequence_length(interval.width)
    requested_outputs = [o.to_proto() for o in dict.fromkeys(requested_outputs)]
    request = dna_model_service_pb2.PredictIntervalRequest(
        interval=interval.to_proto(),
        organism=organism.to_proto(),
        ontology_terms=_convert_ontologies_to_protos(ontology_terms),
        requested_outputs=requested_outputs,
        model_version=self._model_version,
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).PredictInterval(iter([request]), metadata=self._metadata)
    return _make_output(responses)

  def predict_intervals(
      self,
      intervals: Sequence[genome.Interval],
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
  ) -> list[Output]:
    """Generate predictions for a sequence of DNA intervals.

    Args:
      intervals: DNA intervals to make predictions for.
      organism: Organism to use for the predictions.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.

    Returns:
      Outputs for the provided DNA intervals.
    """
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(
              self.predict_interval,
              interval=interval,
              organism=organism,
              ontology_terms=ontology_terms,
              requested_outputs=requested_outputs,
          )
          for interval in intervals
      ]
      futures_as_completed = tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      )
      for future in futures_as_completed:
        if (exception := future.exception()) is not None:
          executor.shutdown(wait=False, cancel_futures=True)
          raise exception

      return [future.result() for future in futures]

  @retry_rpc
  def predict_variant(
      self,
      interval: genome.Interval,
      variant: genome.Variant,
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
  ) -> VariantOutput:
    """Generate predictions for a given DNA variant.

    Args:
      interval: DNA interval to make prediction for.
      variant: DNA variant to make prediction for.
      organism: Organism to use for the prediction.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.

    Returns:
      Variant output for the provided DNA interval and variant.
    """
    validate_sequence_length(interval.width)
    requested_outputs = [o.to_proto() for o in dict.fromkeys(requested_outputs)]
    request = dna_model_service_pb2.PredictVariantRequest(
        interval=interval.to_proto(),
        variant=variant.to_proto(),
        organism=organism.to_proto(),
        ontology_terms=_convert_ontologies_to_protos(ontology_terms),
        requested_outputs=requested_outputs,
        model_version=self._model_version,
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).PredictVariant(iter([request]), metadata=self._metadata)
    return _make_variant_output(responses)

  def predict_variants(
      self,
      intervals: genome.Interval | Sequence[genome.Interval],
      variants: Sequence[genome.Variant],
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      requested_outputs: Iterable[OutputType],
      ontology_terms: Iterable[ontology.OntologyTerm | str] | None,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
  ) -> list[VariantOutput]:
    """Generate predictions for a given DNA variant.

    Args:
      intervals: DNA interval(s) to make predictions for.
      variants: DNA variants to make prediction for.
      organism: Organism to use for the prediction.
      requested_outputs: Iterable of OutputTypes indicating which subsets of
        predictions to return.
      ontology_terms: Iterable of ontology terms or curies to generate
        predictions for. If None returns all ontologies.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.

    Returns:
      Variant outputs for each DNA interval and variant pair.
    """
    if not isinstance(intervals, Sequence):
      intervals = [intervals] * len(variants)
    elif len(intervals) != len(variants):
      raise ValueError(
          'Intervals and variants must have the same length.'
          f'Got {len(intervals)} intervals and {len(variants)} variants.'
      )
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(
              self.predict_variant,
              interval=interval,
              variant=variant,
              organism=organism,
              ontology_terms=ontology_terms,
              requested_outputs=requested_outputs,
          )
          for interval, variant in zip(intervals, variants, strict=True)
      ]
      futures_as_completed = tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      )
      for future in futures_as_completed:
        if (exception := future.exception()) is not None:
          executor.shutdown(wait=False, cancel_futures=True)
          raise exception

      return [future.result() for future in futures]

  @retry_rpc
  def score_interval(
      self,
      interval: genome.Interval,
      interval_scorers: Sequence[interval_scorers_lib.IntervalScorerTypes] = (),
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
  ) -> list[anndata.AnnData]:
    """Generate interval scores for a single given interval.

    Args:
      interval: Interval to make prediction for.
      interval_scorers: Sequence of interval scorers to use for scoring. If no
        interval scorers are provided, the recommended interval scorers for the
        organism will be used.
      organism: Organism to use for the prediction.

    Returns:
      List of `AnnData` interval scores.
    """
    if not interval_scorers:
      interval_scorers = list(
          interval_scorers_lib.RECOMMENDED_INTERVAL_SCORERS.values()
      )

    validate_sequence_length(interval.width)
    if len(interval_scorers) != len(set(interval_scorers)):
      raise ValueError(
          f'Duplicate interval scorers requested: {interval_scorers}.'
      )
    if len(interval_scorers) > MAX_VARIANT_SCORERS_PER_REQUEST:
      raise ValueError(
          'Too many interval scorers requested, '
          f'maximum allowed: {MAX_VARIANT_SCORERS_PER_REQUEST}.'
      )
    if any(
        scorer.width is not None and scorer.width > interval.width
        for scorer in interval_scorers
    ):
      raise ValueError('Interval scorers must have widths <= interval width.')
    request = dna_model_service_pb2.ScoreIntervalRequest(
        interval=interval.to_proto(),
        interval_scorers=[scorer.to_proto() for scorer in interval_scorers],
        organism=organism.to_proto(),
        model_version=self._model_version,
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).ScoreInterval(iter([request]), metadata=self._metadata)
    interval_outputs = _make_interval_output(responses, interval)
    for ix in range(len(interval_scorers)):
      interval_outputs[ix].uns['interval_scorer'] = interval_scorers[ix]
    return interval_outputs

  def score_intervals(
      self,
      intervals: Sequence[genome.Interval],
      interval_scorers: Sequence[interval_scorers_lib.IntervalScorerTypes] = (),
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
  ) -> list[list[anndata.AnnData]]:
    """Generate interval scores for a sequence of intervals.

    Args:
      intervals: Sequence of DNA intervals to make prediction for.
      interval_scorers: Sequence of interval scorers to use for scoring. If no
        interval scorers are provided, the recommended interval scorers for the
        organism will be used.
      organism: Organism to use for the prediction.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.

    Returns:
      List of `AnnData` lists corresponding to score_interval
      outputs for each interval.
    """
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(
              self.score_interval,
              interval=interval,
              interval_scorers=interval_scorers,
              organism=organism,
          )
          for interval in intervals
      ]
      futures_as_completed = tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      )
      for future in futures_as_completed:
        if (exception := future.exception()) is not None:
          executor.shutdown(wait=False, cancel_futures=True)
          raise exception

      results = [future.result() for future in futures]
    return results

  @retry_rpc
  def score_variant(
      self,
      interval: genome.Interval,
      variant: genome.Variant,
      variant_scorers: Sequence[variant_scorers_lib.VariantScorerTypes] = (),
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
  ) -> list[anndata.AnnData]:
    """Generate variant scores for a single given DNA variant.

    Args:
      interval: DNA interval to make prediction for.
      variant: DNA variant to make prediction for.
      variant_scorers: Sequence of variant scorers to use for scoring. If no
        variant scorers are provided, the recommended variant scorers for the
        organism will be used.
      organism: Organism to use for the prediction.

    Returns:
      List of `AnnData` variant scores.
    """
    if not variant_scorers:
      variant_scorers = variant_scorers_lib.get_recommended_scorers(
          organism.to_proto()
      )

    validate_sequence_length(interval.width)
    for variant_scorer in variant_scorers:
      supported_organisms = variant_scorers_lib.SUPPORTED_ORGANISMS[
          variant_scorer.base_variant_scorer
      ]
      if organism.to_proto() not in supported_organisms:
        supported_organisms = [
            dna_model_pb2.Organism.Name(o).removeprefix('ORGANISM_')
            for o in supported_organisms
        ]
        raise ValueError(
            f'Unsupported organism: {organism.name} for scorer'
            f' {variant_scorer}. Supported organisms:'
            f' {supported_organisms}'
        )
    if len(variant_scorers) != len(set(variant_scorers)):
      raise ValueError(
          f'Duplicate variant scorers requested: {variant_scorers}.'
      )
    if len(variant_scorers) > MAX_VARIANT_SCORERS_PER_REQUEST:
      raise ValueError(
          'Too many variant scorers requested, '
          f'maximum allowed: {MAX_VARIANT_SCORERS_PER_REQUEST}.'
      )
    request = dna_model_service_pb2.ScoreVariantRequest(
        interval=interval.to_proto(),
        variant=variant.to_proto(),
        organism=organism.to_proto(),
        variant_scorers=[vs.to_proto() for vs in variant_scorers],
        model_version=self._model_version,
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).ScoreVariant(iter([request]), metadata=self._metadata)
    variant_outputs = _make_score_variant_output(responses, interval)
    for ix in range(len(variant_scorers)):
      variant_outputs[ix].uns['variant_scorer'] = variant_scorers[ix]
    return variant_outputs

  def score_variants(
      self,
      intervals: genome.Interval | Sequence[genome.Interval],
      variants: Sequence[genome.Variant],
      variant_scorers: Sequence[variant_scorers_lib.VariantScorerTypes] = (),
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
  ) -> list[list[anndata.AnnData]]:
    """Generate variant scores for a sequence of variants.

    Args:
      intervals: DNA interval(s) to make prediction for. If a single interval is
        provided, then the same interval will be used for all variants.
      variants: Sequence of DNA variants to make prediction for.
      variant_scorers: Sequence of variant scorers to use for scoring. If no
        variant scorers are provided, the recommended variant scorers for the
        organism will be used.
      organism: Organism to use for the prediction.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.

    Returns:
      List of `AnnData` lists corresponding to score_variant outputs for each
      variant.
    """
    if not isinstance(intervals, Sequence):
      intervals = [intervals] * len(variants)
    if len(intervals) != len(variants):
      raise ValueError(
          'Intervals and variants must have the same length.'
          f'Got {len(intervals)} intervals and {len(variants)} variants.'
      )
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(
              self.score_variant,
              interval=interval,
              variant=variant,
              variant_scorers=variant_scorers,
              organism=organism,
          )
          for interval, variant in zip(intervals, variants, strict=True)
      ]
      futures_as_completed = tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      )
      for future in futures_as_completed:
        if (exception := future.exception()) is not None:
          executor.shutdown(wait=False, cancel_futures=True)
          raise exception

      return [future.result() for future in futures]

  def score_ism_variants(
      self,
      interval: genome.Interval,
      ism_interval: genome.Interval,
      variant_scorers: Sequence[variant_scorers_lib.VariantScorerTypes] = (),
      *,
      organism: Organism = Organism.HOMO_SAPIENS,
      progress_bar: bool = True,
      max_workers: int = _DEFAULT_MAX_WORKERS,
  ) -> list[list[anndata.AnnData]]:
    """Generate in-silico mutagenesis (ISM) variant scores for a given interval.

    Args:
      interval: DNA interval to make the prediction for.
      ism_interval: Interval to perform ISM.
      variant_scorers: Sequence of variant scorers to use for scoring each
        variant. If no variant scorers are provided, the recommended variant
        scorers for the organism will be used.
      organism: Organism to use for the prediction.
      progress_bar: If True, show a progress bar.
      max_workers: Number of parallel workers to use.

    Returns:
      List of variant scores for each variant in the ISM interval.
    """
    if not variant_scorers:
      variant_scorers = variant_scorers_lib.get_recommended_scorers(
          organism.to_proto()
      )

    validate_sequence_length(interval.width)
    if ism_interval.negative_strand:
      raise ValueError('ISM interval must be on the positive strand.')

    ism_intervals = []
    for position in range(0, ism_interval.width, MAX_ISM_INTERVAL_WIDTH):
      ism_intervals.append(
          genome.Interval(
              ism_interval.chromosome,
              ism_interval.start + position,
              min(
                  ism_interval.start + position + MAX_ISM_INTERVAL_WIDTH,
                  ism_interval.end,
              ),
          )
      )

    @retry_rpc
    def _score_ism_variant(
        ism_interval: genome.Interval,
    ) -> list[anndata.AnnData]:
      request = dna_model_service_pb2.ScoreIsmVariantRequest(
          interval=interval.to_proto(),
          ism_interval=ism_interval.to_proto(),
          organism=organism.to_proto(),
          variant_scorers=[vs.to_proto() for vs in variant_scorers],
          model_version=self._model_version,
      )
      responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
          self._channel
      ).ScoreIsmVariant(iter([request]), metadata=self._metadata)

      return _make_score_variant_output(responses, interval)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as executor:
      futures = [
          executor.submit(_score_ism_variant, ism_interval)
          for ism_interval in ism_intervals
      ]
      ism_scores = []
      for future in tqdm.auto.tqdm(
          concurrent.futures.as_completed(futures),
          total=len(futures),
          disable=not progress_bar,
      ):
        ism_scores.extend(future.result())

    # Group scores by variant.
    ism_scores_by_variant: dict[str, list[anndata.AnnData]] = {}
    for variant_score in ism_scores:
      ism_scores_by_variant.setdefault(
          str(variant_score.uns['variant']), []
      ).append(variant_score)

    return list(ism_scores_by_variant.values())

  def output_metadata(
      self, organism: Organism = Organism.HOMO_SAPIENS
  ) -> OutputMetadata:
    """Get the metadata for a given organism.

    Args:
      organism: Organism to get metadata for.

    Returns:
      OutputMetadata for the provided organism.
    """
    request = dna_model_service_pb2.MetadataRequest(
        organism=organism.to_proto()
    )
    responses = dna_model_service_pb2_grpc.DnaModelServiceStub(
        self._channel
    ).GetMetadata(request, metadata=self._metadata)
    return construct_output_metadata(responses)


def create(
    api_key: str,
    *,
    model_version: ModelVersion | None = None,
    timeout: float | None = None,
    address: str | None = None,
) -> DnaClient:
  """Creates a model client for a given API key.

  Args:
    api_key: API key to use for authentication.
    model_version: Optional model version to use for the DNA model server. If
      none is provided, the default model will be used.
    timeout: Optional timeout for waiting for the channel to be ready.
    address: Optional server address to connect to.

  Returns:
   `DnaClient` instance.
  """
  options = [
      ('grpc.max_send_message_length', -1),
      ('grpc.max_receive_message_length', -1),
  ]
  address = address or 'dns:///gdmscience.googleapis.com:443'
  channel = grpc.secure_channel(
      address, grpc.ssl_channel_credentials(), options=options
  )
  grpc.channel_ready_future(channel).result(timeout)

  return DnaClient(
      channel=channel,
      model_version=model_version,
      metadata=[('x-goog-api-key', api_key)],
  )
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome import tensor_utils
from alphagenome.data import genome
from alphagenome.data import junction_data
from alphagenome.data import track_data
from alphagenome.interpretation import ism
from alphagenome.models import dna_client
from alphagenome.models import interval_scorers
from alphagenome.models import variant_scorers
from alphagenome.protos import dna_model_pb2
from alphagenome.protos import dna_model_service_pb2
from alphagenome.protos import dna_model_service_pb2_grpc
import anndata
import grpc
import numpy as np
import pandas as pd


class _FakeRpcError(grpc.RpcError):
  """Fake RPC error for testing."""

  def __init__(self, code: grpc.StatusCode):
    self._code = code

  def code(self) -> grpc.StatusCode:
    return self._code


def _generate_prediction_protos(
    predictions: dna_client.Output,
    requested_outputs: Sequence[dna_model_pb2.OutputType],
    bytes_per_chunk: int,
    response_proto_type: ...,
):
  """Helper to generate proto responses for the provided predictions."""
  for output_type in requested_outputs:
    prediction = predictions.get(dna_client.OutputType(output_type))
    if prediction is not None:
      if isinstance(prediction, track_data.TrackData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield response_proto_type(
            output=dna_model_pb2.Output(
                output_type=output_type, track_data=proto
            )
        )
      elif isinstance(prediction, junction_data.JunctionData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield response_proto_type(
            output=dna_model_pb2.Output(
                output_type=output_type, junction_data=proto
            )
        )
      else:
        raise ValueError(f'Unsupported prediction type: {type(prediction)}')

      for chunk in chunks:
        yield response_proto_type(tensor_chunk=chunk)


def _generate_variant_protos(
    predictions: dna_client.VariantOutput,
    requested_outputs: Sequence[dna_model_pb2.OutputType],
    bytes_per_chunk: int,
):
  """Helper to generate variant proto responses for the provided predictions."""
  for output_type in requested_outputs:
    prediction = predictions.reference.get(dna_client.OutputType(output_type))
    if prediction is not None:
      if isinstance(prediction, track_data.TrackData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield dna_model_service_pb2.PredictVariantResponse(
            reference_output=dna_model_pb2.Output(
                output_type=output_type, track_data=proto
            )
        )
      elif isinstance(prediction, junction_data.JunctionData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield dna_model_service_pb2.PredictVariantResponse(
            reference_output=dna_model_pb2.Output(
                output_type=output_type, junction_data=proto
            )
        )
      else:
        raise ValueError(f'Unsupported prediction type: {type(prediction)}')

      for chunk in chunks:
        yield dna_model_service_pb2.PredictVariantResponse(tensor_chunk=chunk)

  for output_type in requested_outputs:
    prediction = predictions.alternate.get(dna_client.OutputType(output_type))
    if prediction is not None:
      if isinstance(prediction, track_data.TrackData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield dna_model_service_pb2.PredictVariantResponse(
            alternate_output=dna_model_pb2.Output(
                output_type=output_type, track_data=proto
            )
        )
      elif isinstance(prediction, junction_data.JunctionData):
        proto, chunks = prediction.to_protos(bytes_per_chunk=bytes_per_chunk)
        yield dna_model_service_pb2.PredictVariantResponse(
            alternate_output=dna_model_pb2.Output(
                output_type=output_type, junction_data=proto
            )
        )
      else:
        raise ValueError(f'Unsupported prediction type: {type(prediction)}')

      for chunk in chunks:
        yield dna_model_service_pb2.PredictVariantResponse(tensor_chunk=chunk)


def _generate_variant_scoring_protos(
    scores: list[anndata.AnnData],
    bytes_per_chunk: int,
    response_proto_type: ...,
    variant: genome.Variant | None = None,
):
  """Helper to generate variant scoring responses for the provided scores."""
  for score in scores:
    track_metadata_protos = [
        dna_model_pb2.TrackMetadata(
            name=name,
            strand=genome.Strand.from_str(strand).to_proto(),
        )
        for name, strand in score.var[['name', 'strand']].values
    ]
    gene_metadata_protos = []
    if score.obs is not None and 'gene_id' in score.obs:
      for _, row in score.obs.iterrows():
        if (strand := row.get('strand')) is not None:
          strand = genome.Strand.from_str(strand).to_proto()
        gene_metadata_protos.append(
            dna_model_pb2.GeneScorerMetadata(
                gene_id=row['gene_id'],
                strand=strand,
                name=row.get('gene_name'),
                type=row.get('gene_type'),
                junction_start=row.get('junction_Start'),
                junction_end=row.get('junction_End'),
            )
        )

    if 'quantiles' in score.layers:
      score_tensor = np.stack([score.X, score.layers['quantiles']])
    else:
      score_tensor = score.X[np.newaxis]

    tensor_proto, chunks = tensor_utils.pack_tensor(
        score_tensor, bytes_per_chunk=bytes_per_chunk
    )
    yield response_proto_type(
        output=dna_model_pb2.ScoreVariantOutput(
            variant_data=dna_model_pb2.VariantData(
                values=tensor_proto,
                metadata=dna_model_pb2.VariantMetadata(
                    variant=variant.to_proto() if variant else None,
                    track_metadata=track_metadata_protos,
                    gene_metadata=gene_metadata_protos,
                ),
            )
        )
    )
    for chunk in chunks:
      yield response_proto_type(tensor_chunk=chunk)


def _generate_interval_scoring_protos(
    scores: list[anndata.AnnData],
    bytes_per_chunk: int,
    response_proto_type: ...,
    interval: genome.Interval,
):
  """Helper to generate interval scoring responses for the provided scores."""
  for score in scores:
    track_metadata_protos = [
        dna_model_pb2.TrackMetadata(
            name=name,
            strand=genome.Strand.from_str(strand).to_proto(),
        )
        for name, strand in score.var[['name', 'strand']].values
    ]
    gene_metadata_protos = []
    if score.obs is not None and 'gene_id' in score.obs:
      for _, row in score.obs.iterrows():
        if (strand := row.get('strand')) is not None:
          strand = genome.Strand.from_str(strand).to_proto()
        gene_metadata_protos.append(
            dna_model_pb2.GeneScorerMetadata(
                gene_id=row['gene_id'],
                strand=strand,
                name=row.get('gene_name'),
                type=row.get('gene_type'),
            )
        )

    tensor_proto, chunks = tensor_utils.pack_tensor(
        score.X[np.newaxis], bytes_per_chunk=bytes_per_chunk
    )
    yield response_proto_type(
        output=dna_model_pb2.ScoreIntervalOutput(
            interval_data=dna_model_pb2.IntervalData(
                values=tensor_proto,
                metadata=dna_model_pb2.IntervalMetadata(
                    interval=interval.to_proto(),
                    track_metadata=track_metadata_protos,
                    gene_metadata=gene_metadata_protos,
                ),
            )
        )
    )
    for chunk in chunks:
      yield response_proto_type(tensor_chunk=chunk)


def _create_example_model_predictions(
    *,
    sequence_length: int = 0,
    value: float = 0.0,
    interval: genome.Interval | None = None,
) -> dna_client.Output:
  """Helper to generate example model predictions."""
  if sequence_length == 0:
    if interval is None:
      raise ValueError('Interval must be provided for zero length sequences.')
    sequence_length = interval.width

  return dna_client.Output(
      atac=track_data.TrackData(
          values=np.full((sequence_length, 32), value, dtype=np.float32),
          metadata=pd.DataFrame({
              'name': [f'{i}' for i in range(32)],
              'strand': ['.'] * 32,
          }),
          interval=interval,
      ),
      rna_seq=track_data.TrackData(
          values=np.full((sequence_length, 64), value, dtype=np.float32),
          metadata=pd.DataFrame({
              'name': [f'{i}' for i in range(64)],
              'strand': ['.'] * 64,
          }),
          interval=interval,
      ),
      splice_junctions=junction_data.JunctionData(
          junctions=np.array([
              genome.Interval('chr1', 0, 1000, strand='+'),
              genome.Interval('chr1', 1500, 2000, strand='-'),
          ]),
          values=np.full([2, 3], value, dtype=np.float32),
          metadata=pd.DataFrame({'name': [f'{i}' for i in range(3)]}),
          interval=interval,
      ),
  )


def _create_mock_channel_and_stream(
    response_callable, *, bidi_stream: bool = True
) -> ...:
  mock_stream = mock.create_autospec(
      grpc.StreamStreamMultiCallable, side_effect=response_callable
  )
  mock_channel = mock.create_autospec(grpc.Channel)
  if bidi_stream:
    mock_channel.stream_stream.return_value = mock_stream
  else:
    mock_channel.unary_stream.return_value = mock_stream
  return mock_channel, mock_stream


class ClientTest(parameterized.TestCase):

  def _assert_output_equal(
      self,
      actual: dna_client.Output,
      expected: dna_client.Output,
      msg: ...,
  ) -> None:
    """Helper function to compare Output objects."""
    self.assertEqual(actual.atac, expected.atac, msg)
    self.assertEqual(actual.cage, expected.cage, msg)
    self.assertEqual(actual.dnase, expected.dnase, msg)
    self.assertEqual(actual.rna_seq, expected.rna_seq, msg)
    self.assertEqual(actual.chip_histone, expected.chip_histone, msg)
    self.assertEqual(actual.chip_tf, expected.chip_tf, msg)

    self.assertEqual(actual.splice_sites, expected.splice_sites, msg)
    self.assertEqual(actual.splice_site_usage, expected.splice_site_usage, msg)
    self.assertEqual(actual.splice_junctions, expected.splice_junctions)
    self.assertEqual(actual.contact_maps, expected.contact_maps, msg)

  def _assert_track_metadata_equal(
      self,
      actual: track_data.TrackMetadata,
      expected: track_data.TrackMetadata,
      msg: ...,
  ) -> None:
    if actual is not None and expected is not None:
      pd.testing.assert_frame_equal(actual, expected)
    else:
      self.assertEqual(actual, expected, msg)

  def _assert_output_metadata_equal(
      self,
      actual: dna_client.OutputMetadata,
      expected: dna_client.OutputMetadata,
      msg: ...,
  ) -> None:
    """Helper function to compare OutputMetadata objects."""
    self._assert_track_metadata_equal(actual.atac, expected.atac, msg)
    self._assert_track_metadata_equal(actual.cage, expected.cage, msg)
    self._assert_track_metadata_equal(actual.dnase, expected.dnase, msg)
    self._assert_track_metadata_equal(actual.rna_seq, expected.rna_seq, msg)
    self._assert_track_metadata_equal(
        actual.chip_histone, expected.chip_histone, msg
    )
    self._assert_track_metadata_equal(actual.chip_tf, expected.chip_tf, msg)
    self._assert_track_metadata_equal(
        actual.splice_sites, expected.splice_sites, msg
    )
    self._assert_track_metadata_equal(
        actual.splice_site_usage, expected.splice_site_usage, msg
    )
    self._assert_track_metadata_equal(
        actual.splice_junctions, expected.splice_junctions, msg
    )

  def _assert_track_data_equal(
      self,
      actual: track_data.TrackData,
      expected: track_data.TrackData,
      msg: ...,
  ) -> None:
    """Helper function to compare TrackData objects."""
    pd.testing.assert_frame_equal(actual.metadata, expected.metadata)
    self.assertEqual(actual.interval, expected.interval, msg)
    np.testing.assert_array_equal(actual.values, expected.values)
    self.assertEqual(actual.uns, expected.uns, msg)

  def _assert_junction_data_equal(
      self,
      actual: junction_data.JunctionData,
      expected: junction_data.JunctionData,
      msg: ...,
  ) -> None:
    pd.testing.assert_frame_equal(actual.metadata, expected.metadata)
    np.testing.assert_array_equal(actual.junctions, expected.junctions)
    np.testing.assert_array_equal(actual.values, expected.values)
    self.assertEqual(actual.interval, expected.interval, msg)
    self.assertEqual(actual.uns, expected.uns, msg)

  def _assert_anndata_equal(
      self,
      actual: anndata.AnnData,
      expected: anndata.AnnData,
  ) -> None:
    """Helper function to compare AnnData objects."""
    pd.testing.assert_frame_equal(actual.obs, expected.obs, check_like=True)
    pd.testing.assert_frame_equal(actual.var, expected.var, check_like=True)
    self.assertEqual(actual.uns['interval'], expected.uns['interval'])
    if 'variant' in expected.uns:
      self.assertEqual(actual.uns['variant'], expected.uns['variant'])
    np.testing.assert_array_equal(actual.X, expected.X)
    if 'quantiles' in expected.layers:
      np.testing.assert_array_equal(
          actual.layers['quantiles'], expected.layers['quantiles']
      )
    else:
      self.assertNotIn('quantiles', actual.layers)

  def setUp(self):
    super().setUp()
    self.addTypeEqualityFunc(dna_client.Output, self._assert_output_equal)
    self.addTypeEqualityFunc(
        track_data.TrackData, self._assert_track_data_equal
    )
    self.addTypeEqualityFunc(
        junction_data.JunctionData, self._assert_junction_data_equal
    )
    self.addTypeEqualityFunc(
        dna_client.OutputMetadata, self._assert_output_metadata_equal
    )

  @parameterized.product(
      (
          dict(
              requested_output_types=[*dna_client.OutputType],
              sequence_length=2048,
              expected=dna_client.Output(
                  atac=track_data.TrackData(
                      values=np.zeros((2048, 32), dtype=np.float32),
                      metadata=pd.DataFrame({
                          'name': [f'{i}' for i in range(32)],
                          'strand': ['.'] * 32,
                      }),
                  ),
                  rna_seq=track_data.TrackData(
                      values=np.zeros((2048, 64), dtype=np.float32),
                      metadata=pd.DataFrame({
                          'name': [f'{i}' for i in range(64)],
                          'strand': ['.'] * 64,
                      }),
                  ),
                  splice_junctions=junction_data.JunctionData(
                      junctions=np.array([
                          genome.Interval('chr1', 0, 1000, strand='+'),
                          genome.Interval('chr1', 1500, 2000, strand='-'),
                      ]),
                      values=np.zeros([2, 3], dtype=np.float32),
                      metadata=pd.DataFrame(
                          {'name': [f'{i}' for i in range(3)]}
                      ),
                  ),
              ),
          ),
          dict(
              requested_output_types={dna_client.OutputType.RNA_SEQ},
              sequence_length=16_384,
              expected=dna_client.Output(
                  rna_seq=track_data.TrackData(
                      values=np.zeros((16_384, 64), dtype=np.float32),
                      metadata=pd.DataFrame({
                          'name': [f'{i}' for i in range(64)],
                          'strand': ['.'] * 64,
                      }),
                  ),
              ),
          ),
          dict(
              requested_output_types={dna_client.OutputType.CONTACT_MAPS},
              sequence_length=2048,
              expected=dna_client.Output(),
          ),
      ),
      bytes_per_chunk=[0, 128],
      model_version=[None, dna_client.ModelVersion.FOLD_0],
      with_interval=[True, False],
  )
  def test_predict_sequence(
      self,
      requested_output_types: set[dna_client.OutputType] | None,
      sequence_length: int,
      expected: dna_client.Output,
      bytes_per_chunk: int,
      model_version: dna_client.ModelVersion | None,
      with_interval: bool,
  ):
    mock_predictions = _create_example_model_predictions(
        sequence_length=sequence_length
    )

    expected_request = dna_model_service_pb2.PredictSequenceRequest(
        sequence='A' * sequence_length,
        organism=dna_model_pb2.ORGANISM_HOMO_SAPIENS,
        requested_outputs=[o.to_proto() for o in requested_output_types],
        ontology_terms=[
            dna_model_pb2.OntologyTerm(
                ontology_type=dna_model_pb2.ONTOLOGY_TYPE_UBERON, id=4
            )
        ],
        model_version=model_version.name if model_version else None,
    )

    interval = None
    if with_interval:
      interval = genome.Interval('chr1', 0, sequence_length)
      expected_dict = {}
      for field in dataclasses.fields(expected):
        output_type = field.metadata['output_type']
        if output := expected.get(output_type):
          expected_dict[field.name] = dataclasses.replace(
              output, interval=interval
          )
      expected = dna_client.Output(**expected_dict)

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        self.assertEqual(request, expected_request)
        yield from _generate_prediction_protos(
            mock_predictions,
            request.requested_outputs,
            bytes_per_chunk,
            dna_model_service_pb2.PredictSequenceResponse,
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(
        channel=mock_channel, model_version=model_version
    )

    outputs = model.predict_sequence(
        'A' * sequence_length,
        organism=dna_client.Organism.HOMO_SAPIENS,
        ontology_terms=['UBERON:00004'],
        requested_outputs=requested_output_types,
        interval=interval,
    )

    self.assertEqual(outputs, expected)
    mock_stream.assert_called_once()

  @parameterized.product(
      sequence_length=[dna_client.SEQUENCE_LENGTH_2KB],
      num_predictions=[1, 4],
      num_workers=[1, 4],
      bytes_per_chunk=[0, 128],
      with_interval=[True, False],
  )
  def test_predict_sequences(
      self,
      sequence_length: int,
      num_predictions: int,
      num_workers: int,
      bytes_per_chunk: int,
      with_interval: bool,
  ):
    interval = None
    if with_interval:
      interval = genome.Interval('chr1', 0, sequence_length)

    mock_predictions = _create_example_model_predictions(
        sequence_length=sequence_length, interval=interval
    )

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_prediction_protos(
            mock_predictions,
            request.requested_outputs,
            bytes_per_chunk,
            dna_model_service_pb2.PredictSequenceResponse,
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)

    outputs = model.predict_sequences(
        ['A' * sequence_length] * num_predictions,
        organism=dna_client.Organism.HOMO_SAPIENS,
        ontology_terms=None,
        requested_outputs=[*dna_client.OutputType],
        progress_bar=False,
        max_workers=num_workers,
        intervals=[interval] * num_predictions if with_interval else None,
    )
    for output in outputs:
      self.assertEqual(output, mock_predictions)

    self.assertEqual(mock_stream.call_count, num_predictions)

  def test_predict_sequences_error_raises(self):
    mock_channel, mock_stream = _create_mock_channel_and_stream(
        _FakeRpcError(grpc.StatusCode.INTERNAL)
    )
    model = dna_client.DnaClient(channel=mock_channel)
    with self.assertRaises(grpc.RpcError):
      model.predict_sequences(
          ['A' * dna_client.SEQUENCE_LENGTH_2KB],
          ontology_terms=None,
          requested_outputs=[*dna_client.OutputType],
      )

    mock_stream.assert_called_once()

  def test_invalid_sequence_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError,
        'Invalid sequence, must only contain the characters "ACGTN". Found'
        ' invalid characters: "[wozers,]*"',
    ):
      model.predict_sequence(
          'wowzers',
          ontology_terms=None,
          requested_outputs=[dna_client.OutputType.ATAC],
      )

  @parameterized.product(
      (
          dict(
              requested_output_types={dna_client.OutputType.ATAC},
              interval=genome.Interval('chr1', 0, 2048),
              expected=dna_client.Output(
                  atac=track_data.TrackData(
                      values=np.zeros((2048, 32), dtype=np.float32),
                      metadata=pd.DataFrame({
                          'name': [f'{i}' for i in range(32)],
                          'strand': ['.'] * 32,
                      }),
                      interval=genome.Interval('chr1', 0, 2048),
                  )
              ),
          ),
      ),
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
      model_version=[None, dna_client.ModelVersion.FOLD_0],
  )
  def test_predict_interval(
      self,
      requested_output_types,
      interval,
      organism,
      expected,
      bytes_per_chunk,
      model_version,
  ):
    mock_predictions = _create_example_model_predictions(interval=interval)

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_prediction_protos(
            mock_predictions,
            request.requested_outputs,
            bytes_per_chunk,
            dna_model_service_pb2.PredictIntervalResponse,
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(
        channel=mock_channel, model_version=model_version
    )

    outputs = model.predict_interval(
        interval=interval,
        organism=organism,
        ontology_terms=['UBERON:00004'],
        requested_outputs=requested_output_types,
    )
    self.assertEqual(expected, outputs)

    mock_stream.assert_called_once()

  @parameterized.product(
      intervals=[
          [genome.Interval('chr1', 0, 2048)],
          [
              genome.Interval('chr1', 0, 2048),
              genome.Interval('chr1', 2048, 4096),
          ],
      ],
      num_workers=[1, 4],
      bytes_per_chunk=[0, 128],
  )
  def test_predict_intervals(self, intervals, num_workers, bytes_per_chunk):
    examples = {
        (interval.start, interval.end): _create_example_model_predictions(
            interval=interval, value=interval.start
        )
        for interval in intervals
    }

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_prediction_protos(
            examples[(request.interval.start, request.interval.end)],
            request.requested_outputs,
            bytes_per_chunk,
            dna_model_service_pb2.PredictIntervalResponse,
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)

    outputs = model.predict_intervals(
        intervals=intervals,
        ontology_terms=None,
        requested_outputs=[*dna_client.OutputType],
        max_workers=num_workers,
        progress_bar=False,
    )
    for interval, output in zip(intervals, outputs):
      self.assertEqual(output, examples[(interval.start, interval.end)])

    self.assertLen(intervals, mock_stream.call_count)

  def test_predict_intervals_error_raises(self):
    mock_channel, mock_stream = _create_mock_channel_and_stream(
        _FakeRpcError(grpc.StatusCode.INTERNAL)
    )
    model = dna_client.DnaClient(channel=mock_channel)
    with self.assertRaises(grpc.RpcError):
      model.predict_intervals(
          [genome.Interval('chr1', 0, 2048)],
          ontology_terms=None,
          requested_outputs=[*dna_client.OutputType],
      )

    mock_stream.assert_called_once()

  @parameterized.product(
      (
          dict(
              requested_output_types={dna_client.OutputType.ATAC},
              interval=genome.Interval('chr1', 0, 2048),
              variant=genome.Variant('chr1', 1000, 'A', 'C'),
              expected=(
                  dna_client.Output(
                      atac=track_data.TrackData(
                          values=np.zeros((2048, 32), dtype=np.float32),
                          metadata=pd.DataFrame({
                              'name': [f'{i}' for i in range(32)],
                              'strand': ['.'] * 32,
                          }),
                          interval=genome.Interval('chr1', 0, 2048),
                      )
                  ),
                  dna_client.Output(
                      atac=track_data.TrackData(
                          values=np.ones((2048, 32), dtype=np.float32),
                          metadata=pd.DataFrame({
                              'name': [f'{i}' for i in range(32)],
                              'strand': ['.'] * 32,
                          }),
                          interval=genome.Interval('chr1', 0, 2048),
                      )
                  ),
              ),
          ),
      ),
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
      model_version=[None, dna_client.ModelVersion.FOLD_1],
  )
  def test_predict_variant(
      self,
      requested_output_types,
      interval,
      variant,
      organism,
      expected,
      bytes_per_chunk,
      model_version,
  ):
    mock_predictions = dna_client.VariantOutput(
        reference=_create_example_model_predictions(interval=interval, value=0),
        alternate=_create_example_model_predictions(interval=interval, value=1),
    )
    expected = dna_client.VariantOutput(
        reference=expected[0],
        alternate=expected[1],
    )

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_variant_protos(
            mock_predictions, request.requested_outputs, bytes_per_chunk
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(
        channel=mock_channel, model_version=model_version
    )

    outputs = model.predict_variant(
        interval=interval,
        variant=variant,
        organism=organism,
        ontology_terms=['UBERON:00004'],
        requested_outputs=requested_output_types,
    )

    self.assertEqual(expected.reference, outputs.reference)
    self.assertEqual(expected.alternate, outputs.alternate)

    mock_stream.assert_called_once()

  @parameterized.product(
      intervals=[
          genome.Interval('chr1', 0, 2048),
          [
              genome.Interval('chr1', 0, 2048),
              genome.Interval('chr1', 2048, 4096),
          ],
      ],
      variants=[
          [
              genome.Variant('chr1', 1000, 'A', 'C'),
              genome.Variant('chr1', 2000, 'A', 'C'),
          ],
      ],
      num_workers=[1, 4],
      bytes_per_chunk=[0, 128],
  )
  def test_predict_variants(
      self, intervals, variants, num_workers, bytes_per_chunk
  ):
    if isinstance(intervals, genome.Interval):
      intervals = [intervals] * len(variants)
    examples = {
        (interval.start, interval.end): _create_example_model_predictions(
            interval=interval, value=interval.start
        )
        for interval in intervals
    }

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        key = (request.interval.start, request.interval.end)
        yield from _generate_variant_protos(
            dna_client.VariantOutput(
                reference=examples[key], alternate=examples[key]
            ),
            request.requested_outputs,
            bytes_per_chunk,
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)

    outputs = model.predict_variants(
        intervals=intervals,
        variants=variants,
        ontology_terms=None,
        requested_outputs=[*dna_client.OutputType],
        max_workers=num_workers,
        progress_bar=False,
    )
    for interval, output in zip(intervals, outputs, strict=True):
      expected = examples[(interval.start, interval.end)]
      self.assertEqual(output.reference, expected)
      self.assertEqual(output.alternate, expected)

    self.assertLen(intervals, mock_stream.call_count)

  def test_predict_variants_error_raises(self):
    mock_channel, mock_stream = _create_mock_channel_and_stream(
        _FakeRpcError(grpc.StatusCode.INTERNAL)
    )
    model = dna_client.DnaClient(channel=mock_channel)
    with self.assertRaises(grpc.RpcError):
      model.predict_variants(
          [genome.Interval('chr1', 0, 2048)],
          [genome.Variant('chr1', 1000, 'A', 'C')],
          ontology_terms=None,
          requested_outputs=[*dna_client.OutputType],
      )

    mock_stream.assert_called_once()

  def test_predict_variants_mismatch_lengths_raises(self):
    mock_channel, mock_stream = _create_mock_channel_and_stream(None)
    model = dna_client.DnaClient(channel=mock_channel)
    with self.assertRaisesRegex(
        ValueError, 'Intervals and variants must have the same length'
    ):
      model.predict_variants(
          [genome.Interval('chr1', 0, 2048), genome.Interval('chr1', 0, 2048)],
          [genome.Variant('chr1', 1000, 'A', 'C')],
          ontology_terms=None,
          requested_outputs=[*dna_client.OutputType],
      )
    mock_stream.assert_not_called()

  def test_output_metadata(self):

    def _mock_generate(requests, metadata):
      del metadata
      del requests
      yield dna_model_service_pb2.MetadataResponse(
          output_metadata=[
              dna_model_pb2.OutputMetadata(
                  output_type=dna_model_pb2.OUTPUT_TYPE_ATAC,
                  tracks=dna_model_pb2.TracksMetadata(
                      metadata=[
                          dna_model_pb2.TrackMetadata(
                              name=f'track_{i}',
                              strand=dna_model_pb2.STRAND_UNSTRANDED,
                          )
                          for i in range(32)
                      ]
                  ),
              ),
              dna_model_pb2.OutputMetadata(
                  output_type=dna_model_pb2.OUTPUT_TYPE_SPLICE_JUNCTIONS,
                  junctions=dna_model_pb2.JunctionsMetadata(
                      metadata=[
                          dna_model_pb2.JunctionMetadata(name=f'junction_{i}')
                          for i in range(16)
                      ]
                  ),
              ),
          ]
      )

    mock_channel, mock_stream = _create_mock_channel_and_stream(
        _mock_generate, bidi_stream=False
    )
    model = dna_client.DnaClient(channel=mock_channel)

    outputs = model.output_metadata(organism=dna_client.Organism.HOMO_SAPIENS)
    expected = dna_client.OutputMetadata(
        atac=track_data.TrackMetadata(
            {'name': [f'track_{i}' for i in range(32)], 'strand': ['.'] * 32}
        ),
        splice_junctions=junction_data.JunctionMetadata(
            {'name': [f'junction_{i}' for i in range(16)]}
        ),
    )
    self.assertEqual(expected, outputs)
    mock_stream.assert_called_once()

  def test_output_type_to_proto(self):
    expected = [
        dna_model_pb2.OUTPUT_TYPE_ATAC,
        dna_model_pb2.OUTPUT_TYPE_CAGE,
        dna_model_pb2.OUTPUT_TYPE_DNASE,
        dna_model_pb2.OUTPUT_TYPE_RNA_SEQ,
        dna_model_pb2.OUTPUT_TYPE_CHIP_HISTONE,
        dna_model_pb2.OUTPUT_TYPE_CHIP_TF,
        dna_model_pb2.OUTPUT_TYPE_SPLICE_SITES,
        dna_model_pb2.OUTPUT_TYPE_SPLICE_SITE_USAGE,
        dna_model_pb2.OUTPUT_TYPE_SPLICE_JUNCTIONS,
        dna_model_pb2.OUTPUT_TYPE_CONTACT_MAPS,
        dna_model_pb2.OUTPUT_TYPE_PROCAP,
    ]

    for output_type, expected_proto in zip(
        dna_client.OutputType, expected, strict=True
    ):
      self.assertEqual(output_type.to_proto(), expected_proto)

  def test_organism_to_proto(self):
    expected = [
        dna_model_pb2.ORGANISM_HOMO_SAPIENS,
        dna_model_pb2.ORGANISM_MUS_MUSCULUS,
    ]

    for organism, expected_proto in zip(
        dna_client.Organism, expected, strict=True
    ):
      self.assertEqual(organism.to_proto(), expected_proto)

  @parameterized.product(
      (
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              scorers=[
                  interval_scorers.GeneMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=2_001,
                      aggregation_type=(
                          interval_scorers.IntervalAggregationType.MEAN
                      ),
                  ),
                  interval_scorers.GeneMaskScorer(
                      requested_output=dna_client.OutputType.DNASE,
                      width=501,
                      aggregation_type=(
                          interval_scorers.IntervalAggregationType.SUM
                      ),
                  ),
              ],
          ),
      ),
      expected=[
          (
              anndata.AnnData(
                  X=np.zeros((5, 10)),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'interval': genome.Interval('chr1', 0, 2048),
                      'interval_scorer': interval_scorers.GeneMaskScorer(
                          requested_output=dna_client.OutputType.ATAC,
                          width=2_001,
                          aggregation_type=(
                              interval_scorers.IntervalAggregationType.MEAN
                          ),
                      ),
                  },
              ),
              anndata.AnnData(
                  X=np.ones((5, 10)),
                  obs=pd.DataFrame({
                      'gene_id': [f'{i}' for i in range(5)],
                      'strand': ['-'] * 5,
                      'gene_name': [f'gene_{i}' for i in range(5)],
                      'gene_type': [f'gene_type_{i}' for i in range(5)],
                  }),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'interval': genome.Interval('chr1', 0, 2048),
                      'interval_scorer': interval_scorers.GeneMaskScorer(
                          requested_output=dna_client.OutputType.DNASE,
                          width=501,
                          aggregation_type=(
                              interval_scorers.IntervalAggregationType.SUM
                          ),
                      ),
                  },
              ),
          ),
      ],
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
  )
  def test_score_interval(
      self,
      interval,
      scorers,
      expected,
      organism,
      bytes_per_chunk,
  ):

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_interval_scoring_protos(
            scores=expected,
            bytes_per_chunk=bytes_per_chunk,
            response_proto_type=dna_model_service_pb2.ScoreIntervalResponse,
            interval=genome.Interval.from_proto(request.interval),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    outputs = model.score_interval(
        interval=interval,
        organism=organism,
        interval_scorers=scorers,
    )

    for expected_anndata, output_anndata in zip(expected, outputs):
      self._assert_anndata_equal(expected_anndata, output_anndata)

    mock_stream.assert_called_once()

  @parameterized.product(organism=list(dna_client.Organism))
  def test_recommended_interval_scorers(self, organism):
    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_interval_scoring_protos(
            scores=[
                anndata.AnnData(
                    np.zeros((0, 0)),
                    var=pd.DataFrame(columns=['name', 'strand']),
                )
                for _ in range(len(request.interval_scorers))
            ],
            bytes_per_chunk=1024,
            response_proto_type=dna_model_service_pb2.ScoreIntervalResponse,
            interval=genome.Interval.from_proto(request.interval),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    scores = model.score_interval(
        interval=genome.Interval('chr1', 0, 2**20), organism=organism
    )

    self.assertSameElements(
        [score.uns['interval_scorer'] for score in scores],
        interval_scorers.RECOMMENDED_INTERVAL_SCORERS.values(),
    )
    mock_stream.assert_called_once()

  def test_duplicate_interval_scorers_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError, 'Duplicate interval scorers requested'
    ):
      model.score_interval(
          interval=genome.Interval('chr1', 0, 2048),
          interval_scorers=[
              interval_scorers.GeneMaskScorer(
                  requested_output=dna_client.OutputType.DNASE,
                  width=501,
                  aggregation_type=(
                      interval_scorers.IntervalAggregationType.SUM
                  ),
              )
          ]
          * 2,
      )

  def test_invalid_width_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(ValueError, 'must have widths <= interval'):
      model.score_interval(
          interval=genome.Interval('chr1', 0, 2048),
          interval_scorers=[
              interval_scorers.GeneMaskScorer(
                  requested_output=dna_client.OutputType.DNASE,
                  width=10_001,
                  aggregation_type=(
                      interval_scorers.IntervalAggregationType.SUM
                  ),
              )
          ],
      )

  def test_exceed_max_interval_scorers_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError, 'Too many interval scorers requested'
    ):
      scorers = []
      for output_type in interval_scorers.SUPPORTED_OUTPUT_TYPES[
          interval_scorers.BaseIntervalScorer.GENE_MASK
      ]:
        for width in interval_scorers.SUPPORTED_WIDTHS[
            interval_scorers.BaseIntervalScorer.GENE_MASK
        ]:
          scorers.append(
              interval_scorers.GeneMaskScorer(
                  requested_output=output_type,
                  width=width,
                  aggregation_type=(
                      interval_scorers.IntervalAggregationType.SUM
                  ),
              )
          )
      model.score_interval(
          interval=genome.Interval('chr1', 0, 2048), interval_scorers=scorers
      )

  @parameterized.product(
      (
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              scorers=[
                  interval_scorers.GeneMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=2_001,
                      aggregation_type=(
                          interval_scorers.IntervalAggregationType.MEAN
                      ),
                  ),
                  interval_scorers.GeneMaskScorer(
                      requested_output=dna_client.OutputType.DNASE,
                      width=501,
                      aggregation_type=(
                          interval_scorers.IntervalAggregationType.SUM
                      ),
                  ),
              ],
          ),
      ),
      expected=[
          (
              anndata.AnnData(
                  X=np.zeros((5, 10)),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'interval': genome.Interval('chr1', 0, 2048),
                      'interval_scorer': interval_scorers.GeneMaskScorer(
                          requested_output=dna_client.OutputType.ATAC,
                          width=2_001,
                          aggregation_type=(
                              interval_scorers.IntervalAggregationType.MEAN
                          ),
                      ),
                  },
              ),
              anndata.AnnData(
                  X=np.ones((5, 10)),
                  obs=pd.DataFrame({
                      'gene_id': [f'{i}' for i in range(5)],
                      'strand': ['-'] * 5,
                      'gene_name': [f'gene_{i}' for i in range(5)],
                      'gene_type': [f'gene_type_{i}' for i in range(5)],
                  }),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'interval': genome.Interval('chr1', 0, 2048),
                      'interval_scorer': interval_scorers.GeneMaskScorer(
                          requested_output=dna_client.OutputType.DNASE,
                          width=501,
                          aggregation_type=(
                              interval_scorers.IntervalAggregationType.SUM
                          ),
                      ),
                  },
              ),
          ),
      ],
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
  )
  def test_score_intervals(
      self,
      interval,
      scorers,
      expected,
      organism,
      bytes_per_chunk,
  ):
    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_interval_scoring_protos(
            scores=expected,
            bytes_per_chunk=bytes_per_chunk,
            response_proto_type=dna_model_service_pb2.ScoreIntervalResponse,
            interval=genome.Interval.from_proto(request.interval),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    all_outputs = model.score_intervals(
        intervals=[interval, interval],
        organism=organism,
        interval_scorers=scorers,
    )

    for outputs in all_outputs:
      for expected_anndata, output_anndata in zip(expected, outputs):
        self._assert_anndata_equal(expected_anndata, output_anndata)

    self.assertEqual(mock_stream.call_count, 2)

  @parameterized.product(
      (
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              variant=genome.Variant('chr1', 1000, 'A', 'C'),
              scorers=[
                  variant_scorers.CenterMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=10_001,
                      aggregation_type=(
                          variant_scorers.AggregationType.DIFF_MEAN
                      ),
                  ),
                  variant_scorers.GeneMaskLFCScorer(
                      requested_output=dna_client.OutputType.RNA_SEQ,
                  ),
              ],
          ),
      ),
      expected=[
          (
              anndata.AnnData(
                  X=np.zeros((5, 10)),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'variant': genome.Variant('chr1', 1000, 'A', 'C'),
                      'interval': genome.Interval('chr1', 0, 2048),
                      'variant_scorer': variant_scorers.CenterMaskScorer(
                          requested_output=dna_client.OutputType.ATAC,
                          width=10_001,
                          aggregation_type=(
                              variant_scorers.AggregationType.DIFF_MEAN
                          ),
                      ),
                  },
              ),
              anndata.AnnData(
                  X=np.ones((5, 10)),
                  obs=pd.DataFrame({
                      'gene_id': [f'{i}' for i in range(5)],
                      'strand': ['-'] * 5,
                      'gene_name': [f'gene_{i}' for i in range(5)],
                      'gene_type': [f'gene_type_{i}' for i in range(5)],
                  }),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'variant': genome.Variant('chr1', 1000, 'A', 'C'),
                      'interval': genome.Interval('chr1', 0, 2048),
                      'variant_scorer': variant_scorers.GeneMaskLFCScorer(
                          requested_output=dna_client.OutputType.RNA_SEQ,
                      ),
                  },
                  layers={'quantiles': np.zeros((5, 10))},
              ),
          ),
          (
              anndata.AnnData(
                  X=np.zeros((5, 10)),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'variant': genome.Variant('chr1', 1000, 'A', 'C'),
                      'interval': genome.Interval('chr1', 0, 2048),
                      'variant_scorer': variant_scorers.CenterMaskScorer(
                          requested_output=dna_client.OutputType.ATAC,
                          width=10_001,
                          aggregation_type=(
                              variant_scorers.AggregationType.DIFF_MEAN
                          ),
                      ),
                  },
              ),
              anndata.AnnData(
                  X=np.ones((5, 10)),
                  var=pd.DataFrame({
                      'name': [f'{i}' for i in range(10)],
                      'strand': ['.'] * 10,
                  }),
                  uns={
                      'variant': genome.Variant('chr1', 1000, 'A', 'C'),
                      'interval': genome.Interval('chr1', 0, 2048),
                      'variant_scorer': variant_scorers.GeneMaskLFCScorer(
                          requested_output=dna_client.OutputType.RNA_SEQ,
                      ),
                  },
              ),
          ),
      ],
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
  )
  def test_score_variant(
      self,
      interval,
      variant,
      scorers,
      expected,
      organism,
      bytes_per_chunk,
  ):

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_variant_scoring_protos(
            scores=expected,
            bytes_per_chunk=bytes_per_chunk,
            response_proto_type=dna_model_service_pb2.ScoreVariantResponse,
            variant=genome.Variant.from_proto(request.variant),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    outputs = model.score_variant(
        interval=interval,
        variant=variant,
        organism=organism,
        variant_scorers=scorers,
    )

    for expected_anndata, output_anndata in zip(expected, outputs):
      self._assert_anndata_equal(expected_anndata, output_anndata)

    mock_stream.assert_called_once()

  def test_duplicate_variant_scorers_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError, 'Duplicate variant scorers requested'
    ):
      model.score_variant(
          interval=genome.Interval('chr1', 0, 2048),
          variant=genome.Variant('chr1', 1000, 'A', 'C'),
          variant_scorers=[
              variant_scorers.GeneMaskLFCScorer(
                  requested_output=dna_client.OutputType.RNA_SEQ,
              ),
              variant_scorers.GeneMaskLFCScorer(
                  requested_output=dna_client.OutputType.RNA_SEQ,
              ),
          ],
      )

  def test_invalid_organism_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Unsupported organism: MUS_MUSCULUS for scorer PolyadenylationScorer().'
        " Supported organisms: ['HOMO_SAPIENS']",
    ):
      model.score_variant(
          interval=genome.Interval('chr1', 0, 2048),
          variant=genome.Variant('chr1', 1000, 'A', 'C'),
          variant_scorers=[variant_scorers.PolyadenylationScorer()],
          # The PaQTL scorer doesn't currently support mouse.
          organism=dna_client.Organism.MUS_MUSCULUS,
      )

  def test_exceed_max_variant_scorers_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError, 'Too many variant scorers requested'
    ):
      variant_scorers_to_use = []
      for output_type in variant_scorers.SUPPORTED_OUTPUT_TYPES[
          variant_scorers.BaseVariantScorer.CENTER_MASK
      ]:
        for width in variant_scorers.SUPPORTED_WIDTHS[
            variant_scorers.BaseVariantScorer.CENTER_MASK
        ]:
          variant_scorers_to_use.append(
              variant_scorers.CenterMaskScorer(
                  requested_output=output_type,
                  width=width,
                  aggregation_type=variant_scorers.AggregationType.DIFF_MEAN,
              )
          )
      model.score_variant(
          interval=genome.Interval('chr1', 0, 2048),
          variant=genome.Variant('chr1', 1000, 'A', 'C'),
          variant_scorers=variant_scorers_to_use,
      )

  @parameterized.product(organism=list(dna_client.Organism))
  def test_recommended_variant_scorers(self, organism):
    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_variant_scoring_protos(
            scores=[
                anndata.AnnData(
                    np.zeros((0, 0)),
                    var=pd.DataFrame(columns=['name', 'strand']),
                )
                for _ in range(len(request.variant_scorers))
            ],
            bytes_per_chunk=1024,
            response_proto_type=dna_model_service_pb2.ScoreVariantResponse,
            variant=genome.Variant.from_proto(request.variant),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    scores = model.score_variant(
        interval=genome.Interval('chr1', 0, 2048),
        variant=genome.Variant('chr1', 1000, 'A', 'C'),
        organism=organism,
    )

    self.assertSameElements(
        [score.uns['variant_scorer'] for score in scores],
        variant_scorers.get_recommended_scorers(organism.to_proto()),
    )
    mock_stream.assert_called_once()

  @parameterized.product(
      (
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              scorers=[
                  variant_scorers.CenterMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=10_001,
                      aggregation_type=(
                          variant_scorers.AggregationType.DIFF_MEAN
                      ),
                  ),
                  variant_scorers.GeneMaskLFCScorer(
                      requested_output=dna_client.OutputType.RNA_SEQ,
                  ),
                  variant_scorers.SpliceJunctionScorer(),
              ],
          ),
      ),
      expected=[(
          anndata.AnnData(
              X=np.ones((5, 10)),
              obs=pd.DataFrame({'gene_id': [f'{i}' for i in range(5)]}),
              var=pd.DataFrame({
                  'name': [f'{i}' for i in range(10)],
                  'strand': ['.'] * 10,
              }),
              uns={
                  'interval': genome.Interval('chr1', 0, 2048),
                  'variant_scorer': variant_scorers.CenterMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=10_001,
                      aggregation_type=(
                          variant_scorers.AggregationType.DIFF_MEAN
                      ),
                  ),
              },
          ),
          anndata.AnnData(
              X=np.ones((5, 10)),
              obs=pd.DataFrame({'gene_id': [f'{i}' for i in range(5)]}),
              var=pd.DataFrame({
                  'name': [f'{i}' for i in range(10)],
                  'strand': ['.'] * 10,
              }),
              uns={
                  'interval': genome.Interval('chr1', 0, 2048),
                  'variant_scorer': variant_scorers.GeneMaskLFCScorer(
                      requested_output=dna_client.OutputType.RNA_SEQ,
                  ),
              },
          ),
          anndata.AnnData(
              X=np.ones((5, 10)),
              obs=pd.DataFrame({
                  'gene_id': [f'{i}' for i in range(5)],
                  'junction_Start': list(range(5)),
                  'junction_End': list(range(1, 6)),
              }),
              var=pd.DataFrame({
                  'name': [f'{i}' for i in range(10)],
                  'strand': ['.'] * 10,
              }),
              uns={
                  'interval': genome.Interval('chr1', 0, 2048),
                  'variant_scorer': variant_scorers.SpliceJunctionScorer(),
              },
          ),
      )],
      variants=[
          [
              genome.Variant('chr1', 100, 'G', 'T'),
          ],
          [
              genome.Variant('chr1', 100, 'G', 'T'),
              genome.Variant('chr1', 1000, 'A', 'C'),
              genome.Variant('chr1', 1001, 'A', 'C'),
              genome.Variant('chr1', 1002, 'A', 'C'),
          ],
      ],
      organism=[
          dna_client.Organism.HOMO_SAPIENS,
          dna_client.Organism.MUS_MUSCULUS,
      ],
      bytes_per_chunk=[0, 128],
  )
  def test_score_variants(
      self,
      interval: genome.Interval,
      variants: list[genome.Variant],
      scorers: list[dna_client.VariantScorerTypes],
      expected: list[anndata.AnnData],
      organism: dna_client.Organism,
      bytes_per_chunk: int,
  ):
    position_to_expected_scores = {}
    for variant in variants:
      scores = []
      for score in expected:
        score = score.copy()
        score.uns['variant'] = variant
        score.X *= variant.position
        scores.append(score)
      position_to_expected_scores[variant.position] = scores

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        yield from _generate_variant_scoring_protos(
            scores=position_to_expected_scores[request.variant.position],
            bytes_per_chunk=bytes_per_chunk,
            response_proto_type=dna_model_service_pb2.ScoreVariantResponse,
            variant=genome.Variant.from_proto(request.variant),
        )

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)
    all_scores = model.score_variants(
        intervals=interval,
        variants=variants,
        organism=organism,
        variant_scorers=scorers,
    )

    for scores in all_scores:
      self.assertLen(scores, len(expected))
      expected = position_to_expected_scores[scores[0].uns['variant'].position]
      for expected_anndata, output_anndata in zip(expected, scores):
        self._assert_anndata_equal(output_anndata, expected_anndata)

    self.assertLen(variants, mock_stream.call_count)

  @parameterized.product(
      (
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              ism_interval=genome.Interval('chr1', 10, 11),
              scorers=[
                  variant_scorers.CenterMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=501,
                      aggregation_type=(
                          variant_scorers.AggregationType.DIFF_MEAN
                      ),
                  ),
                  variant_scorers.PolyadenylationScorer(),
              ],
              example_scores=[
                  anndata.AnnData(
                      X=np.zeros((5, 10)),
                      obs=pd.DataFrame({'gene_id': [f'{i}' for i in range(5)]}),
                      var=pd.DataFrame({
                          'name': [f'{i}' for i in range(10)],
                          'strand': ['.'] * 10,
                      }),
                      uns={
                          'interval': genome.Interval('chr1', 0, 2048),
                          'variant_scorer': variant_scorers.CenterMaskScorer(
                              requested_output=dna_client.OutputType.ATAC,
                              width=10_001,
                              aggregation_type=(
                                  variant_scorers.AggregationType.DIFF_MEAN
                              ),
                          ),
                      },
                  ),
              ],
              expected_variants=[
                  genome.Variant('chr1', 11, 'A', 'C'),
                  genome.Variant('chr1', 11, 'A', 'G'),
                  genome.Variant('chr1', 11, 'A', 'T'),
              ],
          ),
          dict(
              interval=genome.Interval('chr1', 0, 2048),
              ism_interval=genome.Interval('chr1', 10, 21),
              scorers=[
                  variant_scorers.CenterMaskScorer(
                      requested_output=dna_client.OutputType.ATAC,
                      width=501,
                      aggregation_type=(
                          variant_scorers.AggregationType.DIFF_MEAN
                      ),
                  ),
                  variant_scorers.PolyadenylationScorer(),
              ],
              example_scores=[
                  anndata.AnnData(
                      X=np.zeros((5, 10)),
                      obs=pd.DataFrame({'gene_id': [f'{i}' for i in range(5)]}),
                      var=pd.DataFrame({
                          'name': [f'{i}' for i in range(10)],
                          'strand': ['.'] * 10,
                      }),
                      uns={
                          'interval': genome.Interval('chr1', 0, 2048),
                          'variant_scorer': variant_scorers.CenterMaskScorer(
                              requested_output=dna_client.OutputType.ATAC,
                              width=10_001,
                              aggregation_type=(
                                  variant_scorers.AggregationType.DIFF_MEAN
                              ),
                          ),
                      },
                  ),
                  anndata.AnnData(
                      X=np.ones((5, 10)),
                      obs=pd.DataFrame({'gene_id': [f'{i}' for i in range(5)]}),
                      var=pd.DataFrame({
                          'name': [f'{i}' for i in range(10)],
                          'strand': ['.'] * 10,
                      }),
                      uns={
                          'interval': genome.Interval('chr1', 0, 2048),
                          'variant_scorer': (
                              variant_scorers.PolyadenylationScorer()
                          ),
                      },
                      layers={'quantiles': np.zeros((5, 10))},
                  ),
              ],
              expected_variants=[
                  genome.Variant('chr1', 11, 'A', 'C'),
                  genome.Variant('chr1', 11, 'A', 'G'),
                  genome.Variant('chr1', 11, 'A', 'T'),
                  genome.Variant('chr1', 12, 'A', 'C'),
                  genome.Variant('chr1', 12, 'A', 'G'),
                  genome.Variant('chr1', 12, 'A', 'T'),
                  genome.Variant('chr1', 13, 'A', 'C'),
                  genome.Variant('chr1', 13, 'A', 'G'),
                  genome.Variant('chr1', 13, 'A', 'T'),
                  genome.Variant('chr1', 14, 'A', 'C'),
                  genome.Variant('chr1', 14, 'A', 'G'),
                  genome.Variant('chr1', 14, 'A', 'T'),
                  genome.Variant('chr1', 15, 'A', 'C'),
                  genome.Variant('chr1', 15, 'A', 'G'),
                  genome.Variant('chr1', 15, 'A', 'T'),
                  genome.Variant('chr1', 16, 'A', 'C'),
                  genome.Variant('chr1', 16, 'A', 'G'),
                  genome.Variant('chr1', 16, 'A', 'T'),
                  genome.Variant('chr1', 17, 'A', 'C'),
                  genome.Variant('chr1', 17, 'A', 'G'),
                  genome.Variant('chr1', 17, 'A', 'T'),
                  genome.Variant('chr1', 18, 'A', 'C'),
                  genome.Variant('chr1', 18, 'A', 'G'),
                  genome.Variant('chr1', 18, 'A', 'T'),
                  genome.Variant('chr1', 19, 'A', 'C'),
                  genome.Variant('chr1', 19, 'A', 'G'),
                  genome.Variant('chr1', 19, 'A', 'T'),
                  genome.Variant('chr1', 20, 'A', 'C'),
                  genome.Variant('chr1', 20, 'A', 'G'),
                  genome.Variant('chr1', 20, 'A', 'T'),
                  genome.Variant('chr1', 21, 'A', 'C'),
                  genome.Variant('chr1', 21, 'A', 'G'),
                  genome.Variant('chr1', 21, 'A', 'T'),
              ],
          ),
      ),
      bytes_per_chunk=[0, 128],
  )
  def test_score_ism_variant(
      self,
      interval,
      ism_interval,
      scorers,
      bytes_per_chunk: int,
      example_scores,
      expected_variants,
  ):

    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        ism_interval = genome.Interval.from_proto(request.ism_interval)
        for variant in ism.ism_variants(ism_interval, 'A' * ism_interval.width):
          yield from _generate_variant_scoring_protos(
              scores=example_scores,
              bytes_per_chunk=bytes_per_chunk,
              response_proto_type=dna_model_service_pb2.ScoreIsmVariantResponse,
              variant=variant,
          )

    mock_channel, _ = _create_mock_channel_and_stream(_mock_generate)

    model = dna_client.DnaClient(channel=mock_channel)
    ism_scores = model.score_ism_variants(
        interval=interval,
        ism_interval=ism_interval,
        variant_scorers=scorers,
    )
    self.assertLen(ism_scores, len(expected_variants))
    ism_scores = sorted(ism_scores, key=lambda x: str(x[0].uns['variant']))
    for expected_variant, outputs in zip(
        expected_variants, ism_scores, strict=True
    ):
      for output, example_output in zip(outputs, example_scores, strict=True):
        expected = example_output.copy()
        expected.uns['variant'] = expected_variant
        self._assert_anndata_equal(expected, output)

  def test_score_negative_strand_ism_interval_raises_error(self):
    model = dna_client.DnaClient(channel=mock.create_autospec(grpc.Channel))
    with self.assertRaisesRegex(
        ValueError, 'ISM interval must be on the positive strand.'
    ):
      model.score_ism_variants(
          interval=genome.Interval('chr1', 0, 2048),
          ism_interval=genome.Interval(
              'chr1', 10, 11, strand=genome.STRAND_NEGATIVE
          ),
          variant_scorers=[],
      )

  def test_create(self):
    with (
        mock.patch.object(grpc, 'secure_channel') as mock_secure_channel,
        mock.patch.object(grpc, 'channel_ready_future'),
    ):
      _ = dna_client.create('foo')
      mock_secure_channel.assert_called_once_with(
          'dns:///gdmscience.googleapis.com:443',
          mock.ANY,
          options=mock.ANY,
      )

  def test_missing_chunk_raises_error(self):
    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        for response in _generate_prediction_protos(
            _create_example_model_predictions(
                sequence_length=len(request.sequence)
            ),
            request.requested_outputs,
            bytes_per_chunk=128,
            response_proto_type=dna_model_service_pb2.PredictSequenceResponse,
        ):
          if response.WhichOneof('payload') != 'tensor_chunk':
            yield response

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)

    with self.assertRaisesRegex(
        ValueError, 'Expected tensor_chunk, got "output" payload'
    ):
      _ = model.predict_sequence(
          sequence='A' * 2048,
          requested_outputs=[
              dna_client.OutputType.ATAC,
              dna_client.OutputType.RNA_SEQ,
          ],
          ontology_terms=None,
      )

    mock_stream.assert_called_once()

  def test_missing_end_of_stream_chunk_raises_error(self):
    def _mock_generate(requests, metadata):
      del metadata
      for request in requests:
        for response in _generate_prediction_protos(
            _create_example_model_predictions(
                sequence_length=len(request.sequence)
            ),
            request.requested_outputs,
            bytes_per_chunk=128,
            response_proto_type=dna_model_service_pb2.PredictSequenceResponse,
        ):
          if response.WhichOneof('payload') != 'tensor_chunk':
            yield response

    mock_channel, mock_stream = _create_mock_channel_and_stream(_mock_generate)
    model = dna_client.DnaClient(channel=mock_channel)

    with self.assertRaisesRegex(
        ValueError, 'Expected tensor_chunk, got end of stream'
    ):
      _ = model.predict_sequence(
          sequence='A' * 2048,
          requested_outputs=[dna_client.OutputType.ATAC],
          ontology_terms=None,
      )

    mock_stream.assert_called_once()


class RpcRetryTest(parameterized.TestCase):

  def test_retry_rpc(self):
    mock_channel, _ = _create_mock_channel_and_stream([
        _FakeRpcError(grpc.StatusCode.UNAVAILABLE),
        'bar',
    ])

    @functools.partial(dna_client.retry_rpc, initial_backoff=0.01)
    def foo(channel):
      return channel.stream_stream('method')(iter([]))

    self.assertEqual(foo(mock_channel), 'bar')

  @parameterized.named_parameters(
      {
          'testcase_name': 'normal',
          'initial_backoff': 1.25,
          'backoff_multiplier': 1.5,
          'max_attempts': 5,
          'expected_backoff': [1.25, 1.875, 2.8125, 4.21875],
      },
      {
          'testcase_name': 'no_backoff_multiplier',
          'initial_backoff': 1,
          'backoff_multiplier': 1.0,
          'max_attempts': 2,
          'expected_backoff': [1.0],
      },
      {
          'testcase_name': 'no_retries',
          'initial_backoff': 1,
          'backoff_multiplier': 1.0,
          'max_attempts': 1,
          'expected_backoff': [],
      },
  )
  @mock.patch.object(time, 'sleep', autospec=True)
  def test_retry_fails_after_max_attempts(
      self,
      mock_sleep: mock.Mock,
      initial_backoff: float,
      backoff_multiplier: float,
      max_attempts: int,
      expected_backoff: Sequence[float],
  ):
    mock_channel, _ = _create_mock_channel_and_stream(
        _FakeRpcError(grpc.StatusCode.UNAVAILABLE)
    )

    @functools.partial(
        dna_client.retry_rpc,
        max_attempts=max_attempts,
        initial_backoff=initial_backoff,
        backoff_multiplier=backoff_multiplier,
        jitter=0.0,
    )
    def function(channel: grpc.Channel):
      return dna_model_service_pb2_grpc.DnaModelServiceStub(
          channel
      ).PredictSequence(iter([dna_model_service_pb2.PredictSequenceRequest()]))

    with self.assertRaises(grpc.RpcError):
      _ = function(mock_channel)

    mock_sleep.assert_has_calls(
        [mock.call(backoff) for backoff in expected_backoff]
    )

  def test_invalid_backoff_multiplier_raises_error(self):
    with self.assertRaisesRegex(
        ValueError, 'Backoff multiplier must be >= 1.0.'
    ):

      @functools.partial(dna_client.retry_rpc, backoff_multiplier=0.5)
      def foo():
        return 'bar'

      _ = foo()


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module for AlphaGenome model outputs."""

from collections.abc import Callable, Iterable
import dataclasses
import enum
from typing import Literal

from alphagenome import typing
from alphagenome.data import junction_data
from alphagenome.data import ontology
from alphagenome.data import track_data
from alphagenome.protos import dna_model_pb2
import pandas as pd


class OutputType(enum.Enum):
  """Enumeration of all the available types of outputs.

  Attributes:
    ATAC: ATAC-seq tracks capturing chromatin accessibility.
    CAGE: CAGE (Cap Analysis of Gene Expression) tracks capturing gene
      expression.
    DNASE: DNase I hypersensitive site tracks capturing chromatin accessibility.
    RNA_SEQ: RNA sequencing tracks capturing gene expression.
    CHIP_HISTONE: ChIP-seq tracks capturing histone modifications.
    CHIP_TF: ChIP-seq tracks capturing transcription factor binding.
    SPLICE_SITES: Splice site tracks capturing donor and acceptor splice sites.
    SPLICE_SITE_USAGE: Splice site usage tracks capturing the fraction of the
      time that each splice site is used.
    SPLICE_JUNCTIONS: Splice junction tracks capturing split read RNA-seq counts
      for each junction.
    CONTACT_MAPS: Contact map tracks capturing 3D DNA-DNA contact probabilities.
    PROCAP: Precision Run-On sequencing and capping, used to measure gene
      expression.
  """

  ATAC = dna_model_pb2.OUTPUT_TYPE_ATAC
  CAGE = dna_model_pb2.OUTPUT_TYPE_CAGE
  DNASE = dna_model_pb2.OUTPUT_TYPE_DNASE
  RNA_SEQ = dna_model_pb2.OUTPUT_TYPE_RNA_SEQ
  CHIP_HISTONE = dna_model_pb2.OUTPUT_TYPE_CHIP_HISTONE
  CHIP_TF = dna_model_pb2.OUTPUT_TYPE_CHIP_TF
  SPLICE_SITES = dna_model_pb2.OUTPUT_TYPE_SPLICE_SITES
  SPLICE_SITE_USAGE = dna_model_pb2.OUTPUT_TYPE_SPLICE_SITE_USAGE
  SPLICE_JUNCTIONS = dna_model_pb2.OUTPUT_TYPE_SPLICE_JUNCTIONS
  CONTACT_MAPS = dna_model_pb2.OUTPUT_TYPE_CONTACT_MAPS
  PROCAP = dna_model_pb2.OUTPUT_TYPE_PROCAP

  def __lt__(self, other: 'OutputType'):
    """Compares if an other `OutputType` enum value is less than this one."""
    return self.value < other.value

  def to_proto(self) -> dna_model_pb2.OutputType:
    """Converts the `OutputType` enum to a protobuf enum."""
    return self.value

  def __repr__(self) -> str:
    """Returns name of the `OutputType` enum as the string representation."""
    return self.name


@typing.jaxtyped
@dataclasses.dataclass(frozen=True)
class Output:
  """Model outputs for a single prediction.

  Attributes:
    atac: TrackData of type OutputType.ATAC.
    cage: TrackData of type OutputType.CAGE.
    dnase: TrackData of type OutputType.DNASE.
    rna_seq: TrackData of type OutputType.RNA_SEQ.
    chip_histone: TrackData of type OutputType.CHIP_HISTONE.
    chip_tf: TrackData of type OutputType.CHIP_TF.
    splice_sites: TrackData of type OutputType.SPLICE_SITES.
    splice_site_usage: TrackData of type OutputType.SPLICE_SITE_USAGE.
    splice_junctions: TrackData of type OutputType.SPLICE_JUNCTIONS.
    contact_maps: TrackData of type OutputType.CONTACT_MAPS.
    procap: TrackData of type OutputType.PROCAP.
  """

  atac: track_data.TrackData | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.ATAC}
  )
  cage: track_data.TrackData | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CAGE}
  )
  dnase: track_data.TrackData | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.DNASE}
  )
  rna_seq: track_data.TrackData | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.RNA_SEQ}
  )
  chip_histone: track_data.TrackData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.CHIP_HISTONE},
  )
  chip_tf: track_data.TrackData | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CHIP_TF}
  )

  splice_sites: track_data.TrackData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.SPLICE_SITES},
  )
  splice_site_usage: track_data.TrackData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.SPLICE_SITE_USAGE},
  )
  splice_junctions: junction_data.JunctionData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.SPLICE_JUNCTIONS},
  )

  contact_maps: track_data.TrackData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.CONTACT_MAPS},
  )
  procap: track_data.TrackData | None = dataclasses.field(
      default=None,
      metadata={'output_type': OutputType.PROCAP},
  )

  def get(
      self, output_type: OutputType
  ) -> track_data.TrackData | junction_data.JunctionData | None:
    """Gets the track data for the specified output type.

    Args:
      output_type: The type of output to retrieve.

    Returns:
      The track data for the specified output type, or None if no such data
      exists.
    """
    for field in dataclasses.fields(self):
      if field.metadata['output_type'] == output_type:
        return getattr(self, field.name)

  def map_track_data(
      self,
      fn: Callable[
          [track_data.TrackData, OutputType],
          track_data.TrackData | None,
      ],
  ) -> 'Output':
    """Applies a transformation function to each `TrackData`.

    Args:
      fn: The function to apply to each `TrackData`. It should take a
        `TrackData` object and an `OutputType` enum as input and return a
        `TrackData` object or None.

    Returns:
      A new `Output` object with the transformed track data.
    """
    output_dict = {}
    for field in dataclasses.fields(self):
      output_type = field.metadata['output_type']
      value = self.get(output_type)
      if isinstance(value, track_data.TrackData):
        output_dict[field.name] = fn(value, output_type)
      else:
        output_dict[field.name] = value
    return Output(**output_dict)

  def filter_to_strand(self, strand: Literal['+', '-', '.']) -> 'Output':
    """Filters tracks by DNA strand.

    Args:
      strand: The strand to filter by ('+', '-', or '.').

    Returns:
      A new `Output` object with only the tracks on the specified strand.
    """

    def _filter_to_strand(
        tdata: track_data.TrackData, output_type: OutputType
    ) -> track_data.TrackData | None:
      del output_type  # Unused.
      return tdata.filter_tracks(tdata.strands == strand)

    return self.map_track_data(_filter_to_strand)

  def filter_ontology_terms(
      self, ontology_terms: Iterable[ontology.OntologyTerm]
  ) -> 'Output':
    """Filters tracks to specific ontology terms.

    Args:
      ontology_terms: An iterable of `OntologyTerm` objects to filter to.

    Returns:
      A new `Output` object with only the tracks associated with the specified
      ontology terms.
    """

    def _filter_ontology(
        tdata: track_data.TrackData, output_type: OutputType
    ) -> track_data.TrackData | None:
      del output_type  # Unused.
      if track_ontologies := tdata.ontology_terms:
        return tdata.filter_tracks(
            [o in ontology_terms for o in track_ontologies]
        )
      else:
        return tdata

    return self.map_track_data(_filter_ontology)

  def filter_output_type(self, output_types: Iterable[OutputType]) -> 'Output':
    """Filters tracks to specific output type.

    Args:
      output_types: An iterable of `OutputType` enums to filter by.

    Returns:
      A new `Output` object with only the tracks of the specified output types.
    """
    output_dict = {}
    for field in dataclasses.fields(self):
      output_type = field.metadata['output_type']
      if output_type in output_types:
        output_dict[field.name] = self.get(output_type)
      else:
        output_dict[field.name] = None

    return Output(**output_dict)

  def resize(self, width: int) -> 'Output':
    """Resizes all track data to a specified width.

    Args:
      width: The desired width in base pairs.

    Returns:
      A new `Output` object with resized track data.
    """
    return self.map_track_data(lambda tdata, _: tdata.resize(width))

  def __add__(self, other: 'Output') -> 'Output':
    """Adds the values of two `Output` objects element-wise.

    Args:
      other: The `Output` object to add.

    Returns:
      A new `Output` object with the summed values.
    """

    def add_track_data(
        track_data1,
        output_type: OutputType,
    ):
      """Adds two `TrackData` objects for a specific output type."""
      track_data2 = other.get(output_type)
      if track_data1 is None or track_data2 is None:
        return None
      return track_data1 + track_data2

    return self.map_track_data(add_track_data)

  def __sub__(self, other: 'Output') -> 'Output':
    """Subtracts the values of two `Output` objects element-wise.

    Args:
      other: The `Output` object to subtract.

    Returns:
      A new `Output` object with the difference of the values.
    """

    def sub_track_data(track_data1, output_type: OutputType):
      """Subtracts two `TrackData` objects for a specific output type."""
      track_data2 = other.get(output_type)
      if track_data1 is None or track_data2 is None:
        return None
      return track_data1 - track_data2

    return self.map_track_data(sub_track_data)


@dataclasses.dataclass(frozen=True)
class OutputMetadata:
  """Metadata detailing the content of model output.

  Attributes:
    atac: Metadata for ATAC-seq tracks.
    cage: Metadata for CAGE tracks.
    dnase: Metadata for DNase I hypersensitive site tracks.
    rna_seq: Metadata for RNA sequencing tracks.
    chip_histone: Metadata for ChIP-seq tracks capturing histone modifications.
    chip_tf: Metadata for ChIP-seq tracks capturing transcription factor
      binding.
    splice_sites: Metadata for splice site tracks.
    splice_site_usage: Metadata for splice site usage tracks.
    splice_junctions: Metadata for splice junction tracks.
    contact_maps: Metadata for contact map tracks.
    procap: Metadata for procap tracks.
  """

  atac: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.ATAC}
  )
  cage: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CAGE}
  )
  dnase: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.DNASE}
  )
  rna_seq: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.RNA_SEQ}
  )
  chip_histone: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CHIP_HISTONE}
  )
  chip_tf: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CHIP_TF}
  )
  splice_sites: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.SPLICE_SITES}
  )
  splice_site_usage: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.SPLICE_SITE_USAGE}
  )
  splice_junctions: junction_data.JunctionMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.SPLICE_JUNCTIONS}
  )
  contact_maps: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.CONTACT_MAPS}
  )
  procap: track_data.TrackMetadata | None = dataclasses.field(
      default=None, metadata={'output_type': OutputType.PROCAP}
  )

  def get(self, output: OutputType) -> track_data.TrackMetadata | None:
    """Gets the track metadata for a given output type.

    Args:
      output: The `OutputType` enum value.

    Returns:
      The corresponding track metadata, or None if it doesn't exist.
    """
    match output:
      case OutputType.ATAC:
        return self.atac
      case OutputType.CAGE:
        return self.cage
      case OutputType.DNASE:
        return self.dnase
      case OutputType.RNA_SEQ:
        return self.rna_seq
      case OutputType.CHIP_HISTONE:
        return self.chip_histone
      case OutputType.CHIP_TF:
        return self.chip_tf
      case OutputType.SPLICE_SITES:
        return self.splice_sites
      case OutputType.SPLICE_JUNCTIONS:
        return self.splice_junctions
      case OutputType.SPLICE_SITE_USAGE:
        return self.splice_site_usage
      case OutputType.CONTACT_MAPS:
        return self.contact_maps
      case OutputType.PROCAP:
        return self.procap

  def concatenate(self) -> track_data.TrackMetadata:
    """Concatenates all metadata into a single DataFrame.

    Returns:
      A pandas DataFrame containing all the track metadata, with an additional
      column 'output_type' specifying the type of each track.
    """
    df_list = []
    for output_type in OutputType:
      if (df := self.get(output_type)) is not None:
        assert isinstance(df, pd.DataFrame)
        df_list.append(df.assign(output_type=output_type))
    return pd.concat(df_list)


@typing.jaxtyped
@dataclasses.dataclass(frozen=True)
class VariantOutput:
  """Model outputs for a variant prediction.

  Attributes:
    reference: The model output for the reference sequence.
    alternate: The model output for the alternate sequence.
  """

  reference: Output
  alternate: Output
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import ontology
from alphagenome.data import track_data
from alphagenome.models import dna_output
import numpy as np
import pandas as pd


_EXAMPLE_ONTOLOGY_TERM = 'UBERON:0002037'

_ATAC_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar', 'baz', 'buz', 'fux'],
        strand=['.'] * 5,
        padding=[False, False, False, False, True],
        ontology_curie=[
            _EXAMPLE_ONTOLOGY_TERM,
            _EXAMPLE_ONTOLOGY_TERM,
            _EXAMPLE_ONTOLOGY_TERM,
            'UBERON:0000005',
            None,
        ],
        extra=[1] * 5,
    )
)
_CAGE_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar', 'baz'],
        strand=['.'] * 3,
        padding=[False] * 3,
        ontology_curie=[_EXAMPLE_ONTOLOGY_TERM] * 3,
        extra=[1] * 3,
    )
)
_DNASE_METADATA = pd.DataFrame(
    dict(name=['foo'], strand=['.'], padding=[False], extra=[1])
)
_RNA_SEQ_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'foo', 'baz', 'buz'],
        strand=['+', '-', '.', '.'],
        ontology_curie=[_EXAMPLE_ONTOLOGY_TERM] * 4,
        padding=[False] * 4,
        extra=[1] * 4,
    )
)
_CHIP_HISTONE_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar', 'baz', 'buz', 'quz'],
        strand=['.'] * 5,
        padding=[False] * 5,
        extra=[1] * 5,
    )
)
_SPLICING_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar', 'foo', 'bar'],
        strand=['+'] * 2 + ['-'] * 2,
        padding=[False] * 4,
        extra=[1] * 4,
    )
)


def _create_track_data(
    sequence_length: int,
    metadata: pd.DataFrame,
    *,
    ontology_terms: list[ontology.OntologyTerm | None] | None = None,
) -> track_data.TrackData:
  metadata = metadata[~metadata['padding']]
  if ontology_terms is not None:
    if 'ontology_curie' in metadata.columns:
      metadata = metadata[
          metadata['ontology_curie'].isin(
              [o.ontology_curie for o in ontology_terms if o is not None]
          )
      ]
    else:
      metadata = metadata[slice(0, 0)]
  return track_data.TrackData(
      np.zeros(
          (sequence_length, len(metadata)),
          dtype=np.float32,
      ),
      metadata,
  )


def _get_output(sequence_length: int = 10):
  return dna_output.Output(
      atac=_create_track_data(sequence_length, _ATAC_METADATA),
      cage=_create_track_data(sequence_length, _CAGE_METADATA),
      dnase=_create_track_data(sequence_length, _DNASE_METADATA),
      rna_seq=_create_track_data(sequence_length, _RNA_SEQ_METADATA),
      chip_histone=None,
      chip_tf=None,
      splice_sites=None,
      splice_site_usage=None,
      splice_junctions=None,
      contact_maps=None,
  )


def _get_rnaseq_atac_output():
  """Manually specified RNA-seq and ATAC Outputs for testing diff and add."""
  atac_track_data_1 = track_data.TrackData(
      values=np.array(
          [
              [0.0, 0.2, 0.3, 0.4],
              [0.1, 0.3, 0.5, 0.6],
              [0.2, 0.4, 0.7, 0.8],
              [0.5, 0.1, 0.2, 0.6],
              [0.2, 0.4, 0.7, 0.8],
          ],
          dtype=np.float32,
      ),
      metadata=pd.DataFrame({
          'name': ['track_0', 'track_1', 'track_2', 'track_3'],
          'strand': '.',
          'tissue': ['HEART', 'BRAIN', 'BANANA', 'STOMACH'],
          'padding': [False, False, False, False],
      }),
  )

  atac_track_data_2 = track_data.TrackData(
      values=-1 * atac_track_data_1.values,
      metadata=atac_track_data_1.metadata,
  )

  rna_seq_track_data_1 = track_data.TrackData(
      values=np.array(
          [
              [1.0, 1.1, 1.2, 1.3, 1.4],
              [1.5, 1.6, 1.7, 1.8, 1.9],
              [1.2, 1.4, 1.7, 1.8, 1.9],
              [1.3, 1.4, 1.7, 1.8, 1.9],
              [2.0, 2.1, 2.2, 2.3, 2.4],
          ],
          dtype=np.float32,
      ),
      metadata=pd.DataFrame({
          'name': ['track_0', 'track_1', 'track_2', 'track_3', 'track_4'],
          'strand': ['+', '-', '-', '+', '.'],
          'tissue': ['BLADDER', 'PANCREAS', 'SKIN', 'PANCREAS', ''],
          'padding': [False, False, False, False, True],
      }),
  )

  rna_seq_track_data_2 = track_data.TrackData(
      values=-1 * rna_seq_track_data_1.values,
      metadata=rna_seq_track_data_1.metadata,
  )

  # Build the 2 Output objects.
  output_1 = dna_output.Output(
      atac=atac_track_data_1,
      rna_seq=rna_seq_track_data_1,
  )
  output_2 = dna_output.Output(
      atac=atac_track_data_2,
      rna_seq=rna_seq_track_data_2,
  )
  output_3 = dna_output.Output(
      atac=atac_track_data_2,
      rna_seq=None,
  )
  return output_1, output_2, output_3


class OutputTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.output = _get_output()
    # Additional manually specified outputs for testing diff and add.
    self.output1, self.output2, self.output3 = _get_rnaseq_atac_output()

  def test_get(self):
    atac_output = self.output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertLen(
        _ATAC_METADATA[~_ATAC_METADATA['padding']],
        atac_output.num_tracks,
    )
    self.assertIsNone(self.output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_map_track_data(self):

    def _fn(tdata, output_type):
      del output_type
      return tdata.select_tracks_by_index([0])

    filtered_output = self.output.map_track_data(_fn)

    atac_output = filtered_output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertEqual(atac_output.num_tracks, 1)

    cage_output = filtered_output.get(dna_output.OutputType.CAGE)
    self.assertIsNotNone(cage_output)
    self.assertEqual(cage_output.num_tracks, 1)

    dnase_output = filtered_output.get(dna_output.OutputType.DNASE)
    self.assertIsNotNone(dnase_output)
    self.assertEqual(dnase_output.num_tracks, 1)

    rna_seq_output = filtered_output.get(dna_output.OutputType.RNA_SEQ)
    self.assertIsNotNone(rna_seq_output)
    self.assertEqual(rna_seq_output.num_tracks, 1)

    self.assertIsNone(self.output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_filter_to_strand_plus(self):
    filtered_output = self.output.filter_to_strand('+')

    atac_output = filtered_output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertEqual(atac_output.num_tracks, 0)

    cage_output = filtered_output.get(dna_output.OutputType.CAGE)
    self.assertIsNotNone(cage_output)
    self.assertEqual(cage_output.num_tracks, 0)

    dnase_output = filtered_output.get(dna_output.OutputType.DNASE)
    self.assertIsNotNone(dnase_output)
    self.assertEqual(dnase_output.num_tracks, 0)

    rna_seq_output = filtered_output.get(dna_output.OutputType.RNA_SEQ)
    self.assertIsNotNone(rna_seq_output)
    self.assertEqual(rna_seq_output.num_tracks, 1)

    self.assertIsNone(filtered_output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_filter_to_strand_minus(self):
    filtered_output = self.output.filter_to_strand('-')

    atac_output = filtered_output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertEqual(atac_output.num_tracks, 0)

    cage_output = filtered_output.get(dna_output.OutputType.CAGE)
    self.assertIsNotNone(cage_output)
    self.assertEqual(cage_output.num_tracks, 0)

    dnase_output = filtered_output.get(dna_output.OutputType.DNASE)
    self.assertIsNotNone(dnase_output)
    self.assertEqual(dnase_output.num_tracks, 0)

    rna_seq_output = filtered_output.get(dna_output.OutputType.RNA_SEQ)
    self.assertIsNotNone(rna_seq_output)
    self.assertEqual(rna_seq_output.num_tracks, 1)

    self.assertIsNone(filtered_output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_filter_to_strand_unstranded(self):
    filtered_output = self.output.filter_to_strand('.')

    atac_output = filtered_output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertLen(
        _ATAC_METADATA[~_ATAC_METADATA['padding']], atac_output.num_tracks
    )

    cage_output = filtered_output.get(dna_output.OutputType.CAGE)
    self.assertIsNotNone(cage_output)
    self.assertLen(
        _CAGE_METADATA[~_CAGE_METADATA['padding']],
        cage_output.num_tracks,
    )

    dnase_output = filtered_output.get(dna_output.OutputType.DNASE)
    self.assertIsNotNone(dnase_output)
    self.assertLen(
        _DNASE_METADATA[~_DNASE_METADATA['padding']],
        dnase_output.num_tracks,
    )

    rna_seq_output = filtered_output.get(dna_output.OutputType.RNA_SEQ)
    self.assertIsNotNone(rna_seq_output)
    self.assertEqual(rna_seq_output.num_tracks, 2)

    self.assertIsNone(filtered_output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_filter_output_type(self):
    output = self.output.filter_output_type({dna_output.OutputType.ATAC})
    self.assertIsInstance(
        output.get(dna_output.OutputType.ATAC), track_data.TrackData
    )
    self.assertIsNone(output.get(dna_output.OutputType.CAGE))
    self.assertIsNone(output.get(dna_output.OutputType.DNASE))
    self.assertIsNone(output.get(dna_output.OutputType.CONTACT_MAPS))

  def test_filter_ontology_terms(self):
    filtered_output = self.output.filter_ontology_terms(
        {ontology.from_curie(_EXAMPLE_ONTOLOGY_TERM)}
    )
    dnase_output = filtered_output.get(dna_output.OutputType.DNASE)
    self.assertIsNotNone(dnase_output)
    self.assertLen(
        _DNASE_METADATA,
        dnase_output.num_tracks,
    )
    atac_output = filtered_output.get(dna_output.OutputType.ATAC)
    self.assertIsNotNone(atac_output)
    self.assertEqual(
        atac_output.num_tracks,
        np.sum(_ATAC_METADATA['ontology_curie'] == _EXAMPLE_ONTOLOGY_TERM),
    )

  def test_output_diff(self):
    output_diff = self.output1 - self.output2
    self.assertIsInstance(output_diff.rna_seq, track_data.TrackData)
    self.assertIsInstance(output_diff.atac, track_data.TrackData)

    # To fix failing build (since these fields can be None). Can't be list comp.
    assert self.output1.rna_seq is not None
    assert self.output2.rna_seq is not None
    assert output_diff.rna_seq is not None
    assert self.output1.atac is not None
    assert self.output2.atac is not None
    assert output_diff.atac is not None

    manual_diff_rnaseq = (
        self.output1.rna_seq.values - self.output2.rna_seq.values
    )
    np.testing.assert_array_equal(
        output_diff.rna_seq.values, manual_diff_rnaseq
    )

    manual_diff_atac = self.output1.atac.values - self.output2.atac.values
    np.testing.assert_array_equal(output_diff.atac.values, manual_diff_atac)

    # output3 has None for rna_seq. Where None is passed, just return None
    # rather than trying to do arithmetic.
    output_diff = self.output1 - self.output3
    self.assertIsNone(output_diff.rna_seq)
    self.assertIsNotNone(output_diff.atac)

    output_diff = self.output3 - self.output1
    self.assertIsNone(output_diff.rna_seq)
    self.assertIsNotNone(output_diff.atac)

  def test_output_add(self):
    output_sum = self.output1 + self.output2
    self.assertIsInstance(output_sum.rna_seq, track_data.TrackData)
    self.assertIsInstance(output_sum.atac, track_data.TrackData)

    # To fix failing build (since these fields can be None). Can't be list comp.
    assert self.output1.rna_seq is not None
    assert self.output2.rna_seq is not None
    assert output_sum.rna_seq is not None
    assert self.output1.atac is not None
    assert self.output2.atac is not None
    assert output_sum.atac is not None

    manual_sum_rnaseq = (
        self.output1.rna_seq.values + self.output2.rna_seq.values
    )
    np.testing.assert_array_equal(output_sum.rna_seq.values, manual_sum_rnaseq)

    manual_sum_atac = self.output1.atac.values + self.output2.atac.values
    np.testing.assert_array_equal(output_sum.atac.values, manual_sum_atac)

    # output3 has None for rna_seq. Where None is passed, just return None
    # rather than trying to do arithmetic.
    output_sum = self.output1 + self.output3
    self.assertIsNone(output_sum.rna_seq)
    self.assertIsNotNone(output_sum.atac)

    output_sum = self.output3 + self.output1
    self.assertIsNone(output_sum.rna_seq)
    self.assertIsNotNone(output_sum.atac)

  def test_output_metadata_concatenate(self):
    output_metadata = dna_output.OutputMetadata(
        atac=track_data.TrackMetadata(
            {'name': [f'track_{i}' for i in range(32)], 'strand': ['.'] * 32}
        ),
        dnase=track_data.TrackMetadata(
            {'name': [f'track_{i}' for i in range(10)], 'strand': ['.'] * 10}
        ),
    )
    df = output_metadata.concatenate()
    self.assertLen(df, 42)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module containing interval scorer dataclasses for interval scoring."""


import dataclasses
import enum
from typing import TypeVar

from alphagenome.models import dna_output
from alphagenome.protos import dna_model_pb2
import immutabledict


class IntervalAggregationType(enum.Enum):
  """Enum indicating the type of interval scorer aggregation.

  Attributes:
    MEAN: Mean across positions.
    SUM: Sum across positions.

  Methods:
    to_proto: Converts the aggregation type to its corresponding proto enum.
  """

  MEAN = dna_model_pb2.IntervalAggregationType.INTERVAL_AGGREGATION_TYPE_MEAN
  SUM = dna_model_pb2.IntervalAggregationType.INTERVAL_AGGREGATION_TYPE_SUM

  def to_proto(self) -> dna_model_pb2.IntervalAggregationType:
    return self.value

  def __repr__(self) -> str:
    return self.name


class BaseIntervalScorer(enum.Enum):
  """Enum indicating the type of interval scoring.

  Attributes:
    GENE_MASK: Gene-mask scoring (e.g., aggregation of predictions within genes)
  """

  GENE_MASK = enum.auto()


SUPPORTED_OUTPUT_TYPES = immutabledict.immutabledict({
    BaseIntervalScorer.GENE_MASK: [
        dna_output.OutputType.ATAC,
        dna_output.OutputType.CAGE,
        dna_output.OutputType.CHIP_HISTONE,
        dna_output.OutputType.CHIP_TF,
        dna_output.OutputType.DNASE,
        dna_output.OutputType.RNA_SEQ,
        dna_output.OutputType.SPLICE_SITES,
        dna_output.OutputType.SPLICE_SITE_USAGE,
    ],
})

SUPPORTED_WIDTHS = immutabledict.immutabledict({
    BaseIntervalScorer.GENE_MASK: [501, 2001, 10_001, 100_001, 200_001],
})


@dataclasses.dataclass(frozen=True)
class GeneMaskScorer:
  """Interval scorer for gene-mask scoring.

  Attributes:
    requested_output: The requested output type (e.g. ATAC, DNASE, etc.)
    width: The width of the target interval to include in the aggregation.
    aggregation_type: The type of aggregation to perform.
    base_interval_scorer: The base interval scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.

  Raises:
    ValueError: If the requested output is not supported.
  """

  requested_output: dna_output.OutputType
  width: int
  aggregation_type: IntervalAggregationType

  @property
  def base_interval_scorer(self) -> BaseIntervalScorer:
    return BaseIntervalScorer.GENE_MASK

  @property
  def name(self) -> str:
    return str(self)

  def __post_init__(self):
    if (
        self.requested_output
        not in SUPPORTED_OUTPUT_TYPES[self.base_interval_scorer]
    ):
      raise ValueError(
          f'Unsupported requested output: {self.requested_output}. Supported'
          f' output types: {SUPPORTED_OUTPUT_TYPES[self.base_interval_scorer]}'
      )
    if self.width not in SUPPORTED_WIDTHS[self.base_interval_scorer]:
      raise ValueError(
          f'Unsupported width: {self.width}. Supported widths:'
          f' {SUPPORTED_WIDTHS[self.base_interval_scorer]}'
      )

  def to_proto(self) -> dna_model_pb2.IntervalScorer:
    return dna_model_pb2.IntervalScorer(
        gene_mask=dna_model_pb2.GeneMaskIntervalScorer(
            requested_output=self.requested_output.to_proto(),
            width=self.width,
            aggregation_type=self.aggregation_type.to_proto(),
        )
    )


# TypeVar for all interval scorer types.
IntervalScorerTypes = TypeVar(
    'IntervalScorerTypes',
    bound=GeneMaskScorer,
)

# A dict of interval scorers, with our recommended settings for a wide range
# of different use cases and settings.
RECOMMENDED_INTERVAL_SCORERS = {
    'RNA_SEQ': GeneMaskScorer(
        requested_output=dna_output.OutputType.RNA_SEQ,
        width=200_001,
        aggregation_type=IntervalAggregationType.MEAN,
    ),
}
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.models import dna_output
from alphagenome.models import interval_scorers

from alphagenome.protos import dna_model_pb2


class IntervalScorersTest(parameterized.TestCase):

  def test_aggregation_type_to_proto(self):
    expected = [
        dna_model_pb2.IntervalAggregationType.INTERVAL_AGGREGATION_TYPE_MEAN,
        dna_model_pb2.IntervalAggregationType.INTERVAL_AGGREGATION_TYPE_SUM,
    ]

    for interval_scorer_aggregation_type, expected_proto in zip(
        interval_scorers.IntervalAggregationType, expected, strict=True
    ):
      self.assertEqual(
          interval_scorer_aggregation_type.to_proto(), expected_proto
      )

  def test_interval_scorers_to_proto(self):
    aggregation_type = (
        dna_model_pb2.IntervalAggregationType.INTERVAL_AGGREGATION_TYPE_MEAN
    )
    expected = [
        dna_model_pb2.IntervalScorer(
            gene_mask=dna_model_pb2.GeneMaskIntervalScorer(
                requested_output=dna_model_pb2.OUTPUT_TYPE_RNA_SEQ,
                width=10_001,
                aggregation_type=aggregation_type,
            )
        ),
    ]
    scorers = [
        interval_scorers.GeneMaskScorer(
            requested_output=dna_output.OutputType.RNA_SEQ,
            width=10_001,
            aggregation_type=interval_scorers.IntervalAggregationType.MEAN,
        ),
    ]
    for interval_scorer, expected_proto in zip(scorers, expected):
      self.assertEqual(interval_scorer.to_proto(), expected_proto)

  def test_unsupported_output_type_raises_error(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported requested output'):
      _ = interval_scorers.GeneMaskScorer(
          requested_output=dna_output.OutputType.CONTACT_MAPS,
          width=10_001,
          aggregation_type=interval_scorers.IntervalAggregationType.MEAN,
      )

  def test_unsupported_width_raises_error(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported width'):
      _ = interval_scorers.GeneMaskScorer(
          requested_output=dna_output.OutputType.RNA_SEQ,
          width=1234,
          aggregation_type=interval_scorers.IntervalAggregationType.MEAN,
      )


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module containing variant scorer dataclasses for variant scoring."""


from collections.abc import Sequence
import dataclasses
import enum
import itertools
from typing import TypeVar

from alphagenome.models import dna_output
from alphagenome.protos import dna_model_pb2
import anndata
import immutabledict
import pandas as pd


class AggregationType(enum.Enum):
  """Enum indicating the type of variant scorer aggregation.

  Attributes:
    DIFF_MEAN: Difference of means, i.e., mean(`ALT`) - mean(`REF`).
    DIFF_SUM: Difference of sums, i.e., sum(`ALT`) - sum(`REF`).
    DIFF_SUM_LOG2: Log scales predictions, then takes the sum and then the
      difference, i.e., sum(log2(`ALT`)) - sum(log2(`REF`)).
    DIFF_LOG2_SUM: Takes the sum of predictions, applies a log transform, then
      takes the difference between predictions, i.e., log2(sum(`ALT`)) -
      log2(sum(`REF`)).
    L2_DIFF: Takes the difference of `ALT` and `REF` predictions, then computes
      the L2 norm, i.e., l2_norm(`ALT` - `REF`).
    L2_DIFF_LOG1P: Log scales the predictions + 1, takes the difference of `ALT`
      and `REF` predictions, then computes the L2 norm, i.e.,
      l2_norm(log1p(`ALT`) - log1p(`REF`)).
    ACTIVE_MEAN: Maximum of means, i.e., max(mean(`ALT`), mean(`REF`)).
    ACTIVE_SUM: Maximum of sums, i.e., max(sum(`ALT), sum(`REF`)).

  Methods:
    to_proto: Converts the aggregation type to its corresponding proto enum.
  """

  DIFF_MEAN = dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_MEAN
  DIFF_SUM = dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_SUM
  DIFF_SUM_LOG2 = dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_SUM_LOG2
  DIFF_LOG2_SUM = dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_LOG2_SUM
  L2_DIFF = dna_model_pb2.AggregationType.AGGREGATION_TYPE_L2_DIFF
  L2_DIFF_LOG1P = dna_model_pb2.AggregationType.AGGREGATION_TYPE_L2_DIFF_LOG1P
  ACTIVE_MEAN = dna_model_pb2.AggregationType.AGGREGATION_TYPE_ACTIVE_MEAN
  ACTIVE_SUM = dna_model_pb2.AggregationType.AGGREGATION_TYPE_ACTIVE_SUM

  def to_proto(self) -> dna_model_pb2.AggregationType:
    return self.value

  def __repr__(self) -> str:
    return self.name


class BaseVariantScorer(enum.Enum):
  """Enum indicating the type of variant scoring.

  Attributes:
    CENTER_MASK: Center mask scorer.
    CONTACT_MAP: Contact map scorer, a center mask scorer that handles 2D
      tensors.
    GENE_MASK_LFC: Gene-mask scoring based on log fold change.
    GENE_MASK_ACTIVE: Gene-mask scoring based on active allele.
    GENE_MASK_SPLICING: Gene-mask scoring for splicing.
    PA_QTL: Polyadenylation QTL scoring.
    SPLICE_JUNCTION: Splice junction scoring.
  """

  CENTER_MASK = enum.auto()
  CONTACT_MAP = enum.auto()
  GENE_MASK_LFC = enum.auto()
  GENE_MASK_ACTIVE = enum.auto()
  GENE_MASK_SPLICING = enum.auto()
  PA_QTL = enum.auto()
  SPLICE_JUNCTION = enum.auto()


SUPPORTED_ORGANISMS = immutabledict.immutabledict({
    BaseVariantScorer.CENTER_MASK: dna_model_pb2.Organism.values(),
    BaseVariantScorer.CONTACT_MAP: dna_model_pb2.Organism.values(),
    BaseVariantScorer.GENE_MASK_LFC: dna_model_pb2.Organism.values(),
    BaseVariantScorer.GENE_MASK_ACTIVE: dna_model_pb2.Organism.values(),
    BaseVariantScorer.GENE_MASK_SPLICING: dna_model_pb2.Organism.values(),
    BaseVariantScorer.PA_QTL: [dna_model_pb2.Organism.ORGANISM_HOMO_SAPIENS],
    BaseVariantScorer.SPLICE_JUNCTION: dna_model_pb2.Organism.values(),
})

SUPPORTED_OUTPUT_TYPES = immutabledict.immutabledict({
    BaseVariantScorer.CENTER_MASK: [
        dna_output.OutputType.ATAC,
        dna_output.OutputType.CAGE,
        dna_output.OutputType.DNASE,
        dna_output.OutputType.PROCAP,
        dna_output.OutputType.RNA_SEQ,
        dna_output.OutputType.CHIP_HISTONE,
        dna_output.OutputType.CHIP_TF,
        dna_output.OutputType.SPLICE_SITES,
        dna_output.OutputType.SPLICE_SITE_USAGE,
    ],
    BaseVariantScorer.CONTACT_MAP: [dna_output.OutputType.CONTACT_MAPS],
    BaseVariantScorer.GENE_MASK_LFC: [
        dna_output.OutputType.ATAC,
        dna_output.OutputType.CAGE,
        dna_output.OutputType.DNASE,
        dna_output.OutputType.PROCAP,
        dna_output.OutputType.RNA_SEQ,
        dna_output.OutputType.SPLICE_SITES,
        dna_output.OutputType.SPLICE_SITE_USAGE,
    ],
    BaseVariantScorer.GENE_MASK_ACTIVE: [
        dna_output.OutputType.ATAC,
        dna_output.OutputType.CAGE,
        dna_output.OutputType.DNASE,
        dna_output.OutputType.PROCAP,
        dna_output.OutputType.RNA_SEQ,
        dna_output.OutputType.SPLICE_SITES,
        dna_output.OutputType.SPLICE_SITE_USAGE,
    ],
    BaseVariantScorer.GENE_MASK_SPLICING: [
        dna_output.OutputType.SPLICE_SITES,
        dna_output.OutputType.SPLICE_SITE_USAGE,
    ],
})

SUPPORTED_WIDTHS = immutabledict.immutabledict({
    BaseVariantScorer.CENTER_MASK: [501, 2001, 10_001, 100_001, 200_001],
    BaseVariantScorer.GENE_MASK_SPLICING: [101, 1_001, 10_001, None],
})

SUPPORTED_AGGREGATIONS = immutabledict.immutabledict({
    BaseVariantScorer.CENTER_MASK: [
        AggregationType.DIFF_MEAN,
        AggregationType.DIFF_SUM,
        AggregationType.DIFF_SUM_LOG2,
        AggregationType.DIFF_LOG2_SUM,
        AggregationType.L2_DIFF,
        AggregationType.L2_DIFF_LOG1P,
        AggregationType.ACTIVE_MEAN,
        AggregationType.ACTIVE_SUM,
    ],
})


@dataclasses.dataclass(frozen=True)
class CenterMaskScorer:
  """Variant scorer for center mask scorers.

  Variant scorer that aggregates ALT and REF values using a spatial mask
  centered around the variant before computing the difference. This scorer
  aggregates over the spatial axis and returns one score per output track.

  Attributes:
    requested_output: The requested output type (e.g., ATAC, DNASE, etc.)
    width: The width of the mask around the variant.
    aggregation_type: The aggregation type.
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.

  Raises:
    ValueError: If the requested output, width, or aggregation type is not
      supported.
  """

  requested_output: dna_output.OutputType
  width: int
  aggregation_type: AggregationType

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.CENTER_MASK

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    # The 'active' scorers track the maximum of the ALT and REF, and are
    # non-directional. All other scorers track ALT - REF, with L2_DIFF
    # nondirectional and the remaining directional.
    return self.aggregation_type in [
        AggregationType.DIFF_MEAN,
        AggregationType.DIFF_SUM,
        AggregationType.DIFF_SUM_LOG2,
        AggregationType.DIFF_LOG2_SUM,
    ]

  def __post_init__(self):
    if (
        self.requested_output
        not in SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]
    ):
      raise ValueError(
          f'Unsupported requested output: {self.requested_output}. Supported'
          f' output types: {SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]}'
      )
    if self.width not in SUPPORTED_WIDTHS[self.base_variant_scorer]:
      raise ValueError(
          f'Unsupported width: {self.width}. Supported widths:'
          f' {SUPPORTED_WIDTHS[self.base_variant_scorer]}'
      )
    if (
        self.aggregation_type
        not in SUPPORTED_AGGREGATIONS[self.base_variant_scorer]
    ):
      raise ValueError(
          f'Unsupported aggregation type: {self.aggregation_type}. Supported'
          ' aggregation types:'
          f' {SUPPORTED_AGGREGATIONS[self.base_variant_scorer]}'
      )

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        center_mask=dna_model_pb2.CenterMaskScorer(
            requested_output=self.requested_output.to_proto(),
            width=self.width,
            aggregation_type=self.aggregation_type.to_proto(),
        )
    )


@dataclasses.dataclass(frozen=True)
class ContactMapScorer:
  """Variant scorer for contact map scorers.

  Variant scorer that quantifies local contact disruption between ALT and REF
  alleles. Uses a 1MB window centered around the variant to calculate the
  mean absolute difference of contact frequencies, for all interactions
  involving the variant-containing bin.

  Attributes:
    requested_output: The requested output type (e.g., CONTACT_MAPS).
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.
  """

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.CONTACT_MAP

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return False

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        contact_map=dna_model_pb2.ContactMapScorer()
    )

  @property
  def requested_output(self) -> dna_output.OutputType:
    return dna_output.OutputType.CONTACT_MAPS


@dataclasses.dataclass(frozen=True)
class GeneMaskLFCScorer:
  """Variant scorer for gene-mask log fold change scoring.

  Variant scorer that quantifies impact on overall gene transcript abundance.
  Calculates the log fold change of gene expression level between ALT and REF
  alleles using a gene exon mask.

  Attributes:
    requested_output: The requested output type (e.g. ATAC, DNASE, etc.)
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.

  Raises:
    ValueError: If the requested output is not supported.
  """

  requested_output: dna_output.OutputType

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.GENE_MASK_LFC

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return True

  def __post_init__(self):
    if (
        self.requested_output
        not in SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]
    ):
      raise ValueError(
          f'Unsupported requested output: {self.requested_output}. Supported'
          f' output types: {SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]}'
      )

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        gene_mask=dna_model_pb2.GeneMaskLFCScorer(
            requested_output=self.requested_output.to_proto(),
        )
    )


@dataclasses.dataclass(frozen=True)
class GeneMaskActiveScorer:
  """Variant scorer for gene-mask active allele scoring.

  Variant scorer that captures absolute activity level associated with one of
  the alleles, rather than quantifying the difference between the ALT and REF.
  Active allele gene scores are calculated by taking the maximum of the
  aggregated ALT and REF signals across exons for a gene of interest.

  Attributes:
    requested_output: The requested output type (e.g. ATAC, DNASE, etc.)
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.

  Raises:
    ValueError: If the requested output is not supported.
  """

  requested_output: dna_output.OutputType

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.GENE_MASK_ACTIVE

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return False

  def __post_init__(self):
    if (
        self.requested_output
        not in SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]
    ):
      raise ValueError(
          f'Unsupported requested output: {self.requested_output}. Supported'
          f' output types: {SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]}'
      )

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        gene_mask_active=dna_model_pb2.GeneMaskActiveScorer(
            requested_output=self.requested_output.to_proto(),
        )
    )


@dataclasses.dataclass(frozen=True)
class GeneMaskSplicingScorer:
  """Variant scorer for gene-mask scoring for splicing.

  Variant scorer that quantifies changes in class assignment probabilties
  (dna_output.OutputType.SPLICE_SITES) or changes in the usage of splice sites
  (dna_output.OutputType.SPLICE_SITE_USAGE) between ALT and REF alleles using
  a gene exon mask.

  Attributes:
    requested_output: The requested output type (e.g. ATAC, DNASE, etc.)
    width: The width of the mask around the variant.
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.

  Raises:
    ValueError: If the requested output or width is not supported.
  """

  requested_output: dna_output.OutputType
  width: int | None

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.GENE_MASK_SPLICING

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return False

  def __post_init__(self):
    if (
        self.requested_output
        not in SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]
    ):
      raise ValueError(
          f'Unsupported requested output: {self.requested_output}. Supported'
          f' output types: {SUPPORTED_OUTPUT_TYPES[self.base_variant_scorer]}'
      )
    if self.width not in SUPPORTED_WIDTHS[self.base_variant_scorer]:
      raise ValueError(
          f'Unsupported width: {self.width}. Supported widths:'
          f' {SUPPORTED_WIDTHS[self.base_variant_scorer]}'
      )

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        gene_mask_splicing=dna_model_pb2.GeneMaskSplicingScorer(
            requested_output=self.requested_output.to_proto(),
            width=self.width,
        )
    )


@dataclasses.dataclass(frozen=True)
class PolyadenylationScorer:
  """Variant scorer for polyadenylation QTLs (paQTLs).

  Variant scorer for polyadenylation quantitative trait loci (paQTLs) to capture
  a variant's impact on RNA isoform production.

  The scoring approach quantifies the maximum log fold change in expression
  between the set of proximal polyadenylation sites (PAS)s vs. the set of
  distal PASs, where the sets of proximal and distal PASs are the PASs upstream
  or downstream of any given 3' cleavage site respectively.

  Attributes:
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.
  """

  @property
  def requested_output(self) -> dna_output.OutputType:
    """Returns the scorer's underlying output type."""
    return dna_output.OutputType.RNA_SEQ

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.PA_QTL

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return False

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        pa_qtl=dna_model_pb2.PolyadenylationScorer()
    )


@dataclasses.dataclass(frozen=True)
class SpliceJunctionScorer:
  """Variant scorer for splice junction scoring.

  Attributes:
    base_variant_scorer: The base variant scorer.
    name: The name of the scorer (a composite of the above attributes that
      uniquely identifies a scorer combination).
    is_signed: Whether this variant scorer is directional (such that scores may
      be negative or positive) or non-directional (scores are always positive).

  Methods:
    to_proto: Converts the scorer to its corresponding proto message.
  """

  @property
  def requested_output(self) -> dna_output.OutputType:
    """Returns the scorer's underlying output type."""
    return dna_output.OutputType.SPLICE_JUNCTIONS

  @property
  def base_variant_scorer(self) -> BaseVariantScorer:
    return BaseVariantScorer.SPLICE_JUNCTION

  @property
  def name(self) -> str:
    return str(self)

  @property
  def is_signed(self) -> bool:
    return False

  def to_proto(self) -> dna_model_pb2.VariantScorer:
    return dna_model_pb2.VariantScorer(
        splice_junction=dna_model_pb2.SpliceJunctionScorer()
    )


# TypeVar for all variant scorer types.
VariantScorerTypes = TypeVar(
    'VariantScorerTypes',
    CenterMaskScorer,
    ContactMapScorer,
    GeneMaskLFCScorer,
    GeneMaskActiveScorer,
    GeneMaskSplicingScorer,
    PolyadenylationScorer,
    SpliceJunctionScorer,
)

# A dict of variant scorers, with our recommended settings for a wide range
# of different use cases and settings.
RECOMMENDED_VARIANT_SCORERS = immutabledict.immutabledict({
    'ATAC': CenterMaskScorer(
        requested_output=dna_output.OutputType.ATAC,
        width=501,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    'CONTACT_MAPS': ContactMapScorer(),
    'DNASE': CenterMaskScorer(
        requested_output=dna_output.OutputType.DNASE,
        width=501,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    'CHIP_TF': CenterMaskScorer(
        requested_output=dna_output.OutputType.CHIP_TF,
        width=501,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    'CHIP_HISTONE': CenterMaskScorer(
        requested_output=dna_output.OutputType.CHIP_HISTONE,
        width=2001,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    'CAGE': CenterMaskScorer(
        requested_output=dna_output.OutputType.CAGE,
        width=501,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    'PROCAP': CenterMaskScorer(
        requested_output=dna_output.OutputType.PROCAP,
        width=501,
        aggregation_type=AggregationType.DIFF_LOG2_SUM,
    ),
    # Expression log fold change.
    'RNA_SEQ': GeneMaskLFCScorer(
        requested_output=dna_output.OutputType.RNA_SEQ
    ),
    'RNA_SEQ_ACTIVE': GeneMaskActiveScorer(
        requested_output=dna_output.OutputType.RNA_SEQ
    ),
    'SPLICE_SITES': GeneMaskSplicingScorer(
        requested_output=dna_output.OutputType.SPLICE_SITES,
        width=None,
    ),
    'SPLICE_SITE_USAGE': GeneMaskSplicingScorer(
        requested_output=dna_output.OutputType.SPLICE_SITE_USAGE,
        width=None,
    ),
    'SPLICE_JUNCTIONS': SpliceJunctionScorer(),
    'POLYADENYLATION': PolyadenylationScorer(),
    'ATAC_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.ATAC,
        width=501,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
    'DNASE_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.DNASE,
        width=501,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
    'CHIP_TF_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.CHIP_TF,
        width=501,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
    'CHIP_HISTONE_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.CHIP_HISTONE,
        width=2001,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
    'CAGE_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.CAGE,
        width=501,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
    'PROCAP_ACTIVE': CenterMaskScorer(
        requested_output=dna_output.OutputType.PROCAP,
        width=501,
        aggregation_type=AggregationType.ACTIVE_SUM,
    ),
})


def get_recommended_scorers(
    organism: dna_model_pb2.Organism,
) -> list[VariantScorerTypes]:
  """Returns the recommended variant scorers for a given organism."""
  return [
      scorer
      for scorer in RECOMMENDED_VARIANT_SCORERS.values()
      if organism in SUPPORTED_ORGANISMS[scorer.base_variant_scorer]
  ]


def tidy_anndata(
    adata: anndata.AnnData,
    match_gene_strand: bool = True,
    include_extended_metadata: bool = True,
) -> pd.DataFrame:
  """Formats an :class:`~anndata.AnnData` score as a tidy DataFrame.

  This function converts the score output from an AnnData object into a
  long-format pandas DataFrame, where each row represents:

    - For non-gene-centric variant scorers: Score for a variant-track pair.
    - For non-gene-centric interval scorers: Score for an interval-track pair.
    - For gene-centric variant/interval scoring: Score for a
      variant/interval-gene-track combination.

  Args:
    adata: An AnnData object containing scores.
    match_gene_strand: If True (and using gene-centric scoring), rows with
      mismatched gene and track strands are removed.
    include_extended_metadata: If True, includes additional columns derived from
      metadata specific to the output type, such as biosample name and type,
      gtex tissue, transcription factor, and histone mark, if available. If
      False, only includes minimal metadata columns required to unique identify
      a track withing a given output type: track_name and track_strand.

  Returns:
    A pandas DataFrame with one score per row. The DataFrame includes
    columns for variant ID (if applicable), scored interval, gene information
    (if applicable), output type, variant/interval scorer, track name,
    ontology term, assay type, track strand, and raw score. Additional metadata
    such as biosample name and type, gtex tissue are also returned (where
    available). See :func:`full_path_to.tidy_scores` for more details on the
    returned columns.

  Raises:
    ValueError: If the input is not an AnnData object.
  """
  if not isinstance(adata, anndata.AnnData):
    raise ValueError('Invalid input type. Must be an AnnData object.')

  # Columns to include from the gene metadata. If the column did not
  # exist in the original metadata (or if the scores do not have a concept
  # of a gene), a column of all Nones is added.
  gene_columns = [
      'gene_id',
      'gene_name',
      'gene_type',
      'gene_strand',
      'junction_Start',
      'junction_End',
  ]
  if 'gene_id' in adata.obs and 'strand' in adata.obs:
    # Scores are for a gene-based scorer.
    obs = adata.obs.rename({'strand': 'gene_strand'}, axis=1)
    obs['gene_id'] = obs['gene_id'].str.split('.', expand=True)[0]  # Depatch.
    for col in gene_columns:
      if col not in obs:
        obs[col] = None
  elif adata.X.shape[0] == 0:
    # Scores are empty, so we return an empty dataframe.
    return pd.DataFrame()
  elif adata.X.shape[0] == 1 and adata.obs.empty:
    # Scores are for a non-gene-based scorer.
    obs = pd.DataFrame([[None] * len(gene_columns)], columns=gene_columns)
  else:
    raise ValueError('Scores contain gene metadata but no gene_id/strand.')

  # Columns to include from the track metadata. Only added if the column
  # appears in the original metadata.
  var = adata.var.rename(
      {'strand': 'track_strand', 'name': 'track_name'}, axis=1
  )
  track_columns = ['track_name', 'track_strand']
  if include_extended_metadata:
    extended_metadata_columns = [
        'Assay title',
        'ontology_curie',
        'biosample_name',
        'biosample_type',
        'gtex_tissue',
        'transcription_factor',
        'histone_mark',
    ]
    track_columns.extend([c for c in extended_metadata_columns if c in var])

  # Construct score dataframe.
  df = pd.merge(var, obs, how='cross')
  df['scored_interval'] = adata.uns['interval']

  # Add id and scorer information depending on the type of score.
  if 'variant_scorer' in adata.uns:
    df['variant_id'] = adata.uns['variant']
    df['output_type'] = adata.uns['variant_scorer'].requested_output.name
    df['variant_scorer'] = str(adata.uns['variant_scorer'])
    id_columns = ['variant_id', 'scored_interval']
    scorer_columns = ['output_type', 'variant_scorer']
  elif 'interval_scorer' in adata.uns:
    df['output_type'] = adata.uns['interval_scorer'].requested_output.name
    df['interval_scorer'] = str(adata.uns['interval_scorer'])
    id_columns = ['scored_interval']
    scorer_columns = ['output_type', 'interval_scorer']
  else:
    raise ValueError(
        'Invalid scores, expected either variant_scorer or interval_scorer.'
    )

  # Formatting final touches.
  df = df.loc[:, id_columns + gene_columns + scorer_columns + track_columns]
  df['raw_score'] = adata.X.T.reshape((-1,))
  if 'quantiles' in adata.layers:
    df['quantile_score'] = adata.layers['quantiles'].T.reshape((-1,))

  # Remove entries where DNA strands are mismatched. Note that we still retain
  # all tracks that have strand '.' which indicates the data is unstranded.
  if match_gene_strand:
    mismatched_strands = (df['gene_strand'] == '+') & (
        df['track_strand'] == '-'
    ) | (df['gene_strand'] == '-') & (df['track_strand'] == '+')
    df = df[~mismatched_strands].reset_index(drop=True)
  return df.reset_index(drop=True)


def tidy_scores(
    scores: Sequence[anndata.AnnData] | Sequence[Sequence[anndata.AnnData]],
    match_gene_strand: bool = True,
    include_extended_metadata: bool = True,
) -> pd.DataFrame | None:
  """Formats scores into a tidy (long) pandas DataFrame.

  This function reformats variant scores into a more readable DataFrame with one
  score per row. This function supports both scores generated from variant
  scorers (e.g., the output of `score_variant` or `score_variants`) or interval
  scorers (e.g., the output of `score_interval` or `score_intervals`).

  It handles both variant/interval-centric scoring (producing one score row per
  variant/interval-track pair) and gene-centric scoring (one score row per
  variant/interval-gene-track combination).

  The function accepts these score input types:

  - A sequence of AnnData objects (e.g., output of `score_variant` with one or
    more scorers).
  - A nested sequence of AnnData objects (e.g., output of `score_variants`
    with multiple variants).

  Scores from multiple scorers or multiple variants/intervals are concatenated
  together into a single pandas DataFrame, containing the union of all
  applicable columns across scorers.

  Args:
    scores: Scoring output as either a sequence of AnnData objects, or a nested
      sequence of AnnData objects (for example, the outputs of `score_variant`
      and `score_variants`, respectively).
    match_gene_strand: If True (and using gene-centric scoring), rows with
      mismatched gene and track strands are removed.
    include_extended_metadata: Argument passed to `tidy_anndata` to include
      additional metadata columns where available.

  Returns:
    pd.DataFrame with columns:

      - variant_id (when applicable): Variant of interest (e.g.
        chr22:36201698:A>C).
      - scored_interval: Genomic interval scored (e.g. chr22:36100000-36300000).
      - gene_id: ENSEMBL gene identifier without version number.
        (e.g. ENSG00000100342), or None if not applicable.
      - gene_name: HGNC gene symbol (e.g. APOL1), or None if not applicable.
      - gene_type: Gene biotype (e.g. protein_coding, lncRNA), or None if not
        applicable.
      - gene_strand: Strand of the gene ('+', '-', '.'), or None if not
        applicable.
      - output_type: Type of the output from the model (e.g. RNA_SEQ, DNASE).
      - interval_scorer (when applicable): Name of the interval scorer used.
      - variant_scorer (when applicable): Name of the variant scorer used.
      - track_name: Name of the output track (e.g. UBERON:0036149 total
        RNA-seq).
      - track_strand: Strand of the track ('+', '-', or '.').
      - ontology_curie: Ontology term for the cell type or tissue of the track
        (e.g. UBERON:0036149), or NaN if not applicable.
      - gtex_tissue: Name of the gtex tissue (e.g. Liver), or NaN if not
        applicable.
      - Assay title: Subtype of the assay (e.g., total RNA-seq), or NaN if not
        applicable.
      - biosample_name: Name of the biosample (e.g. liver), or NaN if not
        applicable.
      - biosample_type: Type of biosample (e.g. 'tissue' or 'primary cell'), or
        NaN if not applicable.
      - transcription_factor: Name of the transcription factor (e.g. 'CTCF'), or
        NaN if not applicable.
      - histone_mark: Name of the histological mark (e.g. 'H3K4ME3'), or NaN if
        not applicable.
      - raw_score: Raw variant score.
      - quantile_score (when applicable): Quantile score.

  Raises:
    ValueError: If the input is not a valid type (sequence of AnnData or nested
      sequence of AnnDatas).
  """
  if isinstance(scores, Sequence):
    tidied_anndata = [
        tidy_anndata(adata, match_gene_strand, include_extended_metadata)
        for adata in itertools.chain.from_iterable(scores)
    ]
    if not tidied_anndata:
      return None

    concatenated_df = pd.concat(tidied_anndata, axis=0, ignore_index=True)
    # Put the raw_score (and quantile_score when applicable) columns last.
    last_columns = ['raw_score']
    if 'quantile_score' in concatenated_df.columns:
      last_columns.append('quantile_score')
    return concatenated_df[
        [col for col in concatenated_df.columns if col not in last_columns]
        + last_columns
    ]
  else:
    raise ValueError(
        'Invalid input type. Must be sequence of AnnDatas or nested sequence of'
        ' AnnDatas.'
    )
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.models import dna_output
from alphagenome.models import interval_scorers
from alphagenome.models import variant_scorers
from alphagenome.protos import dna_model_pb2
import anndata
import numpy as np
import pandas as pd


class VariantScorersTest(parameterized.TestCase):

  def test_aggregation_type_to_proto(self):
    expected = [
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_MEAN,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_SUM,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_SUM_LOG2,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_LOG2_SUM,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_L2_DIFF,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_L2_DIFF_LOG1P,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_ACTIVE_MEAN,
        dna_model_pb2.AggregationType.AGGREGATION_TYPE_ACTIVE_SUM,
    ]

    for variant_scorer_aggregation_type, expected_proto in zip(
        variant_scorers.AggregationType, expected, strict=True
    ):
      self.assertEqual(
          variant_scorer_aggregation_type.to_proto(), expected_proto
      )

  def test_variant_scorers_to_proto(self):
    expected = [
        dna_model_pb2.VariantScorer(
            center_mask=dna_model_pb2.CenterMaskScorer(
                width=10_001,
                aggregation_type=(
                    dna_model_pb2.AggregationType.AGGREGATION_TYPE_DIFF_MEAN
                ),
                requested_output=dna_model_pb2.OUTPUT_TYPE_RNA_SEQ,
            )
        ),
        dna_model_pb2.VariantScorer(
            center_mask=dna_model_pb2.CenterMaskScorer(
                width=10_001,
                aggregation_type=(
                    dna_model_pb2.AggregationType.AGGREGATION_TYPE_ACTIVE_MEAN
                ),
                requested_output=dna_model_pb2.OUTPUT_TYPE_PROCAP,
            )
        ),
        dna_model_pb2.VariantScorer(
            gene_mask=dna_model_pb2.GeneMaskLFCScorer(
                requested_output=dna_model_pb2.OUTPUT_TYPE_RNA_SEQ,
            )
        ),
        dna_model_pb2.VariantScorer(
            gene_mask_splicing=dna_model_pb2.GeneMaskSplicingScorer(
                width=10_001,
                requested_output=dna_model_pb2.OUTPUT_TYPE_SPLICE_SITE_USAGE,
            )
        ),
        dna_model_pb2.VariantScorer(
            pa_qtl=dna_model_pb2.PolyadenylationScorer()
        ),
        dna_model_pb2.VariantScorer(
            splice_junction=dna_model_pb2.SpliceJunctionScorer()
        ),
    ]
    scorers = [
        variant_scorers.CenterMaskScorer(
            width=10_001,
            aggregation_type=(variant_scorers.AggregationType.DIFF_MEAN),
            requested_output=dna_output.OutputType.RNA_SEQ,
        ),
        variant_scorers.CenterMaskScorer(
            width=10_001,
            aggregation_type=(variant_scorers.AggregationType.ACTIVE_MEAN),
            requested_output=dna_output.OutputType.PROCAP,
        ),
        variant_scorers.GeneMaskLFCScorer(
            requested_output=dna_output.OutputType.RNA_SEQ,
        ),
        variant_scorers.GeneMaskSplicingScorer(
            width=10_001,
            requested_output=dna_output.OutputType.SPLICE_SITE_USAGE,
        ),
        variant_scorers.PolyadenylationScorer(),
        variant_scorers.SpliceJunctionScorer(),
    ]
    for variant_scorer, expected_proto in zip(scorers, expected):
      self.assertEqual(variant_scorer.to_proto(), expected_proto)

  def test_unsupported_output_type_raises_error(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported requested output'):
      _ = variant_scorers.CenterMaskScorer(
          width=10_001,
          aggregation_type=variant_scorers.AggregationType.DIFF_MEAN,
          requested_output=dna_output.OutputType.CONTACT_MAPS,
      )

  def test_unsupported_width_raises_error(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported width'):
      _ = variant_scorers.CenterMaskScorer(
          width=1,
          aggregation_type=variant_scorers.AggregationType.DIFF_MEAN,
          requested_output=dna_output.OutputType.RNA_SEQ,
      )


class TestTidyScores(absltest.TestCase):
  """Test tidying scores."""

  def setUp(self):
    """Set up test data."""
    super().setUp()

    # Possible scorers.
    self.gene_scorer = variant_scorers.GeneMaskLFCScorer(
        requested_output=dna_output.OutputType.RNA_SEQ,
    )
    self.center_mask_scorer = variant_scorers.CenterMaskScorer(
        width=10_001,
        aggregation_type=variant_scorers.AggregationType.DIFF_MEAN,
        requested_output=dna_output.OutputType.DNASE,
    )
    self.paqtl_scorer = variant_scorers.PolyadenylationScorer()
    self.junction_scorer = variant_scorers.SpliceJunctionScorer()
    self.splicing_scorer_ssu = variant_scorers.GeneMaskSplicingScorer(
        dna_output.OutputType.SPLICE_SITE_USAGE, width=101
    )
    self.splicing_scorer_ss = variant_scorers.GeneMaskSplicingScorer(
        dna_output.OutputType.SPLICE_SITES, width=101
    )
    self.gene_interval_scorer = interval_scorers.GeneMaskScorer(
        requested_output=dna_output.OutputType.RNA_SEQ,
        width=10_001,
        aggregation_type=interval_scorers.IntervalAggregationType.MEAN,
    )

    # Gene-centric scoring output.
    self.adata_gene_centric = anndata.AnnData(
        X=np.array([[1, 2], [3, 4], [5, 6]]),
        # 3 genes in vicinity of the variant.
        obs=pd.DataFrame({
            'gene_id': [
                'ENSG00000100342',
                'ENSG00000123456',
                'ENSG00000123457',
            ],
            'gene_name': ['GENE1', 'GENE2', 'GENE3'],
            'gene_type': ['protein_coding', 'lncRNA', 'protein_coding'],
            'strand': ['+', '-', '-'],
        }),
        # Two RNA_SEQ tracks.
        var=pd.DataFrame({
            'name': [
                'UBERON:0002107 total RNA-seq',
                'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
            ],
            'strand': ['+', '-'],
            'Assay title': ['total RNA-seq', 'polyA plus RNA-seq'],
            'ontology_curie': ['UBERON:0002107', 'UBERON:0006566'],
            'biosample_name': ['liver', 'left ventricle myocardium'],
            'biosample_type': ['tissue', 'tissue'],
            'gtex_tissue': ['Liver', 'Heart_Left_Ventricle'],
        }),
        uns={
            'variant': 'chr1:100:A>C',
            'interval': 'chr1:90-110',
            'variant_scorer': self.gene_scorer,
        },
        layers={
            'quantiles': np.array([[1, 0], [-1, 0], [1, -1]]),
        },
    )

    # Variant-centric scoring output.
    self.adata_variant_centric = anndata.AnnData(
        # 4 DNASE tracks.
        X=np.array([[5, 6, 7, 8]]),
        obs=pd.DataFrame(index=[0]),
        var=pd.DataFrame({
            'name': [
                'UBERON:0001 dnase',
                'UBERON:0002 dnase',
                'UBERON:0003 dnase',
                'UBERON:0004 dnase',
            ],
            'strand': ['-', '+', '-', '.'],
            'Assay title': ['DNase-seq'] * 4,
            'ontology_curie': [
                'UBERON:0001',
                'UBERON:0002',
                'UBERON:0003',
                'UBERON:0004',
            ],
            'biosample_name': [
                'T-cell',
                'endodermal cell',
                'natural killer cell',
                'CD4-positive, alpha-beta memory T cell',
            ],
            'biosample_type': [
                'primary_cell',
                'in_vitro_differentiated_cells',
                'primary_cell',
                'primary_cell',
            ],
        }),
        uns={
            'variant': 'chr2:200:G>T',
            'interval': 'chr2:190-210',
            'variant_scorer': self.center_mask_scorer,
        },
    )
    # PolyadenylationScorer RNA_SEQ scoring output. This output has the same
    # format as a gene-centric scoring output so it is not really a special
    # case.
    self.adata_paqtl = anndata.AnnData(
        X=np.array([
            [
                5,
                6,
                7,
            ],
            [8, 9, 10],
        ]),
        obs=pd.DataFrame({
            'gene_id': ['ENSG00000100342', 'ENSG00000123456'],
            'gene_name': ['GENE1', 'GENE2'],
            'gene_type': ['protein_coding', 'lncRNA'],
            'strand': ['+', '-'],
        }),
        var=pd.DataFrame({
            'name': [
                'CL:0000047 polyA plus RNA-seq',
                'CL:0000047 polyA plus RNA-seq',
                'UBERON:0018115 polyA plus RNA-seq',
            ],
            'strand': ['+', '-', '.'],
            'Assay title': [
                'polyA plus RNA-seq',
                'polyA plus RNA-seq',
                'polyA plus RNA-seq',
            ],
            'ontology_curie': [
                'CL:0000047',
                'CL:0000047',
                'UBERON:0018115',
            ],
            'biosample_name': [
                'neuronal stem cell',
                'neuronal stem cell',
                'left renal pelvis',
            ],
            'biosample_type': [
                'in_vitro_differentiated_cells',
                'in_vitro_differentiated_cells',
                'tissue',
            ],
            'gtex_tissue': ['', '', ''],
        }),
        uns={
            'variant': 'chr3:300:A>G',
            'interval': 'chr3:290-310',
            'variant_scorer': self.paqtl_scorer,
        },
    )
    # SpliceJunctionScorer SPLICE_JUNCTIONS scoring output.
    self.adata_junction = anndata.AnnData(
        X=np.array([
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ]),
        obs=pd.DataFrame({
            'gene_id': ['ENSG00000100342', 'ENSG00000123456'],
            'gene_name': ['GENE1', 'GENE2'],
            'gene_type': ['protein_coding', 'lncRNA'],
            'strand': ['+', '-'],
            'junction_Start': [0, 1],
            'junction_End': [1, 2],
        }),
        var=pd.DataFrame({
            'name': [
                'delta_psi5:Brain_Cerebellum',
                'delta_psi3:Brain_Cerebellum',
                'delta_counts:Brain_Cerebellum',
                'ref_counts:Brain_Cerebellum',
            ],
            'strand': ['.', '.', '.', '.'],
            'gtex_tissue': [
                'Brain_Cerebellum',
                'Brain_Cerebellum',
                'Brain_Cerebellum',
                'Brain_Cerebellum',
            ],
        }),
        uns={
            'variant': 'chr3:300:A>G',
            'interval': 'chr3:290-310',
            'variant_scorer': self.junction_scorer,
        },
    )
    # GeneMaskSplicingScorer SPLICE_SITE_USAGE scoring output.
    self.adata_splicing_ssu = anndata.AnnData(
        X=np.array([[1, 2], [3, 4]]),
        obs=pd.DataFrame({
            'gene_id': ['ENSG00000100342', 'ENSG00000123456'],
            'gene_name': ['GENE1', 'GENE2'],
            'gene_type': ['protein_coding', 'lncRNA'],
            'strand': ['+', '-'],
        }),
        var=pd.DataFrame({
            'name': [
                'usage_Brain_Cerebellum',
                'usage_Brain_Cerebellum',
            ],
            'strand': ['+', '-'],
            'ontology_curie': ['UBERON:0002037', 'UBERON:0002037'],
            'biosample_name': ['cerebellum', 'cerebellum'],
            'gtex_tissue': [
                'Brain_Cerebellum',
                'Brain_Cerebellum',
            ],
        }),
        uns={
            'variant': 'chr3:300:A>G',
            'interval': 'chr3:290-310',
            'variant_scorer': self.splicing_scorer_ssu,
        },
    )
    # GeneMaskSplicingScorer SPLICE_SITES scoring output.
    self.adata_splicing_ss = anndata.AnnData(
        X=np.array([[1, 2, 3, 4, 5]]),
        obs=pd.DataFrame({
            'gene_id': ['ENSG00000100342'],
            'gene_name': ['GENE1'],
            'gene_type': ['protein_coding'],
            'strand': ['+'],
        }),
        var=pd.DataFrame({
            # There are only ever these 4 tracks for this scorer.
            'name': [
                'donor',
                'acceptor',
                'donor',
                'acceptor',
                'other',
            ],
            'strand': ['+', '+', '-', '-', '.'],
        }),
        uns={
            'variant': 'chr3:300:A>G',
            'interval': 'chr3:290-310',
            'variant_scorer': self.splicing_scorer_ss,
        },
    )

    self.extended_metadata_columns = set([
        'Assay title',
        'ontology_curie',
        'biosample_name',
        'biosample_type',
        'gtex_tissue',
        'transcription_factor',
        'histone_mark',
    ])
    # Interval scoring output.
    self.adata_interval_centric = anndata.AnnData(
        X=np.array([[1, 2], [3, 4], [5, 6]]),
        # 3 genes in vicinity of the interval.
        obs=pd.DataFrame({
            'gene_id': [
                'ENSG00000100342',
                'ENSG00000123456',
                'ENSG00000123457',
            ],
            'gene_name': ['GENE1', 'GENE2', 'GENE3'],
            'gene_type': ['protein_coding', 'lncRNA', 'protein_coding'],
            'strand': ['+', '-', '-'],
        }),
        # Two RNA_SEQ tracks.
        var=pd.DataFrame({
            'name': [
                'UBERON:0002107 total RNA-seq',
                'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
            ],
            'strand': ['+', '-'],
            'Assay title': ['total RNA-seq', 'polyA plus RNA-seq'],
            'ontology_curie': ['UBERON:0002107', 'UBERON:0006566'],
            'biosample_name': ['liver', 'left ventricle myocardium'],
            'biosample_type': ['tissue', 'tissue'],
            'gtex_tissue': ['Liver', 'Heart_Left_Ventricle'],
        }),
        uns={
            'interval': 'chr1:90-110',
            'interval_scorer': self.gene_interval_scorer,
        },
    )

  def test_tidy_anndata_gene_centric(self):
    """Test tidying a single gene centric AnnData object."""
    df = variant_scorers.tidy_anndata(
        self.adata_gene_centric, match_gene_strand=False
    )
    self.assertLen(df, 6)  # 3 genes by 2 tracks.

    df = variant_scorers.tidy_anndata(self.adata_gene_centric)
    self.assertLen(df, 3)  # Removes mismatched strands.
    expected = pd.DataFrame({
        'variant_id': ['chr1:100:A>C', 'chr1:100:A>C', 'chr1:100:A>C'],
        'scored_interval': ['chr1:90-110', 'chr1:90-110', 'chr1:90-110'],
        'gene_id': ['ENSG00000100342', 'ENSG00000123456', 'ENSG00000123457'],
        'gene_name': ['GENE1', 'GENE2', 'GENE3'],
        'gene_type': ['protein_coding', 'lncRNA', 'protein_coding'],
        'gene_strand': ['+', '-', '-'],
        'junction_Start': [None] * 3,
        'junction_End': [None] * 3,
        'output_type': ['RNA_SEQ', 'RNA_SEQ', 'RNA_SEQ'],
        'variant_scorer': [str(self.gene_scorer)] * 3,
        'track_name': [
            'UBERON:0002107 total RNA-seq',
            'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
            'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
        ],
        'track_strand': ['+', '-', '-'],
        'Assay title': [
            'total RNA-seq',
            'polyA plus RNA-seq',
            'polyA plus RNA-seq',
        ],
        'ontology_curie': [
            'UBERON:0002107',
            'UBERON:0006566',
            'UBERON:0006566',
        ],
        'biosample_name': [
            'liver',
            'left ventricle myocardium',
            'left ventricle myocardium',
        ],
        'biosample_type': ['tissue', 'tissue', 'tissue'],
        'gtex_tissue': [
            'Liver',
            'Heart_Left_Ventricle',
            'Heart_Left_Ventricle',
        ],
        'raw_score': [1, 4, 6],
        'quantile_score': [1, 0, -1],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_gene_centric, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_anndata_variant_centric(self):
    """Test tidying a single center mask AnnData object."""
    df = variant_scorers.tidy_anndata(self.adata_variant_centric)
    self.assertLen(df, 4)  # 4 tracks.
    # Strand filtering has no effect on variant-centric scoring.
    df = variant_scorers.tidy_anndata(
        self.adata_variant_centric, match_gene_strand=False
    )
    self.assertLen(df, 4)

    expected = pd.DataFrame({
        'variant_id': [
            'chr2:200:G>T',
            'chr2:200:G>T',
            'chr2:200:G>T',
            'chr2:200:G>T',
        ],
        'scored_interval': [
            'chr2:190-210',
            'chr2:190-210',
            'chr2:190-210',
            'chr2:190-210',
        ],
        'gene_id': [None, None, None, None],
        'gene_name': [None, None, None, None],
        'gene_type': [None, None, None, None],
        'gene_strand': [None, None, None, None],
        'junction_Start': [None] * 4,
        'junction_End': [None] * 4,
        'output_type': ['DNASE', 'DNASE', 'DNASE', 'DNASE'],
        'variant_scorer': [str(self.center_mask_scorer)] * 4,
        'track_name': [
            'UBERON:0001 dnase',
            'UBERON:0002 dnase',
            'UBERON:0003 dnase',
            'UBERON:0004 dnase',
        ],
        'track_strand': ['-', '+', '-', '.'],
        'Assay title': ['DNase-seq', 'DNase-seq', 'DNase-seq', 'DNase-seq'],
        'ontology_curie': [
            'UBERON:0001',
            'UBERON:0002',
            'UBERON:0003',
            'UBERON:0004',
        ],
        'biosample_name': [
            'T-cell',
            'endodermal cell',
            'natural killer cell',
            'CD4-positive, alpha-beta memory T cell',
        ],
        'biosample_type': [
            'primary_cell',
            'in_vitro_differentiated_cells',
            'primary_cell',
            'primary_cell',
        ],
        'raw_score': [5, 6, 7, 8],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_variant_centric, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_anndata_paqtl(self):
    """Test tidying a single paQTL scoring output AnnData object."""
    df = variant_scorers.tidy_anndata(self.adata_paqtl)

    expected = pd.DataFrame({
        'variant_id': [
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
        ],
        'scored_interval': [
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
        ],
        'gene_id': [
            'ENSG00000100342',
            'ENSG00000123456',
            'ENSG00000100342',
            'ENSG00000123456',
        ],
        'gene_name': ['GENE1', 'GENE2', 'GENE1', 'GENE2'],
        'gene_type': ['protein_coding', 'lncRNA', 'protein_coding', 'lncRNA'],
        'gene_strand': ['+', '-', '+', '-'],
        'junction_Start': [None] * 4,
        'junction_End': [None] * 4,
        'output_type': ['RNA_SEQ', 'RNA_SEQ', 'RNA_SEQ', 'RNA_SEQ'],
        'variant_scorer': [str(self.paqtl_scorer)] * 4,
        'track_name': [
            'CL:0000047 polyA plus RNA-seq',
            'CL:0000047 polyA plus RNA-seq',
            'UBERON:0018115 polyA plus RNA-seq',
            'UBERON:0018115 polyA plus RNA-seq',
        ],
        'track_strand': ['+', '-', '.', '.'],
        'Assay title': [
            'polyA plus RNA-seq',
            'polyA plus RNA-seq',
            'polyA plus RNA-seq',
            'polyA plus RNA-seq',
        ],
        'ontology_curie': [
            'CL:0000047',
            'CL:0000047',
            'UBERON:0018115',
            'UBERON:0018115',
        ],
        'biosample_name': [
            'neuronal stem cell',
            'neuronal stem cell',
            'left renal pelvis',
            'left renal pelvis',
        ],
        'biosample_type': [
            'in_vitro_differentiated_cells',
            'in_vitro_differentiated_cells',
            'tissue',
            'tissue',
        ],
        'gtex_tissue': ['', '', '', ''],
        'raw_score': [5, 9, 7, 10],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_paqtl, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_anndata_interval_centric(self):
    """Test tidying a single gene centric interval scoring AnnData object."""
    df = variant_scorers.tidy_anndata(
        self.adata_interval_centric, match_gene_strand=False
    )
    self.assertLen(df, 6)  # 3 genes by 2 tracks.

    df = variant_scorers.tidy_anndata(self.adata_interval_centric)
    self.assertLen(df, 3)  # Removes mismatched strands.
    expected = pd.DataFrame({
        'scored_interval': ['chr1:90-110', 'chr1:90-110', 'chr1:90-110'],
        'gene_id': ['ENSG00000100342', 'ENSG00000123456', 'ENSG00000123457'],
        'gene_name': ['GENE1', 'GENE2', 'GENE3'],
        'gene_type': ['protein_coding', 'lncRNA', 'protein_coding'],
        'gene_strand': ['+', '-', '-'],
        'junction_Start': [None] * 3,
        'junction_End': [None] * 3,
        'output_type': ['RNA_SEQ', 'RNA_SEQ', 'RNA_SEQ'],
        'interval_scorer': [str(self.gene_interval_scorer)] * 3,
        'track_name': [
            'UBERON:0002107 total RNA-seq',
            'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
            'UBERON:0006566 gtex Heart_Left_Ventricle polyA plus RNA-seq',
        ],
        'track_strand': ['+', '-', '-'],
        'Assay title': [
            'total RNA-seq',
            'polyA plus RNA-seq',
            'polyA plus RNA-seq',
        ],
        'ontology_curie': [
            'UBERON:0002107',
            'UBERON:0006566',
            'UBERON:0006566',
        ],
        'biosample_name': [
            'liver',
            'left ventricle myocardium',
            'left ventricle myocardium',
        ],
        'biosample_type': ['tissue', 'tissue', 'tissue'],
        'gtex_tissue': [
            'Liver',
            'Heart_Left_Ventricle',
            'Heart_Left_Ventricle',
        ],
        'raw_score': [1, 4, 6],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_interval_centric, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_anndata_junction(self):
    """Test tidying a single splice junction scoring output AnnData object."""
    df = variant_scorers.tidy_anndata(self.adata_junction)
    expected = pd.DataFrame({
        'variant_id': [
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
            'chr3:300:A>G',
        ],
        'scored_interval': [
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
            'chr3:290-310',
        ],
        'gene_id': [
            'ENSG00000100342',
            'ENSG00000123456',
            'ENSG00000100342',
            'ENSG00000123456',
            'ENSG00000100342',
            'ENSG00000123456',
            'ENSG00000100342',
            'ENSG00000123456',
        ],
        'gene_name': [
            'GENE1',
            'GENE2',
            'GENE1',
            'GENE2',
            'GENE1',
            'GENE2',
            'GENE1',
            'GENE2',
        ],
        'gene_type': [
            'protein_coding',
            'lncRNA',
            'protein_coding',
            'lncRNA',
            'protein_coding',
            'lncRNA',
            'protein_coding',
            'lncRNA',
        ],
        'gene_strand': ['+', '-', '+', '-', '+', '-', '+', '-'],
        'junction_Start': [0, 1, 0, 1, 0, 1, 0, 1],
        'junction_End': [1, 2, 1, 2, 1, 2, 1, 2],
        'output_type': [
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
            'SPLICE_JUNCTIONS',
        ],
        'variant_scorer': [str(self.junction_scorer)] * 8,
        'track_name': [
            'delta_psi5:Brain_Cerebellum',
            'delta_psi5:Brain_Cerebellum',
            'delta_psi3:Brain_Cerebellum',
            'delta_psi3:Brain_Cerebellum',
            'delta_counts:Brain_Cerebellum',
            'delta_counts:Brain_Cerebellum',
            'ref_counts:Brain_Cerebellum',
            'ref_counts:Brain_Cerebellum',
        ],
        'track_strand': ['.', '.', '.', '.', '.', '.', '.', '.'],
        'gtex_tissue': ['Brain_Cerebellum'] * 8,
        'raw_score': [5, 9, 6, 10, 7, 11, 8, 12],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_junction, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_anndata_splicing_ssu(self):
    """Test tidying a single splicing ssu scoring output AnnData object."""
    df = variant_scorers.tidy_anndata(self.adata_splicing_ssu)
    expected = pd.DataFrame({
        'variant_id': [
            'chr3:300:A>G',
            'chr3:300:A>G',
        ],
        'scored_interval': [
            'chr3:290-310',
            'chr3:290-310',
        ],
        'gene_id': [
            'ENSG00000100342',
            'ENSG00000123456',
        ],
        'gene_name': [
            'GENE1',
            'GENE2',
        ],
        'gene_type': ['protein_coding', 'lncRNA'],
        'gene_strand': ['+', '-'],
        'junction_Start': [None] * 2,
        'junction_End': [None] * 2,
        'output_type': [
            'SPLICE_SITE_USAGE',
            'SPLICE_SITE_USAGE',
        ],
        'variant_scorer': [str(self.splicing_scorer_ssu)] * 2,
        'track_name': [
            'usage_Brain_Cerebellum',
            'usage_Brain_Cerebellum',
        ],
        'track_strand': [
            '+',
            '-',
        ],
        'ontology_curie': ['UBERON:0002037', 'UBERON:0002037'],
        'biosample_name': ['cerebellum', 'cerebellum'],
        'gtex_tissue': [
            'Brain_Cerebellum',
            'Brain_Cerebellum',
        ],
        'raw_score': [1, 4],
    })
    pd.testing.assert_frame_equal(df, expected)

  def test_tidy_anndata_splicing_sites(self):
    """Test tidying a single splicing sites scoring output AnnData object."""
    df = variant_scorers.tidy_anndata(self.adata_splicing_ss)
    expected = pd.DataFrame({
        'variant_id': ['chr3:300:A>G', 'chr3:300:A>G', 'chr3:300:A>G'],
        'scored_interval': ['chr3:290-310', 'chr3:290-310', 'chr3:290-310'],
        'gene_id': ['ENSG00000100342', 'ENSG00000100342', 'ENSG00000100342'],
        'gene_name': ['GENE1', 'GENE1', 'GENE1'],
        'gene_type': ['protein_coding', 'protein_coding', 'protein_coding'],
        'gene_strand': ['+', '+', '+'],
        'junction_Start': [None] * 3,
        'junction_End': [None] * 3,
        'output_type': ['SPLICE_SITES', 'SPLICE_SITES', 'SPLICE_SITES'],
        'variant_scorer': [str(self.splicing_scorer_ss)] * 3,
        'track_name': ['donor', 'acceptor', 'other'],
        'track_strand': ['+', '+', '.'],
        'raw_score': [1, 2, 5],
    })
    pd.testing.assert_frame_equal(df, expected)
    # Test without extended metadata.
    df = variant_scorers.tidy_anndata(
        self.adata_splicing_ss, include_extended_metadata=False
    )
    pd.testing.assert_frame_equal(
        df,
        expected[
            [c for c in df.columns if c not in self.extended_metadata_columns]
        ],
    )

  def test_tidy_lists_of_anndata(self):
    # List of AnnDatas.
    anndata_list = [self.adata_gene_centric, self.adata_variant_centric]
    df_list = variant_scorers.tidy_scores(anndata_list)
    self.assertLen(df_list, 7)

    # List of list of AnnDatas.
    anndata_list = [[self.adata_gene_centric], [self.adata_variant_centric]]
    df_nested_list = variant_scorers.tidy_scores(anndata_list)
    self.assertLen(df_nested_list, 7)
    # The exact nesting pattern doesn't matter, the result is equivalent.
    pd.testing.assert_frame_equal(df_list, df_nested_list)

    # Longer list of list of AnnDatas.
    anndata_list = [
        [self.adata_gene_centric, self.adata_variant_centric],
        [self.adata_paqtl, self.adata_junction, self.adata_interval_centric],
    ]
    df_longer_nested_list = variant_scorers.tidy_scores(anndata_list)
    self.assertLen(df_longer_nested_list, 22)

    # Scores are empty.
    anndata_list = [anndata.AnnData(X=np.ones((0, 3)))]
    df_empty_list = variant_scorers.tidy_scores(anndata_list)
    self.assertIsNone(df_empty_list)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Protocol buffers for interacting with genomic models."""
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for converting NumPy arrays to Tensor protocol buffers."""

from collections.abc import Iterable, Sequence

from alphagenome.protos import tensor_pb2
import immutabledict
import ml_dtypes
import numpy as np
import zstandard


_TENSOR_DTYPE_TO_NUMPY_DTYPE = immutabledict.immutabledict({
    tensor_pb2.DataType.DATA_TYPE_BFLOAT16: np.dtype(ml_dtypes.bfloat16),
    tensor_pb2.DataType.DATA_TYPE_FLOAT16: np.dtype(np.float16),
    tensor_pb2.DataType.DATA_TYPE_FLOAT32: np.dtype(np.float32),
    tensor_pb2.DataType.DATA_TYPE_FLOAT64: np.dtype(np.float64),
    tensor_pb2.DataType.DATA_TYPE_INT8: np.dtype(np.int8),
    tensor_pb2.DataType.DATA_TYPE_INT32: np.dtype(np.int32),
    tensor_pb2.DataType.DATA_TYPE_INT64: np.dtype(np.int64),
    tensor_pb2.DataType.DATA_TYPE_UINT8: np.dtype(np.uint8),
    tensor_pb2.DataType.DATA_TYPE_UINT32: np.dtype(np.uint32),
    tensor_pb2.DataType.DATA_TYPE_UINT64: np.dtype(np.uint64),
    tensor_pb2.DataType.DATA_TYPE_BOOL: np.dtype(bool),
})

_NUMPY_DTYPE_TO_TENSOR_DTYPE = immutabledict.immutabledict(
    {value: key for key, value in _TENSOR_DTYPE_TO_NUMPY_DTYPE.items()}
)


def _compress_bytes(
    array: np.ndarray, compression_type: tensor_pb2.CompressionType
):
  """Compresses a c-contiguous array to the specified compression type."""
  assert array.flags.c_contiguous
  array = array.view(np.uint8)
  match compression_type:
    case tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD:
      return zstandard.compress(array.data)
    case tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE:
      return bytes(array.data)


def _decompress_bytes(
    data: bytes, compression_type: tensor_pb2.CompressionType
):
  """Decompress bytes using the specified compression type."""
  match compression_type:
    case tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD:
      return zstandard.decompress(data)
    case tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE:
      return data


def pack_tensor(
    value: ...,
    *,
    bytes_per_chunk: int = 0,
    compression_type: tensor_pb2.CompressionType = (
        tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE
    ),
) -> tuple[tensor_pb2.Tensor, Sequence[tensor_pb2.TensorChunk]]:
  """Encodes the value as a Tensor and optional sequence of chunks.

  Args:
    value: An array-like object to pack. For example, scalar (float, int, bool,
      etc.), NumPy array, or nested lists of scalars.
    bytes_per_chunk: The number of bytes to include in each chunk. If 0, the
      entire value will be packed into the Tensor proto, otherwise the value
      will be split into chunks of this size.
    compression_type: The type of compression to apply to the data. This is
      applied to each chunk separately.

  Returns:
    Tuple of Tensor protocol buffer and, if items_per_chunk is greater than 0, a
    sequence of TensorChunk protos.
  """
  packed = tensor_pb2.Tensor()
  value = np.ascontiguousarray(value)

  packed.shape[:] = value.shape
  packed.data_type = _NUMPY_DTYPE_TO_TENSOR_DTYPE[value.dtype]

  chunks = []
  if bytes_per_chunk > 0:
    items_per_chunk = bytes_per_chunk // value.itemsize
    if bytes_per_chunk < value.itemsize:
      raise ValueError(f'{bytes_per_chunk=} must be >= {value.itemsize=}.')
    for chunk in np.split(
        value.ravel(), range(items_per_chunk, value.size, items_per_chunk)
    ):
      chunks.append(
          tensor_pb2.TensorChunk(
              data=_compress_bytes(chunk, compression_type),
              compression_type=compression_type,
          )
      )
    packed.chunk_count = len(chunks)
  else:
    packed.array.data = _compress_bytes(value, compression_type)
    packed.array.compression_type = compression_type

  return packed, chunks


def unpack_proto(
    proto: tensor_pb2.Tensor,
    chunks: Iterable[tensor_pb2.TensorChunk] = (),
) -> np.ndarray:
  """Converts a Tensor proto and any chunks into a NumPy array.

  Args:
    proto: Tensor proto to unpack.
    chunks: Optional sequence of TensorChunk protos to unpack.

  Returns:
    NumPy array of the unpacked data.
  """
  match proto.WhichOneof('payload'):
    case 'array':
      data = _decompress_bytes(proto.array.data, proto.array.compression_type)
    case 'chunk_count':
      data = b''.join([
          _decompress_bytes(chunk.data, chunk.compression_type)
          for chunk in chunks
      ])
    case _:
      raise ValueError(
          f'Unsupported payload type: {proto.WhichOneof("payload")}'
      )

  array = np.frombuffer(
      data, dtype=_TENSOR_DTYPE_TO_NUMPY_DTYPE[proto.data_type]
  ).reshape(proto.shape)
  return array


def upcast_floating(x: np.ndarray) -> np.ndarray:
  """Helper to upcast low-precision floating point arrays to float32."""
  dtype = np.result_type(x)
  if (
      np.issubdtype(dtype, np.floating) or dtype == ml_dtypes.bfloat16
  ) and dtype.itemsize < 4:
    return x.astype(np.float32)
  else:
    return x
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark for tensor_utils."""

import functools
import itertools
import tracemalloc

from absl import flags
from alphagenome import tensor_utils
from alphagenome.protos import tensor_pb2
import google_benchmark
import numpy as np

_MB_TO_BYTES = 2**20

_TENSOR_SIZE_IN_MB = flags.DEFINE_integer(
    'tensor_size_in_mb', 128, 'Size of the tensor to benchmark.'
)

_COMPRESSION_TYPE = flags.DEFINE_enum(
    'compression_type',
    'zstd',
    ['none', 'zstd'],
    'Compression type to benchmark.',
)


@google_benchmark.register
@google_benchmark.option.use_real_time()
@google_benchmark.option.unit(google_benchmark.kMillisecond)
@google_benchmark.option.range_multiplier(2)
@google_benchmark.option.range(1, limit=10)
def pack_tensor_benchmark_chunks(state):
  """Benchmark for packing tensors."""
  rng = np.random.default_rng(seed=42)
  num_elements = (_TENSOR_SIZE_IN_MB.value * _MB_TO_BYTES) // np.dtype(
      np.float32
  ).itemsize
  values = rng.random(num_elements, dtype=np.float32)
  compression_type = tensor_pb2.CompressionType.Value(
      f'COMPRESSION_TYPE_{_COMPRESSION_TYPE.value.upper()}'
  )

  uncompressed_bytes = 0
  compressed_bytes = 0
  tracemalloc.start()

  while state:
    packed, chunks = tensor_utils.pack_tensor(
        values,
        bytes_per_chunk=state.range(0) * _MB_TO_BYTES,
        compression_type=compression_type,
    )
    uncompressed_bytes += values.nbytes
    compressed_bytes += functools.reduce(
        lambda x, y: x + len(y.data), itertools.chain(chunks, [packed.array]), 0
    )

  _, peak_mem = tracemalloc.get_traced_memory()
  tracemalloc.stop()

  state.counters['compressed_bytes'] = google_benchmark.Counter(
      compressed_bytes
  )
  state.counters['uncompressed_bytes'] = google_benchmark.Counter(
      uncompressed_bytes
  )
  state.counters['peak_mem'] = google_benchmark.Counter(peak_mem)


@google_benchmark.register
@google_benchmark.option.use_real_time()
@google_benchmark.option.unit(google_benchmark.kMillisecond)
def unpack_tensor_benchmark_chunks(state):
  """Benchmark for unpacking tensors."""
  rng = np.random.default_rng(seed=42)
  num_elements = (_TENSOR_SIZE_IN_MB.value * _MB_TO_BYTES) // np.dtype(
      np.float32
  ).itemsize
  compression_type = tensor_pb2.CompressionType.Value(
      f'COMPRESSION_TYPE_{_COMPRESSION_TYPE.value.upper()}'
  )
  packed, chunks = tensor_utils.pack_tensor(
      rng.random(num_elements, dtype=np.float32),
      bytes_per_chunk=1 * _MB_TO_BYTES,
      compression_type=compression_type,
  )

  while state:
    tensor_utils.unpack_proto(packed, chunks)


if __name__ == '__main__':
  google_benchmark.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome import tensor_utils
from alphagenome.protos import tensor_pb2
import ml_dtypes
import numpy as np
import zstandard


class TensorUtilsTest(parameterized.TestCase):

  @parameterized.product(
      (
          dict(
              array=np.array([[1, 2], [3, 4]], dtype=ml_dtypes.bfloat16),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_BFLOAT16,
          ),
          dict(
              array=np.array([[1, 2], [3, 4]], dtype=np.float16),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_FLOAT16,
          ),
          dict(
              array=np.array([[1, 2, 3, 4]], dtype=np.float32),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_FLOAT32,
          ),
          dict(
              array=np.array([[1], [2], [3], [4]], dtype=np.float64),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_FLOAT64,
          ),
          dict(
              array=np.array([[1, 2], [3, 4]], dtype=np.int8),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_INT8,
          ),
          dict(
              array=np.array([1, 2, 3, 4], dtype=np.int32),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_INT32,
          ),
          dict(
              array=np.array([1, 2, 3, 4], dtype=np.int64),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_INT64,
          ),
          dict(
              array=np.array([1, 2, 3, 4], dtype=np.uint8),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_UINT8,
          ),
          dict(
              array=np.array([1, 2, 3, 4], dtype=np.uint32),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_UINT32,
          ),
          dict(
              array=np.array([1, 2, 3, 4], dtype=np.uint64),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_UINT64,
          ),
          dict(
              array=np.array([True, False, True, False], dtype=bool),
              expected_dtype=tensor_pb2.DataType.DATA_TYPE_BOOL,
          ),
      ),
      compression_type=[
          tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE,
          tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD,
      ],
  )
  def test_pack_tensor(self, array, expected_dtype, compression_type):
    packed, chunks = tensor_utils.pack_tensor(
        array, compression_type=compression_type
    )

    self.assertEmpty(chunks)
    self.assertSequenceEqual(packed.shape, array.shape)
    self.assertEqual(packed.data_type, expected_dtype)

    expected = (
        zstandard.compress(array.tobytes())
        if compression_type == tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD
        else array.tobytes()
    )
    self.assertEqual(expected, packed.array.data)

  @parameterized.product(
      dtype=(
          ml_dtypes.bfloat16,
          np.float16,
          np.float32,
          np.float64,
          np.int8,
          np.int32,
          np.int64,
          np.uint8,
          np.uint32,
          np.uint64,
          bool,
      ),
      bytes_per_chunk=[10, 13, 200],
      compression_type=[
          tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE,
          tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD,
      ],
  )
  def test_pack_tensor_chunks(self, dtype, bytes_per_chunk, compression_type):
    if dtype == bool:
      data = np.ones(1000, dtype=bool)
    else:
      data = np.arange(1000, dtype=dtype)
    data = data.reshape((10, -1))
    packed, chunks = tensor_utils.pack_tensor(
        data, bytes_per_chunk=bytes_per_chunk, compression_type=compression_type
    )
    self.assertEmpty(packed.array.data)
    self.assertLen(chunks, packed.chunk_count)

    items_per_chunk = bytes_per_chunk // data.itemsize
    self.assertEqual(packed.chunk_count, math.ceil(data.size / items_per_chunk))
    first_chunk = data.flatten()[:items_per_chunk].tobytes()
    expected = (
        zstandard.compress(first_chunk)
        if compression_type == tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD
        else first_chunk
    )
    self.assertEqual(expected, chunks[0].data)

  @parameterized.product(
      array=(
          np.array([[1, 2], [3, 4]], dtype=ml_dtypes.bfloat16),
          np.array([[1, 2], [3, 4]], dtype=np.float16),
          np.array([[1, 2, 3, 4]], dtype=np.float32),
          np.array([[1], [2], [3], [4]], dtype=np.float64),
          np.array([[1, 2], [3, 4]], dtype=np.int8),
          np.array([1, 2, 3, 4], dtype=np.int32),
          np.array([1, 2, 3, 4], dtype=np.int64),
          np.array([1, 2, 3, 4], dtype=np.uint8),
          np.array([1, 2, 3, 4], dtype=np.uint32),
          np.array([1, 2, 3, 4], dtype=np.uint64),
          np.array([True, False, True, False], dtype=bool),
          np.arange(100)[::2],
      ),
      bytes_per_chunk=[8, 12, 15],
      compression_type=[
          tensor_pb2.CompressionType.COMPRESSION_TYPE_NONE,
          tensor_pb2.CompressionType.COMPRESSION_TYPE_ZSTD,
      ],
  )
  def test_unpack_proto(self, array, bytes_per_chunk, compression_type):
    tensor, chunks = tensor_utils.pack_tensor(
        array,
        bytes_per_chunk=bytes_per_chunk,
        compression_type=compression_type,
    )
    self.assertLen(chunks, tensor.chunk_count)
    round_trip = tensor_utils.unpack_proto(tensor, chunks)
    np.testing.assert_array_equal(array, round_trip)

  def test_pack_proto_invalid_chunk_size_raises(self):
    with self.assertRaisesRegex(
        ValueError, 'bytes_per_chunk=1 must be >= value.itemsize=8'
    ):
      tensor_utils.pack_tensor(
          np.array([[1, 2], [3, 4]], dtype=np.int64), bytes_per_chunk=1
      )

  def test_missing_chunk_raises(self):
    tensor, chunks = tensor_utils.pack_tensor(
        np.arange(128, dtype=np.float32), bytes_per_chunk=32
    )
    chunks = chunks[::2]
    with self.assertRaisesWithLiteralMatch(
        ValueError, 'cannot reshape array of size 64 into shape (128,)'
    ):
      tensor_utils.unpack_proto(tensor, chunks)

  @parameterized.named_parameters(
      (
          'float16',
          np.array([1, 2, 3], dtype=np.float16),
          np.array([1, 2, 3], dtype=np.float32),
      ),
      (
          'bfloat16',
          np.array([1, 2, 3], dtype=ml_dtypes.bfloat16),
          np.array([1, 2, 3], dtype=np.float32),
      ),
      (
          'float32',
          np.array([1, 2, 3], dtype=np.float32),
          np.array([1, 2, 3], dtype=np.float32),
      ),
      (
          'float64',
          np.array([1, 2, 3], dtype=np.float64),
          np.array([1, 2, 3], dtype=np.float64),
      ),
      (
          'int',
          np.array([1, 2, 3], dtype=np.int32),
          np.array([1, 2, 3], dtype=np.int32),
      ),
  )
  def test_upcast_floating(self, array, expected):
    np.testing.assert_array_equal(tensor_utils.upcast_floating(array), expected)


if __name__ == '__main__':
  absltest.main()
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for type annotations."""

import importlib.metadata
from typing import TypeVar

import jaxtyping
import typeguard

_T = TypeVar('_T')


def jaxtyped(fn: _T) -> _T:
  """Wrapper around jaxtyping.jaxtyped that uses typeguard iff typeguard < 3."""
  try:
    major, *_ = importlib.metadata.version('typeguard').split('.')
  except importlib.metadata.PackageNotFoundError:
    major = -1

  # Only use jaxtyping if typeguard is < 3. See
  # https://docs.kidger.site/jaxtyping/api/runtime-type-checking/#runtime-type-checking
  # for more details.
  if int(major) < 3:
    return jaxtyping.jaxtyped(fn, typechecker=typeguard.typechecked)
  else:
    return fn
# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.metadata
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome import typing
import jaxtyping
from jaxtyping import Float32  # pylint: disable=g-multiple-import, g-importing-member
import numpy as np


class TypingTest(parameterized.TestCase):

  @parameterized.parameters((2,), (3,))
  def test_wrapped(self, typeguard_version: int):
    with mock.patch.object(
        importlib.metadata, 'version'
    ) as mock_typeguard_version:
      mock_typeguard_version.return_value = f'{typeguard_version}.0.0'

      @typing.jaxtyped
      def foo(x: Float32[np.ndarray, 'B']):
        return x

      expected = np.zeros((1,), dtype=np.float32)
      self.assertEqual(expected, foo(expected))

      if typeguard_version < 3:
        with self.assertRaises(jaxtyping.TypeCheckError):
          _ = foo(np.zeros((6, 6, 6), dtype=bool))


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library of tools for visualizing with genomic model predictions."""
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plotting functions."""

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

from absl import logging
from alphagenome.data import genome
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def seqlogo(
    letter_heights: np.ndarray,
    alphabet: str = 'ACGT',
    one_based: bool = True,
    start: int = 0,
    ax: mpl.axis.Axis | None = None,
    letter_colors: str = 'default',
):
  """Sequence logo plot.

  Args:
    letter_heights: 2D array with shape (sequence length, len(alphabet)) shape.
      Positive values indicate that a logo element extends above the horizontal
      axis, and negative values indicate that the element extends below.
    alphabet: Alphabet corresponding to the channel axis of `letter_heights`.
    one_based: If True, plot letters at 1-based coordinates: first letter will
      be centered at 1. If False, the first letter will be between 0 and 1.
    start: Interval start.
    ax: matplotlib axis to add figures to.
    letter_colors: Name of the color scheme to use for coloring each letter.
      Must be one of 'default', a scheme consistent with weblogo
      (https://github.com/gecrooks/weblogo/blob/master/weblogo/logo.py#L136) or
      'factorbook', a scheme consistent with Factorbook
      (https://www.factorbook.org/).
  """
  ax = ax or plt.gca()

  if letter_heights.ndim != 2:
    raise ValueError(
        'Expecting a 2D matrix of shape (sequence_length, len(alphabed))'
    )
  if letter_heights.shape[1] != len(alphabet):
    raise ValueError('Last axis needs to match len(alphabet)')

  for x_offset, heights in enumerate(letter_heights):
    last_positive_y = 0.0
    last_negative_y = 0.0
    for height, letter in sorted(zip(heights, alphabet)):
      # Start with lowest height and keep track of the last y coordinate.
      if height > 0:
        y_position = last_positive_y
        last_positive_y += height
      else:
        y_position = last_negative_y
        last_negative_y += height
      _add_letter_to_axis(
          ax,
          letter,
          x=start + x_offset + 0.5 + 0.5 * one_based,
          y=y_position,
          height=height,
          letter_colors=letter_colors,
      )

  # Make sure all letters are displayed.
  ax.autoscale_view()  # pytype: disable=attribute-error


def _add_letter_to_axis(ax, letter, x, y, height=1, letter_colors='default'):
  """Add a letter with unit width and stretched by height to the axis."""
  globscale = 1.35
  letter_width_colors = dict(
      # Consistent with `classic` scheme from
      # https://github.com/gecrooks/weblogo/blob/master/weblogo/logo.py#L136
      default={
          'A': (0.35, 'darkgreen'),
          'C': (0.366, 'blue'),
          'G': (0.384, 'orange'),
          'T': (0.305, 'red'),
      },
      # Consistent with factorbook scheme from https://www.factorbook.org/
      factorbook={
          'A': (0.305, 'red'),
          'C': (0.366, 'blue'),
          'G': (0.384, 'orange'),
          'T': (0.35, 'darkgreen'),
      },
  )
  try:
    letter_width_color = letter_width_colors[letter_colors]
  except KeyError as e:
    raise ValueError(
        f'Letter_colors must be one of {letter_width_colors.keys()}.'
    ) from e

  font = mpl.font_manager.FontProperties(weight='bold')
  letter_width, letter_color = letter_width_color[letter]

  letter_transform = (
      mpl.transforms.Affine2D()
      .scale(globscale, height * globscale)
      .translate(x, y)
  )
  p = mpl.patches.PathPatch(
      mpl.text.TextPath((-letter_width, 0), letter, size=1, prop=font),
      lw=0,
      fc=letter_color,
      transform=letter_transform
      + ax.transData,  # pytype: disable=attribute-error
  )
  ax.add_patch(p)  # pytype: disable=attribute-error
  return p


def plot_contact_map(
    contact_map: pd.DataFrame,
    vmin: float | None = None,
    vmax: float | None = None,
    square: bool = True,
    cbar_shrink: float = 0.4,
    ax=None,
    **kwargs,
):
  """Visualize a contact map.

  A contact map is a 2D array of values, where each value represents the
  probability that two DNA bases are in contact.

  The array is symmetric, i.e., the (i, j) values and the (j, i) values of
  `contact_map` are equal.

  Args:
    contact_map: Contact map to visualize.
    vmin: Minimum value for the colorbar.
    vmax: Maximum value for the colorbar.
    square: If `True`, plots the contact map as a square. If `False`, plots the
      contact map as a rectangle with a shorter height than width.
    cbar_shrink: Fraction by which to multiply the size of the colorbar.
    ax: Matplotlib axis to add the heatmap to.
    **kwargs: Additional keyword arguments passed to `sns.heatmap`.
  """

  def tuple2string(interval_tuple):
    chromosome, start, end = interval_tuple
    return f'{chromosome}:{start:,}-{end:,}'

  if isinstance(contact_map, pd.DataFrame):
    interval_string = (
        tuple2string(contact_map.index[0])
        + ' - '
        + tuple2string(contact_map.index[-1])
    )
    contact_map = contact_map.values
  else:
    interval_string = ''

  if vmin is None:
    vmin = np.nanmin(contact_map[contact_map > 0])
  if vmax is None:
    vmax = np.nanmax(contact_map)
  fall_cmap = mpl.colors.LinearSegmentedColormap.from_list(
      'fall',
      colors=[
          'white',
          (245 / 256, 166 / 256, 35 / 256),
          (208 / 256, 2 / 256, 27 / 256),
          'black',
      ],
  )
  log_norm = mpl.colors.LogNorm(vmin=vmin, vmax=vmax)
  cbar_min = math.floor(math.log10(log_norm.vmin))
  cbar_max = 1 + math.ceil(math.log10(log_norm.vmax))
  cbar_ticks = [math.pow(10, i) for i in range(cbar_min, cbar_max)]

  if ax is None:
    ax = plt.gca()
  sns.heatmap(
      contact_map + 1e-10,
      cmap=fall_cmap,
      norm=log_norm,
      cbar_kws={'ticks': cbar_ticks, 'shrink': cbar_shrink},
      vmin=log_norm.vmin,
      vmax=log_norm.vmax,
      xticklabels=False,
      yticklabels=False,
      square=square,
      ax=ax,
      **kwargs,
  )

  ax.set_xlabel(interval_string)


def plot_track(
    arr: np.ndarray,
    ax: plt.Axes,
    x: np.ndarray | None = None,
    legend: bool = False,
    ylim: float | None = None,
    color: str | Sequence[str] | None = None,
    filled: bool = False,
) -> None:
  """Plot a single track on the axis after inferring track type from array.

  This function infers the type of track plot depending on channel
  dimensionality of `arr`:

    - If `arr` is a single-dimensional array, plot a single track line.
    - If `arr` is a 2D array, and interpreting the second dimension as the
      channel dimension:

      - Plot a sequence logo if the number of channels is 4 (which suggests one
        channel per DNA base).
      - Plot two overlapping line plots if the number of channels is 2 (which
        suggests one channel per DNA strand).

  Args:
    arr: array of values to plot.
    ax: matplotlib axis to use for plotting the values on.
    x: optional array of values to use for setting the x axis values. If absent,
      then sequential values starting from 1 to the length of the array arr will
      be used.
    legend: whether to draw a legend or not on the double stranded DNA plot.
    ylim: y axis limit.
    color: color(s) used for line plots.
    filled: whether to fill the space between the x axis and the line (or leave
      it as whitespace).

  Returns:
    None. Adds a plot to the provided axis.
  """
  sequence_length = len(arr)

  if x is None:
    x = np.arange(1, sequence_length + 1)  # One-based indexing.

  if arr.ndim == 1 or arr.shape[1] == 1:
    if color is not None:
      if isinstance(color, (list, tuple)):
        logging.warning(
            'A sequence of colors was passed to plot_track but the second '
            'array dimension is 1 suggesting single stranded DNA. Using the '
            'first entry %s as the line color.',
            color[0],
        )
        color = color[0]

    # In the case of a boolean array, we fill between values and the x axis and
    # simplify the y axis components.
    if arr.dtype == bool:
      ax.fill_between(x, arr, step='mid', color=color)
      ax.yaxis.set_ticks_position('none')
      ax.set_yticklabels([])
      ax.spines['left'].set_visible(False)
      ax.set_ylim([0, 1.5])

    else:
      if filled:
        ax.fill_between(x, np.ravel(arr), color=color)
      ax.plot(x, np.ravel(arr), color=color)

  elif arr.shape[1] == 4:
    seqlogo(arr, ax=ax)

  elif arr.shape[1] == 2:
    if color is not None:
      if not isinstance(color, Sequence) or len(color) != 2:
        raise ValueError(
            'Must pass sequence of 2 colors if plotting 2 dimensional array.'
        )
      color_1, color_2 = color
    else:
      color_1, color_2 = None, None
    ax.plot(x, arr[:, 0], label='pos', color=color_1)
    ax.plot(x, arr[:, 1], label='neg', color=color_2)
    if legend:
      ax.legend()
  else:
    raise ValueError(
        f'Do not know how to plot array with shape[1] != {arr.shape[1]}. '
        'Valid values are: 1, 2, or 4.'
    )
  if ylim is not None:
    ax.set_ylim(ylim)


def plot_tracks(
    tracks: Mapping[str, Any],
    x: np.ndarray | None = None,
    title: str | None = None,
    legend: bool = False,
    fig_width: float = 20,
    fig_track_height: float | Mapping[str, float] = 1.5,
    ylim: str | Mapping[str, tuple[int, int]] | tuple[int, int] | None = 'auto',
    yticks_min_max_only: bool = False,
    ylab: bool = True,
    color: str | Mapping[str, str] | None = None,
    horizontal_ylab: bool = True,
    filled_tracks: Sequence[str] | None = None,
    despine: bool = True,
    despine_keep_bottom: bool = False,
    plot_track_fn: Callable[..., Any] = plot_track,
) -> mpl.figure.Figure:
  """Plot multiple tracks as subplots within one matplotlib figure.

  Custom plotting functions may be passed as `plot_track_fn`. Otherwise,
  `plot_track` will be used by default.

  Args:
    tracks: dictionary of tracks to plot. Example input: tracks = {'a': [1,2,3],
      'b': [4,5,4]}. The arrays in the dict must have the same length.
    x: optional array of x axis values. If absent, these will be inferred to be
      from 1 to the length of the arrays in tracks.
    title: Optional title to be added to the first subplot in the figure.
    legend: Whether to plot a legend or not.
    fig_width: Figure width.
    fig_track_height: Either a scalar specifying the total height of the figure,
      or a dictionary specifying the height of the subplot for each track.
    ylim: y axis limit. Must be either "same" (shared y limit across subplots)
      or "auto" (free scales, indicating separate limits per subplot).
    yticks_min_max_only: whether the only y axis ticks should be the min and max
      values.
    ylab: y axis label.
    color:  Either a string or a dict indicating a color per track.
    horizontal_ylab: Whether to display the y axis label horizontally (instead
      of the default vertical orientation).
    filled_tracks: List of track names that should have filled line plots drawn
      (instead of the default whitespace between the values and x axis).
    despine: Whether to remove top, right, and bottom spines.
    despine_keep_bottom: Whether to remove top and right spines, but keep the
      bottom spine.
    plot_track_fn: Optional custom function for plotting tracks. If absent,
      defaults to `plot_track`.

  Returns:
    Matplotlib figure.
  """
  # Set figure height (either total height, or per subplot if passed a dict).
  if isinstance(fig_track_height, dict):
    fig_height = sum(fig_track_height.values())
    gridspec_kw = {
        'height_ratios': [
            height / fig_height for height in fig_track_height.values()
        ]
    }
  else:
    fig_height = fig_track_height
    gridspec_kw = dict()

  # Generate figure axes.
  fig, axes = plt.subplots(
      nrows=len(tracks),
      ncols=1,
      figsize=(fig_width, fig_height),
      gridspec_kw=gridspec_kw,
      sharex=True,
  )
  if len(tracks) == 1:
    axes = [axes]

  # Set y axis limits.
  if ylim == 'same':
    ylim = (
        0,
        max(v.max() for v in tracks.values() if isinstance(v, np.ndarray)),
    )
  elif ylim == 'auto':
    ylim = None
  elif isinstance(ylim, str):
    raise ValueError('Only "same" and "auto" are valid strings for ylim.')

  # Iterate over tracks and plot one track per axis in the figure.
  for i, (ax, (track, arr)) in enumerate(zip(axes, tracks.items())):
    # Only set title in the first subplot.
    if i == 0 and title is not None:
      ax.set_title(title)

    # Only set x axis ticks in the final subplot.
    if i != len(tracks) - 1:
      ax.xaxis.set_ticks_position('none')

    track_ylim = ylim[track] if isinstance(ylim, dict) else ylim
    track_color = color[track] if isinstance(color, dict) else color

    # If the array is in fact a callable, then it is intended to be used as a
    # custom plotting function (most commonly, for plotting transcripts).
    if hasattr(arr, '__call__'):
      # TODO: b/377225766 - Allow custom plot functions as dictionary elements.
      arr(ax, ylim=ylim, color=color)
    else:
      filled_tracks = filled_tracks or []
      plot_track_fn(
          arr,
          ax=ax,
          x=x,
          legend=legend,
          ylim=track_ylim,
          color=track_color,
          filled=track in filled_tracks,
      )

    # Set y axis label.
    if ylab:
      if horizontal_ylab:
        ax.set_ylabel(
            track,
            rotation=0,
            multialignment='center',
            va='center',
            ha='right',
            labelpad=5,
        )
      else:
        ax.set_ylabel(track)

    # Only draw the y axis ticks on the min and max value locations.
    if yticks_min_max_only:
      if track_ylim is None:
        track_ylim = ax.get_yticks()[[0, -1]]
      # TODO: b/377226499 - Preventing negative values might be sub-optimal.
      minimum = max(track_ylim[0], 0)
      maximum = track_ylim[1]
      ax.spines['left'].set_bounds(minimum, maximum)
      ax.set_yticks([minimum, maximum])

    if despine:
      ax.spines['top'].set_visible(False)
      ax.spines['right'].set_visible(False)
      if i != len(tracks) - 1 and despine_keep_bottom:
        ax.spines['bottom'].set_visible(True)
      else:
        ax.spines['bottom'].set_visible(False)

  # Enable default tick locator for the final subplot.
  axes[-1].xaxis.set_major_locator(mpl.ticker.AutoLocator())

  # No height for whitespace between subplots.
  fig.subplots_adjust(hspace=0)

  return fig


def sashimi_plot(
    junctions: Sequence[genome.Junction],
    ax: plt.Axes,
    interval: genome.Interval | None = None,
    filter_threshold: float = 0.01,
    annotate_counts: bool = True,
    rng: np.random.Generator | None = None,
):
  """Plot splice junctions as a Sashimi plot.

  Sashimi plots (first described [here](https://arxiv.org/abs/1306.3466)
  visualize splice junctions from an RNA-seq experiment.

  According to the authors,
  * genomic reads are converted into read densities
  * junction reads are plotted as arcs whose width is determined by the number
  of reads aligned to the junction spanning the exons connected by the arc.

  Args:
    junctions: Splice junctions to plot.
    ax: Matplotlib axis to add the plot to.
    interval: Interval to plot, used to filter text annotations.
    filter_threshold: Junctions with number of reads below this threshold will
      be filtered out.
    annotate_counts: Whether to annotate the junctions with read counts.
    rng: Optional random number generator to use for jittering junction paths.
      If unset will use NumPy's default random number generator.
  """
  rng = rng or np.random.default_rng()
  total = np.sum([junction.k for junction in junctions])
  # Random jitter position to avoid overlap.
  jitters = rng.uniform(low=0.05, high=0.15, size=len(junctions))
  for junction, jt in zip(junctions, jitters):
    if junction.k < filter_threshold:
      continue
    k = junction.k / total
    verts = [
        (junction.start, 0.0),
        (junction.start, jt),
        (junction.end, jt),
        (junction.end, 0.0),
    ]

    path = mpl.path.Path(
        verts,
        [
            mpl.path.Path.MOVETO,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
            mpl.path.Path.CURVE4,
        ],
    )
    patch = mpl.patches.PathPatch(path, facecolor='none', lw=min(k * 30, 5))
    ax.add_patch(patch)
    if annotate_counts:
      text_pos = junction.center()
      if interval is not None:
        if text_pos < interval.start or text_pos > interval.end:
          continue
      ax.text(text_pos, 0.8 * jt, junction.k, horizontalalignment='center')
  ax.set_ylim(0, 0.15)


def pad_track(track: np.ndarray, new_len: int, value: int = 0) -> np.ndarray:
  """Pad a track with `value` to the desired length.

  If new_len - len(track) is an even number, the same amount of padding is added
  to both sides.

  If new_len - len(track) is an odd number, the extra padded element will be
  added at the end of the array.

  Args:
    track: Track to pad.
    new_len: Desired length of the padded track.
    value: Value to use for padding.

  Returns:
    Padded track.
  """
  assert track.ndim == 2
  assert new_len >= len(track)

  out = np.empty((new_len, track.shape[1]))
  out[:] = value
  delta = new_len - len(track)
  i = delta // 2
  j = i + len(track)
  out[i:j] = track
  return out
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Module containing the main plotting code for AlphaGenome model outputs.

Three main elements are:

  * `plot` function: The primary function for visualizing model outputs.
  * Component classes: Implement the visualization components (e.g., tracks,
    contact maps).
  * Annotation classes: Implement the visualization annotations (e.g.,
    intervals, variants).
"""

import abc
from collections.abc import Mapping, Sequence

from alphagenome.data import genome
from alphagenome.data import junction_data
from alphagenome.data import track_data
from alphagenome.data import transcript as transcript_utils
from alphagenome.visualization import plot as plot_lib
from alphagenome.visualization import plot_transcripts
from jaxtyping import Float32  # pylint: disable=g-importing-member
import matplotlib
from matplotlib import colors as plt_colors
import matplotlib.pyplot as plt
import numpy as np


# String, RGB or RGBA color.
_ColorType = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)


def plot(
    components: Sequence['AbstractComponent'],
    interval: genome.Interval,
    fig_width: int = 20,
    fig_height_scale: float = 1.0,
    title: str | None = None,
    despine: bool = True,
    despine_keep_bottom: bool = False,
    annotations: Sequence['AbstractAnnotation'] | None = None,
    annotation_offset_range: tuple[float, float] = (0.1, 0.6),
    hspace: float = 0.3,
    xlabel: str | None = None,
) -> matplotlib.figure.Figure:
  """Plots AlphaGenome model outputs as individual panels of 'components'.

  This function generates a visualization of AlphaGenome model outputs
  using a combination of components (e.g., tracks, contact maps) and
  annotations (e.g., intervals, variants).

  Args:
    components: A sequence of components to visualize.
    interval: The genomic interval to focus on (similar to setting xlim in
      matplotlib).
    fig_width: The total figure width.
    fig_height_scale: Height of the individual track unit. Total plot height is
      determined as a sum of the individual component heights.
    title: An optional title for the overall plot.
    despine: Whether to remove top, right, and bottom spines from the axes.
    despine_keep_bottom: Whether to remove top and right spines, but keep the
      bottom spine. Does not apply to transcript components, which are always
      despined.
    annotations: Sequence of annotations to visualise across all components.
    annotation_offset_range: Relative positions in y-axis to place labels for
      annotations. Each set of labels in the 'annotations' list are spaced
      evenly within this range.
    hspace: Vertical whitespace between subplots to avoid tick label overlap
      (relative fraction).
    xlabel: If a non-empty string is provided, it is used as the x-axis label.
      If an empty string is provided, the x-axis label is removed. If None, the
      default x-axis label is used.

  Returns:
    A matplotlib figure.
  """

  # If we are adding text labels for any of the annotation components,
  # we need to add an extra empty component at the top.
  add_label_axis = False
  if annotations is not None:
    add_label_axis = any(annot.has_labels for annot in annotations)
    components = (
        [EmptyComponent()] + list(components)
        if add_label_axis
        else list(components)
    )

  num_axes = sum(component.num_axes for component in components)
  fig_height = sum(
      component.total_height * fig_height_scale for component in components
  )

  offset = 0
  gridspec_kw = {'height_ratios': []}
  for component in components:
    for i in range(component.num_axes):
      gridspec_kw['height_ratios'].append(
          component.get_ax_height(i) * fig_height_scale / fig_height
      )
      offset += 1

  fig, axes = plt.subplots(
      nrows=num_axes,
      ncols=1,
      figsize=(fig_width, fig_height),
      gridspec_kw=gridspec_kw,
      sharex=True,
  )
  # Handle the case of a single axis (e.g. single REF / ALT plot).
  if not isinstance(axes, np.ndarray):
    axes = [axes]

  offset = 0
  for component in components:
    for i in range(component.num_axes):
      ax = axes[offset]
      component.plot_ax(ax, axis_index=i, interval=interval)

      if offset == 0 and title is not None:
        ax.set_title(title)

      if despine:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if (
            i != num_axes - 1
            and despine_keep_bottom
            and (not isinstance(component, TranscriptAnnotation))
        ):
          ax.spines['bottom'].set_visible(True)
        else:
          ax.spines['bottom'].set_visible(False)

      # Remove tick marks which become visible due to a subplots_adjust() call.
      if offset != num_axes - 1:
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

      ax.set_xlim(interval.start, interval.end)

      offset += 1

  # Add annotations across all plotted components.
  if annotations is not None:
    # Add small vertical offset for each set of labels to avoid overlap.
    num_labelled_annotations = sum(
        annotation.has_labels for annotation in annotations
    )
    height_offsets = np.linspace(
        annotation_offset_range[0],
        annotation_offset_range[1],
        num_labelled_annotations,
    )
    # Identify which axes are transcripts and which we want to annotate.
    transcript_axes_idx = [
        i
        for i, comp in enumerate(components)
        if isinstance(comp, TranscriptAnnotation)
    ]
    axes_to_annotate_idx = (
        range(1, len(axes)) if add_label_axis else range(len(axes))
    )
    for i, annotation in enumerate(annotations):
      for j in axes_to_annotate_idx:
        if not annotation.is_variant and j in transcript_axes_idx:
          # Do not add interval annotations to axes that involves transcripts.
          continue
        annotation.plot_ax(axes[j], interval, hspace)
      if annotation.has_labels:
        # Add labels to the empty axis at the top. All labels are added to
        # the top axis, in the order they are supplied in annotations list.
        annotation.plot_labels(axes[0], interval, height_offsets[i])

  # Enable default tick locator for the final subplot.
  axes[-1].xaxis.set_major_locator(matplotlib.ticker.AutoLocator())

  if xlabel is not None:
    axes[-1].set_xlabel(xlabel)
  else:
    axes[-1].set_xlabel(f'Chromosome position; interval={interval}')

  # Slight whitespace between subplots to avoid tick label overlap.
  fig.subplots_adjust(hspace=hspace)

  return fig


class AbstractComponent(abc.ABC):
  """Abstract base class for plot components."""

  @abc.abstractmethod
  def get_ax_height(self, axis_index: int) -> float:
    """Returns the plot height for the individual axis.

    Args:
      axis_index: The index of the axis.

    Returns:
      The height of the axis.
    """

  @property
  def total_height(self) -> float:
    """Returns the total figure height."""
    return sum(self.get_ax_height(i) for i in range(self.num_axes))

  @property
  @abc.abstractmethod
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""

  @abc.abstractmethod
  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      axis_index: int,
      interval: genome.Interval,
  ):
    """Plots the component on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """


class Tracks(AbstractComponent):
  """Component for visualizing tracks."""

  def __init__(
      self,
      tdata: track_data.TrackData,
      cmap: str = 'viridis',
      truncate_cmap: bool = True,
      track_height: float = 1.0,
      filled: bool = False,
      ylabel_template: str = '{name}:{strand}',
      ylabel_horizontal: bool = True,
      shared_y_scale: bool = False,
      global_ylims: tuple[float, float] | None = None,
      max_num_tracks: int = 50,
      track_colors: Sequence[_ColorType] | str | None = None,
      **kwargs,
  ):
    """Initializes the `Tracks` component.

    Args:
      tdata: The `TrackData` object to visualize.
      cmap: The colormap to use for the tracks.
      truncate_cmap: Whether to slightly truncate the colormap to avoid extreme
        values.
      track_height: The height of each track.
      filled: Whether to fill the area under the tracks.
      ylabel_template: A template for the y-axis labels.
      ylabel_horizontal: Whether to make the y-axis labels horizontal.
      shared_y_scale: Whether to use the same y-axis scale for all tracks.
      global_ylims: Optional global y-axis limits (min and max).
      max_num_tracks: The maximum number of tracks to plot.
      track_colors: An optional sequence of colors to use for the tracks. If a
        string is passed, it is used as a single color for all tracks.
      **kwargs: Additional keyword arguments to pass to the plotting function.

    Raises:
      ValueError: If the number of tracks exceeds `max_num_tracks` or if the
        track data has more than one positional axis or if the interval is not
        set within the track data.
    """
    if tdata.num_tracks > max_num_tracks:
      raise ValueError(
          f'Too many tracks to plot: {tdata.num_tracks} > {max_num_tracks}.'
      )
    self._tdata = tdata
    self._num_tracks = tdata.values.shape[-1]
    self._track_height = track_height
    self._filled = filled
    self._ylabel_horizontal = ylabel_horizontal
    self._ylabel_template = ylabel_template
    self._shared_y_scale = shared_y_scale
    self._global_ylims = global_ylims
    self._kwargs = kwargs

    if len(self._tdata.positional_axes) != 1:
      raise ValueError(
          'Only track_data with 1 positional axis is supported in Tracks.'
      )
    if self._tdata.interval is None:
      raise ValueError('.interval needs to be set in track_data.')

    # Set up color per set of interleaved tracks.
    if getattr(self._tdata, 'uns') is not None:
      self._num_tdata = self._tdata.uns['num_interleaved_trackdatas']
    else:
      self._num_tdata = 1

    cmap = plt.get_cmap(cmap)
    num_track_sets = self._num_tracks // self._num_tdata
    if truncate_cmap:
      # We do *1.2 to make the color change more gradual. This means that the
      # the upper range of the cmap is never displayed, which often tends to
      # achieve nicer results aesthetically.
      self._colors = cmap(np.linspace(0, 1, round(num_track_sets * 1.2)))
    else:
      self._colors = cmap(np.linspace(0, 1, num_track_sets))

    if track_colors is not None:
      if isinstance(track_colors, str):
        self._colors = [track_colors] * num_track_sets
      elif len(track_colors) == 1:
        self._colors = track_colors * num_track_sets
      elif len(track_colors) != num_track_sets:
        raise ValueError(
            f'track_colors argument (length: {len(track_colors)}) must be'
            ' either a single color, or the same number of track sets provided'
            f' in the tdata ({num_track_sets}).'
        )
      else:
        self._colors = track_colors

  def _get_ylimits(self, tdata: track_data.TrackData):
    """Computes y-axis limits for track sets."""
    return [
        (
            tdata.values[:, i : i + self._num_tdata].min(),
            tdata.values[:, i : i + self._num_tdata].max(),
        )
        for i in range(0, self._num_tracks, self._num_tdata)
    ]

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._track_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return self._tdata.num_tracks

  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      axis_index: int,
      interval: genome.Interval,
  ):
    """Plots the tracks on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    tdata = self._tdata
    assert tdata.interval is not None

    # If an interval is passed, zoom in on that specific sub-interval.
    if interval is not None:
      tdata = tdata.slice_by_interval(interval, match_resolution=True)
      del interval
    x = (
        np.arange(tdata.values.shape[0]) * tdata.resolution
        + tdata.interval.start
        + tdata.resolution / 2
    )
    arr = tdata.values[:, axis_index]

    # Same shared y-axis limits across all tracks.
    if self._shared_y_scale:
      if self._global_ylims is not None:
        ax.set_ylim(self._global_ylims)
      else:
        ax.set_ylim(tdata.values.min(), tdata.values.max())
    else:
      ax.set_ylim(arr.min(), arr.max())

    # Set the colour of this track.
    track_color = self._colors[axis_index // self._num_tdata]

    # Draw the line-plot, or filled line-plot if filled=True.
    if self._filled:
      ax.fill_between(x, np.ravel(arr), color=track_color, **self._kwargs)
    else:
      ax.plot(x, arr, c=track_color, **self._kwargs)

    if self._ylabel_template:
      _set_ylabel(ax, self._get_ylabel(axis_index), self._ylabel_horizontal)

  def _get_ylabel(self, axis_index: int) -> str:
    """Returns the y-axis label for the given axis index."""
    row = self._tdata.metadata.iloc[axis_index]
    return self._ylabel_template.format(**row.to_dict())


class OverlaidTracks(AbstractComponent):
  """Component for visualizing overlaid track pairs, such as REF/ALT tracks."""

  def __init__(
      self,
      tdata: Mapping[str, track_data.TrackData],
      colors: Mapping[str, str] | None = None,
      cmap: str | None = 'viridis',
      track_height: float = 1.0,
      ylabel_template: str = '{name}:{strand}',
      ylabel_horizontal: bool = True,
      shared_y_scale: bool = False,
      alpha: float = 0.8,
      order_tdata_by_mean: bool = True,
      max_num_tracks: int = 50,
      legend_loc: str = 'upper right',
      **kwargs,
  ):
    """Initializes the `OverlaidTracks` component.

    Args:
      tdata: A dictionary mapping track names to `TrackData` objects.
      colors: An optional dictionary mapping track names to colors.
      cmap: The colormap to use if `colors` is not provided.
      track_height: The height of each track.
      ylabel_template: A template for the y-axis labels.
      ylabel_horizontal: Whether to make the y-axis labels horizontal.
      shared_y_scale: Whether to use the same y-axis scale for all tracks.
      alpha: The transparency of the tracks.
      order_tdata_by_mean: Whether to order the tracks by their mean value (in
        descending order).
      max_num_tracks: The maximum number of tracks to plot.
      legend_loc: The location of the legend (such as 'upper left' or 'best').
        See the matplotlib Axes legend documentation for more details and
        options. If None, no legend is shown.
      **kwargs: Additional keyword arguments to pass to the plotting function.

    Raises:
      ValueError: If the shapes or metadata of the track data do not match,
                  or if the number of tracks exceeds `max_num_tracks`, or if
                  the track data has more than one positional axis, or if the
                  interval is not set, or if colors are passed but do not match
                  the track data names.
    """
    self._tdata = tdata
    self._colors = colors
    self._cmap = cmap
    self._track_height = track_height
    self._ylabel_template = ylabel_template
    self._ylabel_horizontal = ylabel_horizontal
    self._shared_y_scale = shared_y_scale
    self._alpha = alpha
    self._order_tdata_by_mean = order_tdata_by_mean
    self._kwargs = kwargs
    self._first_tdata = list(tdata.values())[0]
    self._legend_loc = legend_loc

    if len(set(data.values.shape for data in tdata.values())) != 1:
      raise ValueError('Shapes of track data values must be the same.')

    if not all(
        self._first_tdata.metadata.equals(data.metadata)
        for data in tdata.values()
    ):
      raise ValueError('Metadata of track data must be the same.')

    if self._first_tdata.num_tracks > max_num_tracks:
      raise ValueError(
          f'Too many tracks to plot: {self._first_tdata.num_tracks} >'
          f' {max_num_tracks}.'
      )

    # If a colors dict is passed, then there should be a matching color for each
    # track data name.
    if self._colors is not None:
      if self._tdata.keys() != self._colors.keys():
        raise ValueError(
            f'If passing colors, each tdata name {list(self._tdata.keys())} '
            'must have an associated color.'
        )
    # Otherwise, we define a color from a cmap.
    else:
      cmap = plt.get_cmap(self._cmap)
      colors = cmap(np.linspace(0, 1, len(tdata)))
      self._colors = dict(zip(self._tdata.keys(), colors))

    if len(self._first_tdata.positional_axes) != 1:
      raise ValueError(
          'Only track_data with 1 positional axis is supported in'
          ' OverlaidTracks.'
      )
    if self._first_tdata.interval is None:
      raise ValueError('.interval needs to be set in track_data.')

    if self._shared_y_scale:
      # We compute min and max over all the track data arrays in the tdata dict.
      all_values = np.stack([arr.values for arr in self._tdata.values()])
      self._vmin = np.min(all_values)
      self._vmax = np.max(all_values)

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._track_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return self._first_tdata.num_tracks

  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      axis_index: int,
      interval: genome.Interval,
  ):
    """Plots the overlaid tracks on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """

    def _maybe_slice_tdata(td):
      """Slices the track data to the interval if passed."""
      # If an interval is passed, zoom in on that specific sub-interval.
      if interval is not None:
        return td.slice_by_interval(interval, match_resolution=True)
      else:
        return td

    def _make_ordered_dict_by_mean(tdata):
      """Reorders track data dict by mean (descending) for better plotting."""
      mean_tuples = [
          (name, np.mean(td.values, dtype=np.float64))
          for name, td in tdata.items()
      ]
      sorted_mean_tuples = sorted(
          mean_tuples, key=lambda item: item[1], reverse=True
      )

      # Extract names in the sorted order and return ordered tdata.
      sorted_names = [name for name, _ in sorted_mean_tuples]
      ordered_tdata = {name: tdata[name] for name in sorted_names}
      return ordered_tdata

    # Maybe slice the track data to the interval, and reorder by mean.
    tdata_sliced = {
        name: _maybe_slice_tdata(td) for name, td in self._tdata.items()
    }
    self._tdata_ordered = (
        _make_ordered_dict_by_mean(tdata_sliced)
        if self._order_tdata_by_mean
        else tdata_sliced
    )

    for name, tdata in self._tdata_ordered.items():
      assert tdata.interval is not None
      x = (
          np.arange(tdata.values.shape[0]) * tdata.resolution
          + tdata.interval.start
          + tdata.resolution / 2
      )
      arr = tdata.values[:, axis_index]

      if self._shared_y_scale:
        ax.set_ylim(self._vmin, self._vmax)

      # Plot the two tracks on the same axis. We plot the larger values first so
      # that the overlap is more visible.
      ax.plot(
          x,
          arr,
          alpha=self._alpha,
          **self._kwargs,
          c=self._colors[name],
      )
      if axis_index == 0 and self._legend_loc is not None:
        ax.legend(self._tdata_ordered.keys(), loc=self._legend_loc)

    if self._ylabel_template:
      _set_ylabel(ax, self._get_ylabel(axis_index), self._ylabel_horizontal)

  def _get_ylabel(self, axis_index: int) -> str:
    """Returns the y-axis label for the given track."""
    # Metadata equality has already been checked so here we grab the first one.
    metadata = self._tdata[list(self._tdata.keys())[0]].metadata
    row = metadata.iloc[axis_index]
    return self._ylabel_template.format(**row.to_dict())


class ContactMaps(AbstractComponent):
  """Component for visualizing contact maps.

  The `vmin` and `vmax` parameters control the color scaling of the heatmap.
  Values outside this range will be clipped to `vmin` or `vmax`.
  """

  def __init__(
      self,
      tdata: track_data.TrackData,
      track_height: float = 10.0,
      vmin: float | None = -1.0,
      vmax: float | None = 2.0,
      norm: matplotlib.colors.TwoSlopeNorm | None = None,
      ylabel_horizontal: bool = True,
      ylabel_template: str = '{name}',
      cmap: matplotlib.colors.LinearSegmentedColormap | None = None,
      max_num_tracks: int = 10,
      **kwargs,
  ):
    """Initializes the `ContactMaps` component.

    Args:
      tdata: The `TrackData` object containing the contact maps.
      track_height: The height of each contact map.
      vmin: The minimum value for the color scale.
      vmax: The maximum value for the color scale.
      norm: An optional normalization for the color scale.
      ylabel_horizontal: Whether to make the y-axis labels horizontal.
      ylabel_template: A template for the y-axis labels.
      cmap: The colormap to use for the contact maps.
      max_num_tracks: The maximum number of tracks to plot.
      **kwargs: Additional keyword arguments to pass to the plotting function.

    Raises:
      ValueError: If the number of tracks exceeds `max_num_tracks`, or if the
        track data does not have 2 positional axes, or if the contact maps are
        not square, or if the interval is not set in the track data.
    """
    if tdata.num_tracks > max_num_tracks:
      raise ValueError(
          f'Too many tracks to plot: {tdata.num_tracks} > {max_num_tracks}.'
      )
    self._tdata = tdata
    self._resolution = tdata.resolution
    self._track_height = track_height
    self._vmin = vmin
    self._vmax = vmax
    self._norm = norm
    self._ylabel_horizontal = ylabel_horizontal
    self._ylabel_template = ylabel_template
    # TODO: b/377292012 - Add orca_color_map.
    self._cmap = (
        cmap if cmap is not None else matplotlib.pyplot.get_cmap('autumn_r')
    )
    self._kwargs = kwargs
    if len(self._tdata.positional_axes) != 2:
      raise ValueError(
          'Only track_data with 2 positional axes is supported in ContactMaps.'
      )
    if self._tdata.values.shape[0] != self._tdata.values.shape[1]:
      raise ValueError('Contact maps must be square.')

    if self._tdata.interval is None:
      raise ValueError('.interval needs to be set in track_data.')

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._track_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return self._tdata.num_tracks

  def _get_bin_positions(
      self, interval: genome.Interval, resolution: int
  ) -> np.ndarray:
    """Gets the positions of contact map bins in chromosome coordinates."""
    bin_indices = np.arange(interval.width // resolution)
    return interval.start + (resolution * bin_indices)

  def _plot_pcolormesh(
      self,
      ax: matplotlib.axes.Axes,
      x: np.ndarray,
      y: np.ndarray,
      arr: np.ndarray,
      vmin: float | None = None,
      vmax: float | None = None,
      cmap: matplotlib.colors.Colormap | None = None,
      norm: matplotlib.colors.Normalize | None = None,
      **kwargs,
  ) -> matplotlib.collections.QuadMesh:
    """Plots the contact map heatmap using `pcolormesh`.

    Note that upsampling the contact maps to single base pair resolution and
    using something like .imshow() is infeasible since the upsampling blows up
    memory.

    Args:
      ax: The matplotlib axis to plot on.
      x: The x-axis coordinates.
      y: The y-axis coordinates.
      arr: The contact map data.
      vmin: The minimum value for the color scale.
      vmax: The maximum value for the color scale.
      cmap: The colormap to use.
      norm: An optional normalization for the color scale.
      **kwargs: Additional keyword arguments to pass to `pcolormesh`.

    Returns:
      The `matplotlib.collections.QuadMesh` object representing the plot.
    """
    if not norm:  # Cannot pass both norm and vmin/vmax simultaneously.
      return ax.pcolormesh(
          x,
          y,
          arr,
          vmin=vmin,
          vmax=vmax,
          cmap=cmap,
          **kwargs,
      )
    else:
      return ax.pcolormesh(
          x,
          y,
          arr,
          norm=norm,
          **kwargs,
      )

  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      axis_index: int,
      interval: genome.Interval,
  ):
    """Plots the contact map on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    tdata = self._tdata
    assert tdata.interval is not None

    # If an interval is passed, zoom in on that specific sub-interval.
    if interval is not None:
      tdata = tdata.slice_by_interval(interval, match_resolution=True)
      del interval

    arr = tdata.values[:, :, axis_index]
    x = self._get_bin_positions(tdata.interval, self._resolution)

    # We shift the bin edges by half a step since pcolormesh will misalign
    # the x-axis by half a step, since the plot values are centered within each
    # bin, rather than at the bin edges.
    half_bin_width = self._resolution // 2
    x = x + half_bin_width

    # The -1 reverse ordering ensures that contact maps are plotted with
    # the diagonal going down from left to right.
    y = np.arange(arr.shape[0])[::-1]

    if not self._vmin:
      self._vmin = np.min(arr)

    if not self._vmax:
      self._vmax = np.max(arr)

    self._plot_pcolormesh(
        ax=ax,
        x=x,
        y=y,
        arr=arr,
        vmin=self._vmin,
        vmax=self._vmax,
        cmap=self._cmap,
        norm=self._norm,
        **self._kwargs,
    )

    if self._ylabel_template:
      _set_ylabel(ax, self._get_ylabel(axis_index), self._ylabel_horizontal)

  def _get_ylabel(self, axis_index: int) -> str:
    """Returns the y-axis label for the given contact map."""
    row = self._tdata.metadata.iloc[axis_index]
    return self._ylabel_template.format(**row.to_dict())


class ContactMapsDiff(ContactMaps):
  """Component for visualizing contact map differences.

  This component visualizes the difference between two contact maps. It uses
  a diverging red-blue color map with the center white color pinned to a
  value of zero, with negative values being blue and positive values being red.

  The `vmin` and `vmax` parameters control the color scaling of the heatmap.
  Values outside this range will be clipped to `vmin` or `vmax`.
  """

  def __init__(
      self,
      tdata: track_data.TrackData,
      track_height: float = 10.0,
      vmin: float | None = -1.0,
      vmax: float | None = 1.0,
      ylabel_horizontal: bool = True,
      ylabel_template: str = '{name}',
      cmap: matplotlib.colors.LinearSegmentedColormap | str | None = 'RdBu_r',
      max_num_tracks: int = 10,
      **kwargs,
  ):
    """Initializes the `ContactMapsDiff` component.

    Args:
      tdata: The `TrackData` object containing the contact map differences.
      track_height: The height of each contact map.
      vmin: The minimum value for the color scale.
      vmax: The maximum value for the color scale.
      ylabel_horizontal: Whether to make the y-axis labels horizontal.
      ylabel_template: A template for the y-axis labels.
      cmap: The colormap to use for the contact maps.
      max_num_tracks: The maximum number of tracks to plot.
      **kwargs: Additional keyword arguments to pass to the plotting function.
    """
    self._norm = plt_colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    super().__init__(
        tdata=tdata,
        track_height=track_height,
        vmin=vmin,
        vmax=vmax,
        ylabel_horizontal=ylabel_horizontal,
        ylabel_template=ylabel_template,
        cmap=cmap,
        max_num_tracks=max_num_tracks,
        **kwargs,
    )


def _set_ylabel(ax: matplotlib.axes.Axes, ylabel: str, horizontal: bool):
  """Sets the y-axis label.

  Args:
    ax: The matplotlib axis to set the label on.
    ylabel: The label text.
    horizontal: Whether to make the label horizontal.
  """
  if ylabel:
    if horizontal:
      ax.set_ylabel(
          ylabel,
          rotation=0,
          multialignment='center',
          va='center',
          ha='right',
          labelpad=5,
      )
    else:
      ax.set_ylabel(ylabel)


class TranscriptAnnotation(AbstractComponent):
  """Visualizes transcript annotations."""

  def __init__(
      self,
      transcripts: Sequence[transcript_utils.Transcript],
      adaptive_fig_height: bool = True,
      fig_height: float = 1.0,
      transcript_style: plot_transcripts.TranscriptStyle = (
          plot_transcripts.TranscriptStylePreset.MINIMAL.value
      ),
      plot_labels_once: bool = True,
      label_name: str = 'gene_name',
      **kwargs,
  ):
    """Initializes the `TranscriptAnnotation` component.

    Args:
      transcripts: A sequence of `Transcript` objects to visualize.
      adaptive_fig_height: Whether to adjust the figure height based on the
        number of transcripts.
      fig_height: The base figure height.
      transcript_style: The style to use for plotting transcripts. The options
        are defined in `plot_transcripts.TranscriptStylePreset`.
      plot_labels_once: Whether to plot labels only once per transcript.
      label_name: The attribute of the transcript to use for labels.
      **kwargs: Additional keyword arguments to pass to the plotting function.
    """
    self._transcripts = transcripts
    self._adaptive_fig_height = adaptive_fig_height
    self._fig_height = fig_height
    self._kwargs = kwargs
    self._kwargs['label_name'] = label_name
    self._kwargs['transcript_style'] = transcript_style
    self._kwargs['plot_labels_once'] = plot_labels_once

    self._num_transcripts = len(self._transcripts)
    # TODO(b/377291518): adaptive fig height should in theory scale with the
    # number of transcripts in the sub-interval, not the total number of
    # transcripts passed, but this is a bit tricky to implement in the code and
    # this approach seems to work well enough for now.
    if self._adaptive_fig_height:
      self._fig_height = max(0.05 * self._num_transcripts * self._fig_height, 1)

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._fig_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return 1

  def plot_ax(
      self, ax: matplotlib.axes.Axes, axis_index: int, interval: genome.Interval
  ):
    """Plots the transcript annotations on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    # Update transcripts to only those overlapping interval.
    transcripts = [
        t for t in self._transcripts if t.transcript_interval.overlaps(interval)
    ]
    ax.set_yticklabels([])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    plot_transcripts.plot_transcripts(ax, transcripts, interval, **self._kwargs)


class SeqLogo(AbstractComponent):
  """Visualizes a sequence logo."""

  def __init__(
      self,
      scores: Float32[np.ndarray, 'S A'],
      scores_interval: genome.Interval,
      fig_height: float = 1.0,
      alphabet: str = 'ACGT',
      max_width: int = 1000,
      ylabel: str = '',
      ylabel_horizontal: bool = True,
      ylim: tuple[float, float] | None = None,
      **kwargs,
  ):
    """Initializes the `SeqLogo` component.

    Args:
      scores: A numpy array of shape (sequence_length, alphabet_size) containing
        the sequence logo scores.
      scores_interval: The genomic interval corresponding to the scores.
      fig_height: The height of the figure.
      alphabet: The alphabet used in the sequence logo.
      max_width: The maximum width of the sequence logo to plot.
      ylabel: An optional label for the y-axis.
      ylabel_horizontal: Whether to make the y-axis label horizontal.
      ylim: An optional range to set for the y-axis.
      **kwargs: Additional keyword arguments to pass to the plotting function.
    """
    self._scores = scores
    self._scores_interval = scores_interval
    self._fig_height = fig_height
    self._alphabet = alphabet
    self._max_width = max_width
    self._ylabel = ylabel
    self._ylabel_horizontal = ylabel_horizontal
    self._ylim = ylim
    self._kwargs = kwargs

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._fig_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return 1

  def plot_ax(
      self, ax: matplotlib.axes.Axes, axis_index: int, interval: genome.Interval
  ):
    """Plots the sequence logo on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    intersection = self._scores_interval.intersect(interval)
    if intersection is None or intersection.width > self._max_width:
      return
    relative_start = intersection.start - self._scores_interval.start
    scores = self._scores[
        relative_start : (relative_start + intersection.width)
    ]

    plot_lib.seqlogo(
        scores,
        ax=ax,
        alphabet=self._alphabet,
        start=intersection.start,
        one_based=False,
        **self._kwargs,
    )

    _set_ylabel(ax, self._ylabel, self._ylabel_horizontal)
    if self._ylim is not None:
      ax.set_ylim(self._ylim)


class Sashimi(AbstractComponent):
  """Visualizes splice junctions as a Sashimi plot."""

  def __init__(
      self,
      junction_track: junction_data.JunctionData,
      fig_height: float = 1.0,
      filter_threshold: float | None = None,
      ylabel_template: str = '{name}',
      ylabel_horizontal: bool = True,
      annotate_counts: bool = True,
      normalize_values: bool = True,
      interval_contained: bool = True,
      rng: np.random.Generator | None = None,
  ):
    """Initializes the `Sashimi` component.

    Args:
      junction_track: A `JunctionData` object to visualize.
      fig_height: The height of the figure.
      filter_threshold: The minimum value for a junction to be included in the
        plot. This is typically based on the normalized read count. If None,
        filter out junction values below 5% of the maximum value.
      ylabel_template: A template for the y-axis labels.
      ylabel_horizontal: Whether to make the y-axis label horizontal.
      annotate_counts: Whether to annotate the junctions with read counts.
      normalize_values: Whether to normalize the values to a constant sum.
      interval_contained: Whether to only plot junctions contained in the
        interval.
      rng: Optional random number generator to use for jittering junction paths.
        If unset will use NumPy's default random number generator.
    """
    if normalize_values:
      self._junction_track = junction_track.normalize_values()
    else:
      self._junction_track = junction_track
    self._fig_height = fig_height
    self._filter_threshold = filter_threshold
    self._ylabel_template = ylabel_template
    self._ylabel_horizontal = ylabel_horizontal
    self._annotate_counts = annotate_counts
    self._interval_contained = interval_contained
    self._rng = rng or np.random.default_rng()

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._fig_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    # Metadata for JunctionData do not have strand information.
    # Strand information is in JunctionData.intervals.
    return self._junction_track.num_tracks * len(
        self._junction_track.possible_strands
    )

  def _get_strand_and_metadata_index(self, axis_index: int) -> tuple[str, int]:
    """Returns the strand and metadata index for the given axis index."""
    if len(self._junction_track.possible_strands) == 1:
      strand = self._junction_track.possible_strands[0]
      metadata_index = axis_index
    else:
      strand = '+' if axis_index % 2 == 0 else '-'
      metadata_index = axis_index // 2
    return strand, metadata_index

  def plot_ax(
      self, ax: matplotlib.axes.Axes, axis_index: int, interval: genome.Interval
  ):
    """Plots the Sashimi plot on the given axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    strand, metadata_index = self._get_strand_and_metadata_index(axis_index)
    track_name = self._junction_track.metadata.iloc[metadata_index]['name']
    junction_track = self._junction_track.intersect_with_interval(interval)
    junctions = junction_data.get_junctions_to_plot(
        predictions=junction_track,
        strand=strand,
        name=track_name,
        k_threshold=self._filter_threshold,
    )
    if self._interval_contained:
      junctions = [j for j in junctions if interval.contains(j)]
    else:
      junctions = [j for j in junctions if j.overlaps(interval)]

    plot_lib.sashimi_plot(
        junctions,
        ax=ax,
        interval=interval,
        filter_threshold=0,
        annotate_counts=self._annotate_counts,
        rng=self._rng,
    )
    ax.set_yticklabels([])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if self._ylabel_template:
      _set_ylabel(ax, self._get_ylabel(axis_index), self._ylabel_horizontal)

  def _get_ylabel(self, axis_index: int) -> str:
    """Returns the y-axis label for the given axis index."""
    strand, metadata_index = self._get_strand_and_metadata_index(axis_index)
    row = self._junction_track.metadata.iloc[metadata_index]
    row = row.to_dict()
    row['strand'] = strand
    return self._ylabel_template.format(**row)


class EmptyComponent(AbstractComponent):
  """An empty plotting component."""

  def __init__(self, fig_height: float = 1.0):
    """Initializes the `EmptyComponent`.

    Args:
      fig_height: The height of the figure.
    """
    self._fig_height = fig_height

  def get_ax_height(self, axis_index: int) -> float:
    """Returns the height of the axis."""
    return self._fig_height

  @property
  def num_axes(self) -> int:
    """Returns the number of matplotlib axes required by the component."""
    return 1

  def plot_ax(
      self, ax: matplotlib.axes.Axes, axis_index: int, interval: genome.Interval
  ):
    """Plot an empty axis, removing all labels and spines from the axis.

    Args:
      ax: The matplotlib axis to plot on.
      axis_index: The index of the axis.
      interval: The genomic interval to plot.
    """
    ax.set_yticklabels([])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)


class AbstractAnnotation(abc.ABC):
  """Abstract base class for plot annotations.

  Annotations are visual elements that can be added to plots to highlight
  specific features or regions. This class defines the common interface
  for all annotations.

  Attributes:
    annotations: A sequence of `Variant` or `Interval` objects representing the
      annotations.
    colors: An optional string or sequence of strings specifying the colors of
      the annotations.
    labels: An optional sequence of strings to use as labels for the
      annotations.
    use_default_labels: Whether to use default labels for the annotations if
      `labels` is not provided.
  """

  def __init__(
      self,
      annotations: Sequence[genome.Variant] | Sequence[genome.Interval],
      colors: str | Sequence[str] | None,
      labels: Sequence[str] | None,
      use_default_labels: bool,
  ):
    """Initializes the `AbstractAnnotation` class.

    Args:
      annotations: A sequence of `Variant` or `Interval` objects.
      colors: An optional string or sequence of strings specifying colors.
      labels: An optional sequence of strings to use as labels.
      use_default_labels: Whether to use default labels if `labels` is not
        provided.

    Raises:
      ValueError: If the length of `colors` or `labels` does not match the
        length of `annotations`.
    """
    self._annotations = annotations
    self._colors = colors
    self._labels = labels
    self._use_default_labels = use_default_labels

    # Pre-processing / validation of inputs.
    num_annotations = len(self._annotations)
    if (self._colors is not None) and (not isinstance(self._colors, str)):
      if len(self._colors) != num_annotations:
        raise ValueError(
            'Colors must have the same length as intervals/variants or just'
            ' a single color string.'
        )
    if self._labels is not None:
      if len(self._labels) != num_annotations:
        raise ValueError(
            'Labels must have the same length as intervals/variants.'
        )

  @abc.abstractmethod
  def plot_ax(
      self, ax: matplotlib.axes.Axes, interval: genome.Interval, hspace: float
  ):
    """Adds the annotation to an individual axis.

    Args:
      ax: The matplotlib axis to add the annotation to.
      interval: The genomic interval to plot.
      hspace: The vertical space between subplots.
    """
    raise NotImplementedError

  @abc.abstractmethod
  def plot_labels(
      self,
      ax: matplotlib.axes.Axes,
      interval: genome.Interval,
      label_height_factor: float,
  ):
    """Adds labels for the annotation to an axis.

    Args:
      ax: The matplotlib axis to add the labels to.
      interval: The genomic interval to plot.
      label_height_factor: A scaling factor for the label height.
    """
    raise NotImplementedError

  @property
  def is_variant(self) -> bool:
    """Returns True if the annotation is a variant annotation."""
    return isinstance(self._annotations[0], genome.Variant)

  @property
  def has_labels(self) -> bool:
    """Returns True if the annotation has labels."""
    return (self._labels is not None) | (
        self.is_variant and self._use_default_labels
    )

  def add_label(
      self,
      ax: matplotlib.axes.Axes,
      label_x_position: float,
      label: str,
      angle: float,
      label_height_factor: float,
      label_position: str = 'left',
  ):
    """Adds a single angled label to an axis.

    Args:
      ax: The matplotlib axis to add the label to.
      label_x_position: The x position of the label.
      label: The label text.
      angle: The angle of the label.
      label_height_factor: A scaling factor for the label height.
      label_position: The (horizontal) placement of the label, relative to the x
        position. Can be any position string accepted by the horizontalalignment
        argument of matplotlib.axes.Axes.text.
    """
    ylims = ax.get_ylim()
    label_height = ylims[0] + label_height_factor * np.diff(ylims)[0]
    ax.text(
        label_x_position,
        label_height,
        label,
        color='black',
        fontsize=10,
        rotation=angle,
        ha=label_position,
        va='bottom',
    )
    ax.axvline(
        label_x_position, ymax=label_height * 0.95, color='black', alpha=0.1
    )


class IntervalAnnotation(AbstractAnnotation):
  """Visualizes intervals as rectangles across all plot components.

  A rectangle is drawn for each interval and overlaid on top of the final plot,
  spanning all plot components.
  """

  def __init__(
      self,
      intervals: Sequence[genome.Interval],
      colors: str | Sequence[str] = 'darkgray',
      alpha: float = 0.2,
      labels: Sequence[str] | None = None,
      use_default_labels: bool = True,
      label_angle: float = 15,
  ):
    """Initializes the `IntervalAnnotation` class.

    Args:
      intervals: A sequence of `Interval` objects to annotate.
      colors: An optional string or sequence of strings specifying the colors of
        the interval annotation.
      alpha: The transparency of the interval annotation.
      labels: An optional sequence of strings to use as labels for the
        intervals.
      use_default_labels: Whether to use default labels for the intervals if
        `labels` is not provided.
      label_angle: The angle of the interval labels.
    """
    super().__init__(intervals, colors, labels, use_default_labels)
    self._label_angle = label_angle
    self._alpha = alpha
    self._intervals = intervals

  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      interval: genome.Interval,
      hspace: float = 0.0,
  ):
    """Adds the interval annotation to an individual axis.

    Args:
      ax: The matplotlib axis to add the annotation to.
      interval: The genomic interval to plot.
      hspace: The vertical space between subplots.
    """
    for i, interval_i in enumerate(self._intervals):
      if isinstance(self._colors, str):
        color = self._colors
      else:
        color = self._colors[i]
      # Only plot the piece of the annotation that intersects with the plotting
      # interval.
      intersection = interval_i.intersect(interval)
      if intersection is None:
        continue
      ax.axvspan(
          interval_i.start,
          interval_i.end,
          # Set y-maximum to be the top of the axis, including hspace.
          ymax=(1 + hspace) * 1.03,
          alpha=self._alpha,
          facecolor=color,
          # Set edgecolor to None for intervals to avoid horizongal lines
          # between axes, but keep it for variants. As variants are typically
          # a very thin rectangle, removing the edges results in the rectangle
          # not being visible.
          edgecolor=None,
          clip_on=False,
      )

  def plot_labels(
      self,
      ax: matplotlib.axes.Axes,
      interval: genome.Interval,
      label_height_factor: float,
  ):
    """Adds interval labels to an axis.

    Args:
      ax: The matplotlib axis to add the labels to.
      interval: The genomic interval to plot.
      label_height_factor: A scaling factor for the label height.
    """
    # Only add labels if they are provided.
    if self.has_labels:
      for i, interval_i in enumerate(self._intervals):
        label = self._labels[i]
        # Place label in the middle of the rectangle.
        # Only plot the piece of the annotation that intersects with the
        # plotting interval.
        intersection = interval_i.intersect(interval)
        if intersection is None:
          continue

        self.add_label(
            ax,
            label_x_position=np.mean((interval_i.start, interval_i.end)),
            label=label,
            angle=self._label_angle,
            label_height_factor=label_height_factor,
        )


class VariantAnnotation(AbstractAnnotation):
  """Visualizes variants as thin line-like rectangles across plot components."""

  def __init__(
      self,
      variants: Sequence[genome.Variant],
      colors: str | Sequence[str] = 'orange',
      alpha: float = 0.8,
      labels: Sequence[str] | None = None,
      use_default_labels: bool = True,
      label_angle: float = 15,
      label_position: str = 'left',
  ):
    """Initializes the `VariantAnnotation` class.

    Args:
      variants: A sequence of `Variant` objects to annotate.
      colors: An optional string or sequence of strings specifying the colors of
        the variant annotation.
      alpha: The transparency of the variant annotation.
      labels: An optional sequence of strings to use as labels for the variants.
      use_default_labels: Whether to use default labels for the variants if
        `labels` is not provided.
      label_angle: The angle of the variant labels.
      label_position: The (horizontal) placement of the variant label, relative
        to the variant position. Can be any position string accepted by the
        horizontalalignment argument of matplotlib.axes.Axes.text.
    """
    super().__init__(variants, colors, labels, use_default_labels)
    self._label_angle = label_angle
    self._alpha = alpha
    self._variants = variants
    self._label_position = label_position

  def plot_ax(
      self,
      ax: matplotlib.axes.Axes,
      interval: genome.Interval,
      hspace: float = 0.0,
  ):
    """Adds a variant annotation to an individual axis.

    Args:
      ax: The matplotlib axis to add the annotation to.
      interval: The genomic interval to plot.
      hspace: The vertical space between subplots.
    """
    for i, variant in enumerate(self._variants):
      if isinstance(self._colors, str):
        color = self._colors
      else:
        color = self._colors[i]
      interval_i = variant.reference_interval
      # Only plot the piece of the annotation that intersects with the plotting
      # interval.
      intersection = interval_i.intersect(interval)
      if intersection is None:
        continue
      ax.axvspan(
          interval_i.start,
          interval_i.end,
          # Set y-maximum to be the top of the axis, including hspace.
          ymax=(1 + hspace) * 1.03,
          alpha=self._alpha,
          facecolor=color,
          # Set edgecolor to None for intervals to avoid horizongal lines
          # between axes, but keep it for variants. As variants are typically
          # a very thin rectanle, removing the edges results in the rectangle
          # not being visible.
          edgecolor=color,
          clip_on=False,
      )

  def plot_labels(
      self,
      ax: matplotlib.axes.Axes,
      interval: genome.Interval,
      label_height_factor: float,
  ):
    """Adds variant labels to an axis.

    Args:
      ax: The matplotlib axis to add the labels to.
      interval: The genomic interval to plot.
      label_height_factor: A scaling factor for the label height.
    """
    # Only add labels if they are provided.
    if self.has_labels:
      for i, variant in enumerate(self._variants):
        interval_i = variant.reference_interval
        # Using truncated string method for genome.Variant class to get default
        # labels for variants.
        label = (
            variant.as_truncated_str(max_length=20)
            if self._use_default_labels
            else self._labels[i]
        )
        # Place label in the middle of the rectangle.
        # Only plot the piece of the annotation that intersects with the
        # plotting interval.
        intersection = interval_i.intersect(interval)
        if intersection is None:
          continue

        self.add_label(
            ax,
            label_x_position=np.mean((interval_i.start, interval_i.end)),
            label=label,
            angle=self._label_angle,
            label_height_factor=label_height_factor,
            label_position=self._label_position,
        )
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from absl.testing import parameterized
from alphagenome.data import genome
from alphagenome.data import junction_data
from alphagenome.data import track_data
from alphagenome.data import transcript as transcript_utils
from alphagenome.visualization import plot_components
import matplotlib
import numpy as np
import pandas as pd


_ATAC_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar', 'baz', 'buz', 'fux'],
        strand=['.'] * 5,
        padding=[False] * 5,
    )
)

_CONTACT_MAP_METADATA = pd.DataFrame(
    dict(
        name=['H1', 'HFF'],
        strand=['.'] * 2,
        padding=[False] * 2,
    )
)

_RNA_SEQ_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'boo', 'bar', 'far'],
        strand=['.'] * 4,
        padding=[False] * 4,
    )
)

_SPLICING_METADATA = pd.DataFrame(
    dict(
        name=['foo', 'bar'],
        ontology_curie=['ontology_curie_1', 'ontology_curie_2'],
        padding=[False] * 2,
    )
)


class PlotComponentsTest(parameterized.TestCase):

  @parameterized.parameters([
      dict(subinterval=genome.Interval('chr1', 100, 4196), logo_ylim=[0, 1]),
      dict(subinterval=genome.Interval('chr1', 0, 2**20), logo_ylim=None),
  ])
  def test_track_component(self, subinterval, logo_ylim):
    interval = genome.Interval('chr1', 0, 2**20)

    # Mock 1D track data.
    atac_values = np.stack(
        [np.arange(interval.width) * 0.0001] * len(_ATAC_METADATA), axis=1
    ).astype(np.float32)
    atac_tdata = track_data.TrackData(
        values=atac_values,
        metadata=_ATAC_METADATA,
        interval=interval,
        resolution=1,
    )

    rna_seq_values_ref = np.stack(
        [np.arange(interval.width) * 0.0001] * len(_RNA_SEQ_METADATA), axis=1
    ).astype(np.float32)
    rna_seq_tdata_ref = track_data.TrackData(
        values=rna_seq_values_ref,
        metadata=_RNA_SEQ_METADATA,
        interval=interval,
        resolution=1,
    )
    # Mimic the case where the ALT allele increases expression by 50%.
    rna_seq_values_alt = rna_seq_values_ref * 1.5
    rna_seq_tdata_alt = track_data.TrackData(
        values=rna_seq_values_alt,
        metadata=_RNA_SEQ_METADATA,
        interval=interval,
        resolution=1,
    )

    # Mock contact maps.
    contact_maps_shape = (
        interval.width // 2048,
        interval.width // 2048,
        len(_CONTACT_MAP_METADATA),
    )

    contact_maps_1 = track_data.TrackData(
        values=np.random.normal(0, 1, contact_maps_shape).astype(np.float32),
        metadata=_CONTACT_MAP_METADATA,
        interval=interval,
        resolution=2048,
    )

    contact_maps_2 = track_data.TrackData(
        values=contact_maps_1.values * 0.5,
        metadata=_CONTACT_MAP_METADATA,
        interval=interval,
        resolution=2048,
    )
    contact_maps_diff = track_data.TrackData(
        values=contact_maps_1.values - contact_maps_2.values,
        metadata=_CONTACT_MAP_METADATA,
        interval=interval,
        resolution=2048,
    )

    # Mock contribution scores.
    contrib = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        * (interval.width // 4)
    ).astype(np.float32)

    # Get actual transcripts.
    transcripts = [
        transcript_utils.Transcript(
            exons=[genome.Interval('chr1', 0, 100)], info=dict(gene_name='gene')
        )
    ]

    # Mock junctions.
    junctions = np.array([
        genome.Junction('chr1', 102, 108, '+'),
        genome.Junction('chr1', 80, 100, '+'),
        genome.Junction('chr1', 104, 108, '+'),
        genome.Junction('chr1', 110, 120, '+'),
    ])
    junctions = junction_data.JunctionData(
        junctions,
        values=np.zeros((4, 2), dtype=np.float32),
        metadata=_SPLICING_METADATA,
    )

    # Mock variants within subinterval to annotate.
    annotated_variants = [
        genome.Variant(
            chromosome=subinterval.chromosome,
            position=pos,
            reference_bases='A',
            alternate_bases='G',
        )
        for pos in (
            subinterval.start
            + subinterval.width / np.array([2, 3, 10], dtype=np.float32)
        )
    ]

    # Mock intervals  within subinterval to annotate.
    annotated_intervals = [
        interval.resize(int(interval.width // 10)),
        interval.resize(int(interval.width // 100)).shift(
            -int(interval.width // 10)
        ),
    ]
    annotated_intervals_labels = [
        f'my_interval_{i+1}' for i in range(len(annotated_intervals))
    ]

    fig = plot_components.plot(
        [
            plot_components.TranscriptAnnotation(transcripts, fig_height=3),
            plot_components.TranscriptAnnotation(
                transcripts, adaptive_fig_height=False
            ),
            plot_components.TranscriptAnnotation(
                transcripts, adaptive_fig_height=True, fig_height=1
            ),
            plot_components.Sashimi(junctions),
            plot_components.Tracks(atac_tdata, filled=False, linestyle='--'),
            plot_components.Tracks(atac_tdata, filled=True),
            plot_components.Tracks(atac_tdata, shared_y_scale=True),
            plot_components.Tracks(atac_tdata, shared_y_scale=False),
            plot_components.Tracks(
                rna_seq_tdata_ref, cmap='viridis', truncate_cmap=True
            ),
            plot_components.Tracks(
                rna_seq_tdata_ref, cmap='Set2', truncate_cmap=False
            ),
            plot_components.OverlaidTracks(
                {'REF': rna_seq_tdata_ref, 'ALT': rna_seq_tdata_alt}
            ),
            plot_components.OverlaidTracks(
                {'REF': rna_seq_tdata_ref, 'ALT': rna_seq_tdata_alt},
                colors={'REF': 'blue', 'ALT': 'red'},
            ),
            plot_components.OverlaidTracks(
                {'REF': rna_seq_tdata_ref, 'ALT': rna_seq_tdata_alt},
                cmap='Set2',
                ylabel_template='{name}',
            ),
            plot_components.ContactMaps(
                tdata=contact_maps_1, cmap=matplotlib.pyplot.get_cmap('autumn')
            ),
            plot_components.ContactMapsDiff(
                tdata=contact_maps_diff,
            ),
            plot_components.SeqLogo(
                contrib,
                subinterval,
                ylabel='contribution scores',
                ylim=logo_ylim,
            ),
        ],
        interval=subinterval,
        annotations=[
            plot_components.IntervalAnnotation(
                annotated_intervals,
                labels=annotated_intervals_labels,
                colors='darkgray',
            ),
            plot_components.VariantAnnotation(
                annotated_variants, use_default_labels=True, colors='purple'
            ),
        ],
    )
    self.assertIsInstance(fig, matplotlib.figure.Figure)


if __name__ == '__main__':
  absltest.main()
# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Visualize transcripts/gene annotation in matplotlib."""

from collections.abc import Sequence
import dataclasses
import enum
import math
from typing import Any

from alphagenome.data import genome
from alphagenome.data import transcript as transcript_utils
import intervaltree
import matplotlib as mpl
import matplotlib.pyplot as plt


@dataclasses.dataclass
class TranscriptStyle:
  """Style specification for a transcript plot.

  CDS = protein coding sequence.
  UTR = untranslated region.

  Attributes:
    cds_height: CDS height.
    utr_height: UTR height.
    cds_color: CDS color.
    utr5_color: 5' UTR color.
    utr3_color: 3' UTR color.
    first_noncoding_exon_color: Color of the first non-coding exon. This helps
      to indicate transcript directionality.
    label_color: Label color.
    xlim_pad: Controls amount of whitespace on the region flanks.
  """

  cds_height: float
  utr_height: float
  cds_color: str
  utr5_color: str
  utr3_color: str
  first_noncoding_exon_color: str
  label_color: str
  xlim_pad: float


class TranscriptStylePreset(enum.Enum):
  """Style enum for transcript plots.

  Attributes:
    STANDARD: Standard transcript style.
    MINIMAL: Minimal transcript style.
  """

  STANDARD = TranscriptStyle(
      cds_height=0.7,
      utr_height=0.35,
      cds_color='#7f7f7f',  # Grey from tab10 palette.
      utr5_color='#ff7f0e',  # Orange.
      utr3_color='#1f77b4',  # Blue.
      first_noncoding_exon_color='#2ca02c',  # Green.
      label_color='#7f7f7f',
      xlim_pad=0.01,
  )

  MINIMAL = TranscriptStyle(
      cds_height=0.4,
      utr_height=0.22,
      cds_color='black',
      utr5_color='black',
      utr3_color='black',
      # TODO(b/377291432): find a nice way of specifying strand orientation.
      first_noncoding_exon_color='black',
      label_color='black',
      xlim_pad=0.05,
  )


def plot_transcripts(
    ax: plt.Axes,
    transcripts: Sequence[transcript_utils.Transcript],
    interval: genome.Interval,
    zero_origin: bool = False,
    label_name: str | None = None,
    transcript_style: TranscriptStyle = TranscriptStylePreset.STANDARD.value,
    plot_labels_once: bool = False,
    **kwargs,
) -> mpl.figure.Figure:
  """Plot transcripts.

  Loops over each transcript in `transcripts` and calls `draw_transcript`.

  Args:
    ax: Matplotlib axis onto which to plot transcript annotations.
    transcripts: Sequence of transcripts returned by a
      transcript.TranscriptExtractor.
    interval: Genomic interval at which to visualize the transcripts.
    zero_origin: If True, the beginning of the interval will start with 0.
    label_name: Which label in transcript.info to draw next to the transcript.
    transcript_style: specification of transcript styling details.
    plot_labels_once: If True, labels will only be plotted once.
    **kwargs: kwargs passed to draw_transcript.

  Returns:
    Matplotlib figure object.
  """
  if not transcripts:
    return

  # Slightly pad x limits for nicer spacing, and shift x axis limits if needed.
  shift = -interval.start if zero_origin else 0
  xlim_pad = interval.width * transcript_style.xlim_pad
  ax.set_xlim(
      [interval.start + shift - xlim_pad, interval.end + shift + xlim_pad]
  )

  # Get typical label width and transcript heights.
  text_width = _get_text_width(transcripts[0].info[label_name], ax=ax)
  heights = _get_placement_heights(
      transcripts, extend_fraction=1.0, front_padding=text_width
  )

  labels_already_drawn = []
  for transcript in transcripts:
    # Add transcript labels.
    if label_name is not None:
      label = transcript.info[label_name]
    else:
      label = None

    draw_transcript(
        ax=ax,
        transcript=transcript,
        interval=interval,
        y=heights[transcript.transcript_id],
        cds_height=transcript_style.cds_height,
        utr_height=transcript_style.utr_height,
        cds_color=transcript_style.cds_color,
        utr5_color=transcript_style.utr5_color,
        utr3_color=transcript_style.utr3_color,
        first_noncoding_exon_color=transcript_style.first_noncoding_exon_color,
        label_color=transcript_style.label_color,
        shift=shift,
        label=None
        if (label in labels_already_drawn and plot_labels_once)
        else label,
        **kwargs,
    )

    labels_already_drawn.append(label)

  ax.set_ylim([min(heights.values()) - 1, max(heights.values()) + 1])


def draw_transcript(
    ax: plt.Axes,
    transcript: transcript_utils.Transcript,
    interval: genome.Interval,
    y: float,
    cds_height: float = 0.7,
    utr_height: float = 0.35,
    cds_color: str = '#7f7f7f',  # Grey from tab10 palette.
    utr5_color: str = '#ff7f0e',  # Orange.
    utr3_color: str = '#1f77b4',  # Blue.
    first_noncoding_exon_color: str = '#2ca02c',  # Green.
    shift: int = 0,
    label: str | None = None,
    label_color: str = '#7f7f7f',
    **kwargs,
) -> None:
  """Draw an individual transcript as rectangular components on an axis.

  CDS = protein coding sequence.
  UTR = untranslated region.

  This function is used by `plot_transcripts`.

  Args:
    ax: Matplotlib axis onto which to draw the transcript.
    transcript: Transcript to draw.
    interval: Genomic interval at which to visualize the transcript.
    y: Vertical position at which to draw the transcript.
    cds_height: CDS height.
    utr_height: UTR height.
    cds_color: CDS color in hex string format.
    utr5_color: 5' UTR color in hex string format.
    utr3_color: 3' UTR color  in hex string format.
    first_noncoding_exon_color: Color of the first non-coding exon. This helps
      to indicate transcript directionality. Hex string format.
    shift: X-axis shift.
    label: Optional label to draw next to the transcript.
    label_color: Label color.
    **kwargs: Additional keyword arguments passed to matplotlib plotting
      functions.
  """
  ax.set_yticklabels([])
  ax.set_yticks([])

  def draw_exons_and_introns(exons, color, exon_height):
    if not exons:
      return
    # 1. Draw all exons.
    for exon in exons:
      # TODO: b/377291432 - Skip drawing an exon if it will be drawn below
      # separately to avoid overlap if alpha<1 and overlaps in vector format.
      draw_interval(
          ax=ax,
          interval=exon,
          y=y,
          shift=shift,
          height=exon_height,
          color=color,
          **kwargs,
      )

    # 2. Draw all introns.
    for intron in transcript_utils.Transcript(exons).introns:
      ax.plot([intron.start, intron.end], [y, y], color=color, linewidth=0.5)
      # Draw max_num_arrows arrows, at least one arrow per intron.
      intron_to_interval_fraction = intron.width / interval.width
      # If this fraction is too small we do not draw arrow
      if intron_to_interval_fraction < 0.01:
        continue
      max_num_arrows = 10
      num_arrows = min(
          math.ceil(intron_to_interval_fraction * max_num_arrows),
          max_num_arrows,
      )
      space = intron.width // num_arrows

      for i in range(num_arrows):
        arrow_start = intron.start - space // 2 + i * space
        # Arrows are at most 10bp from the exons.
        if (
            arrow_start + space - 10 > interval.end
            or arrow_start < interval.start + 10
        ):
          continue
        style = '<-' if transcript.is_negative_strand else '->'
        ax.annotate(
            '',
            xy=(arrow_start + space, y),
            xytext=(arrow_start + space - 0.001, y),
            arrowprops=dict(
                arrowstyle=f'{style},head_width=0.3', linewidth=0.5, color=color
            ),
        )

  # First draw all exons and introns with UTR height.
  draw_exons_and_introns(
      transcript.exons, color=cds_color, exon_height=utr_height
  )
  draw_interval(
      ax=ax,
      interval=transcript.exons[0],
      y=y,
      shift=shift,
      label=label,
      height=utr_height,
      color=cds_color,
      label_color=label_color,
      **kwargs,
  )

  # Draw the first non-coding exon with a special color.
  first_exon_index = 0 if transcript.is_negative_strand else -1
  draw_interval(
      ax=ax,
      interval=transcript.exons[first_exon_index],
      y=y,
      height=utr_height,
      shift=shift,
      color=first_noncoding_exon_color,
      **kwargs,
  )

  # Add UTRs for coding transcripts.
  if transcript.cds is not None:
    draw_exons_and_introns(
        transcript.utr5, color=utr5_color, exon_height=utr_height
    )
    draw_exons_and_introns(
        transcript.cds, color=cds_color, exon_height=cds_height
    )
    draw_exons_and_introns(
        transcript.utr3, color=utr3_color, exon_height=utr_height
    )


def draw_interval(
    ax: plt.Axes,
    interval: genome.Interval,
    y: float,
    label: str | None = None,
    height: float = 0.5,
    shift: int = 0,
    label_color: str = '#7f7f7f',
    **kwargs,
):
  """Draw rectangle patch on the axis given a genomic interval.

  Args:
    ax: Matplotlib axis onto which to draw the interval.
    interval: Genomic interval to draw.
    y: Vertical position at which to draw the interval.
    label: Optional label to draw next to the interval.
    height: Height of the interval.
    shift: X-axis shift.
    label_color: Label color in hex string format.
    **kwargs: Additional keyword arguments passed to matplotlib plotting
      functions.
  """
  xy = (interval.start + shift, y - height / 2)
  ax.add_patch(
      mpl.patches.Rectangle(
          xy=xy,
          width=interval.width,
          height=height,
          clip_on=True,
          linewidth=0,
          **kwargs,
      )
  )

  # Add center-aligned text label.
  if label is not None:
    ax.text(
        x=max(xy[0], ax.get_xlim()[0]),
        y=y,
        s=label,
        color=label_color,
        horizontalalignment='right',
        verticalalignment='center',
    )


def _get_placement_heights(
    transcripts: Sequence[transcript_utils.Transcript],
    extend_fraction: float = 1.0,
    front_padding: float = 0.0,
) -> dict[Any, int]:
  """Get heights at which to place the transcripts."""
  # TODO: b/376672690 - Implement simpler packing algorithm.
  levels = [intervaltree.IntervalTree()]
  # Sort transcripts by length and start placing longest transcripts first.
  sorted_transcripts = sorted(
      transcripts, key=lambda x: x.transcript_interval.width, reverse=True
  )
  transcript_levels = {}
  for transcript in sorted_transcripts:
    placed = False
    level_idx = 0
    while not placed:
      if level_idx >= len(levels):
        levels.append(intervaltree.IntervalTree())
      if levels[level_idx].overlaps(
          transcript.transcript_interval.start - front_padding,
          transcript.transcript_interval.end,
      ):
        # Overlaps an existing interval -> increase the level.
        level_idx += 1
      else:
        # Doesn't overlap. Remember the interval.
        levels[level_idx].addi(
            transcript.transcript_interval.start - front_padding,
            int(transcript.transcript_interval.end * extend_fraction),
        )
        transcript_levels[transcript.transcript_id] = level_idx
        placed = True
  return {
      transcript_id: len(levels) - 1 - level_idx
      for transcript_id, level_idx in transcript_levels.items()
  }


def _get_text_width(label: str, ax: plt.Axes, **kwargs) -> float:
  """Get text width in data coordinates."""
  text = ax.text(0, 0, label, **kwargs)
  plt.gcf().canvas.draw()
  bb = text.get_window_extent().transformed(ax.transData.inverted())
  text.remove()  # Remove text.
  return bb.x1 - bb.x0
