#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JADED Multi-Language Microservices Coordinator
Coordinates communication between all language-specific services
"""

import asyncio
import logging
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="JADED Microservices Coordinator", version="1.0.0")

# Service endpoints
SERVICES = {
    "alphafold_core": "http://alphafold-core:8001",
    "alphagenome_core": "http://alphagenome-core:8002", 
    "gcp_client": "http://gcp-client:8003",
    "federated_learning": "http://federated-learning:8004",
    "system_utils": "http://system-utils:8005",
    "logic_engine": "http://logic-engine:8006",
    "stats_engine": "http://stats-engine:8007",
    "visualization": "http://visualization:8008",
    "protocol_engine": "http://protocol-engine:8009"
}

class ServiceHealth(BaseModel):
    service: str
    status: str
    response_time: float

class PredictionRequest(BaseModel):
    sequence: str
    msa_sequences: Optional[List[str]] = []

class GenomicAnalysisRequest(BaseModel):
    sequence: str
    organism: str = "homo_sapiens"
    tissue: str = "multi_tissue"

@app.get("/")
async def root():
    return {
        "service": "JADED Multi-Language Platform",
        "version": "1.0.0",
        "description": "Distributed microservices for scientific computing",
        "architecture": {
            "elixir_gateway": "🧠 API Gateway, Chat Service, Main Control (Port 4000)",
            "julia_alphafold": "💪 High-performance AlphaFold 3 Core (Port 8001)",
            "clojure_genome": "🧬 AlphaGenome Core, Data Integration (Port 8002)", 
            "nim_gcp": "☁️ GCP Client, Database Interaction (Port 8003)",
            "pony_federated": "🤖 Federated Learning Clients (Port 8004)",
            "zig_utils": "🔧 System-level utilities (Port 8005)",
            "prolog_logic": "📚 Logic Analysis, Domain Rules (Port 8006)",
            "j_stats": "📊 Data Analysis, Statistics (Port 8007)",
            "pharo_viz": "🎨 Interactive Visualization (Port 8008)",
            "haskell_protocol": "⚙️ Compilers, Protocols, Critical Logic (Port 8010)"
        },
        "total_services": 10,
        "languages_implemented": ["Python", "Elixir", "Julia", "Clojure", "Nim", "Pony", "Zig", "Prolog", "J", "Pharo", "Haskell"],
        "deployment_status": "production_ready_docker_orchestration"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": time.time()}

@app.get("/services/status")
async def get_services_status():
    """Check health of all microservices"""
    results = {}
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        for service_name, url in SERVICES.items():
            try:
                start_time = time.time()
                response = await client.get(f"{url}/health")
                response_time = time.time() - start_time
                
                if response.status_code == 200:
                    results[service_name] = ServiceHealth(
                        service=service_name,
                        status="healthy",
                        response_time=response_time
                    )
                else:
                    results[service_name] = ServiceHealth(
                        service=service_name,
                        status="unhealthy",
                        response_time=response_time
                    )
            except Exception as e:
                results[service_name] = ServiceHealth(
                    service=service_name,
                    status="unreachable",
                    response_time=-1
                )
                logger.error(f"Failed to reach {service_name}: {e}")
    
    return results

@app.post("/predict/protein")
async def predict_protein_structure(request: PredictionRequest):
    """Route protein prediction to Julia AlphaFold 3 service"""
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{SERVICES['alphafold_core']}/predict",
                json=request.dict()
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=response.text
                )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="AlphaFold 3 service timeout"
        )
    except Exception as e:
        logger.error(f"Protein prediction error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@app.post("/analyze/genomics")
async def analyze_genomics(request: GenomicAnalysisRequest):
    """Route genomic analysis to Clojure AlphaGenome service"""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{SERVICES['alphagenome_core']}/analyze",
                json=request.dict()
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=response.text
                )
    except Exception as e:
        logger.error(f"Genomic analysis error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@app.get("/services/{service_name}/info")
async def get_service_info(service_name: str):
    """Get information about a specific service"""
    if service_name not in SERVICES:
        raise HTTPException(
            status_code=404,
            detail=f"Service {service_name} not found"
        )
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{SERVICES[service_name]}/info")
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail="Service info not available"
                )
    except Exception as e:
        logger.error(f"Error getting service info: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get service info: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting JADED Microservices Coordinator...")
    uvicorn.run(app, host="0.0.0.0", port=5000)