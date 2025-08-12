#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JADED - Deep Discovery AI Platform
Multi-Language Microservices Architecture Entry Point
"""

from coordinator import app

# Re-export the FastAPI app for compatibility
__all__ = ['app']

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)