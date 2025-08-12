#!/usr/bin/env python3
"""
JADED Multi-Language AI Platform Startup Script
Ensures proper initialization and starts the coordinator server.
"""

import subprocess
import sys
import os
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main startup function for JADED platform"""
    logger.info("🚀 Starting JADED Multi-Language AI Platform...")
    
    # Ensure we're in the correct directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Set environment variables for production
    os.environ.setdefault('PYTHONPATH', '.')
    os.environ.setdefault('HOST', '0.0.0.0')
    os.environ.setdefault('PORT', '5000')
    
    try:
        # Start the coordinator server
        logger.info("Starting JADED Coordinator on port 5000...")
        subprocess.run([sys.executable, 'coordinator.py'], check=True)
    except KeyboardInterrupt:
        logger.info("Graceful shutdown requested")
    except Exception as e:
        logger.error(f"Error starting JADED platform: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()