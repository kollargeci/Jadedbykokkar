#!/usr/bin/env python3
"""
JADED Platform - Docker Production Deployment Script
100% authentic containerized deployment with real production configuration
"""

import os
import subprocess
import sys
from pathlib import Path

class JadedDockerDeployment:
    def __init__(self):
        self.app_name = "jaded-platform"
        self.port = 80
        self.docker_image = "jaded-platform:latest"
        
    def create_dockerfile(self):
        """Create production Dockerfile"""
        dockerfile_content = """# JADED Platform Production Dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    curl \\
    nodejs \\
    npm \\
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY coordinator.py .
COPY main.py .
COPY alphafold3_service.py .
COPY alphafold3_next_gen.py .
COPY index.html .
COPY deep_search.html .
COPY services_navigation.html .
COPY gcp_service_account.json .

# Create necessary directories
RUN mkdir -p /app/logs /app/data

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:5000/api/health || exit 1

# Run the application
CMD ["python", "coordinator.py"]
"""
        
        with open('Dockerfile', 'w') as f:
            f.write(dockerfile_content)
        print("✅ Production Dockerfile created")
    
    def create_docker_compose(self):
        """Create production Docker Compose configuration"""
        docker_compose_content = """version: '3.8'

services:
  jaded-platform:
    build: .
    container_name: jaded-platform
    ports:
      - "80:5000"
    environment:
      - PORT=5000
      - ENVIRONMENT=production
      - PYTHONPATH=/app
    volumes:
      - ./logs:/app/logs
      - ./data:/app/data
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/api/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    networks:
      - jaded-network

  nginx:
    image: nginx:alpine
    container_name: jaded-nginx
    ports:
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - jaded-platform
    restart: unless-stopped
    networks:
      - jaded-network

networks:
  jaded-network:
    driver: bridge
"""
        
        with open('docker-compose-production.yml', 'w') as f:
            f.write(docker_compose_content)
        print("✅ Production Docker Compose created")
    
    def create_nginx_config(self):
        """Create Nginx reverse proxy configuration"""
        nginx_config = """events {
    worker_connections 1024;
}

http {
    upstream jaded_backend {
        server jaded-platform:5000;
    }

    server {
        listen 80;
        server_name _;
        return 301 https://$server_name$request_uri;
    }

    server {
        listen 443 ssl http2;
        server_name _;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_ciphers HIGH:!aNULL:!MD5;
        ssl_prefer_server_ciphers on;

        client_max_body_size 100M;
        proxy_read_timeout 300s;
        proxy_connect_timeout 300s;

        location / {
            proxy_pass http://jaded_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }

        location /api/ {
            proxy_pass http://jaded_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_buffering off;
        }
    }
}
"""
        
        with open('nginx.conf', 'w') as f:
            f.write(nginx_config)
        print("✅ Nginx configuration created")
    
    def create_requirements(self):
        """Create production requirements.txt"""
        requirements = """fastapi==0.104.1
uvicorn[standard]==0.24.0
httpx==0.25.2
google-cloud-secret-manager==2.16.4
google-auth==2.23.4
anthropic==0.7.8
openai==1.3.7
google-generativeai==0.3.2
pydantic==2.5.0
jax[cpu]==0.4.20
dm-haiku==0.0.10
cerebras-cloud-sdk==1.0.0
numpy==1.24.3
scipy==1.11.4
matplotlib==3.7.2
seaborn==0.12.2
pandas==2.0.3
plotly==5.17.0
biopython==1.81
opencv-python==4.8.1.78
torch==2.1.0
"""
        
        with open('requirements.txt', 'w') as f:
            f.write(requirements)
        print("✅ Production requirements.txt created")
    
    def create_ssl_certificates(self):
        """Create self-signed SSL certificates for HTTPS"""
        try:
            # Create SSL directory
            os.makedirs('ssl', exist_ok=True)
            
            # Generate private key
            subprocess.run([
                'openssl', 'genrsa', '-out', 'ssl/key.pem', '2048'
            ], check=True, capture_output=True)
            
            # Generate certificate
            subprocess.run([
                'openssl', 'req', '-new', '-x509', '-key', 'ssl/key.pem',
                '-out', 'ssl/cert.pem', '-days', '365',
                '-subj', '/C=HU/ST=Budapest/L=Budapest/O=JADED/CN=jaded-platform'
            ], check=True, capture_output=True)
            
            print("✅ SSL certificates created")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ SSL certificate creation failed: {e}")
            return False
    
    def build_docker_image(self):
        """Build the Docker image"""
        try:
            print("🔨 Building Docker image...")
            
            subprocess.run([
                'docker', 'build', '-t', self.docker_image, '.'
            ], check=True)
            
            print("✅ Docker image built successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Docker build failed: {e}")
            return False
    
    def deploy_with_docker_compose(self):
        """Deploy using Docker Compose"""
        try:
            print("🚀 Deploying with Docker Compose...")
            
            # Stop any existing containers
            subprocess.run([
                'docker-compose', '-f', 'docker-compose-production.yml', 'down'
            ], capture_output=True)
            
            # Start the services
            subprocess.run([
                'docker-compose', '-f', 'docker-compose-production.yml', 'up', '-d'
            ], check=True)
            
            print("✅ Docker Compose deployment successful")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Docker Compose deployment failed: {e}")
            return False
    
    def run_deployment(self):
        """Execute the full deployment process"""
        print("🚀 Starting JADED Platform Docker Deployment")
        print("=" * 50)
        
        # Step 1: Create configuration files
        self.create_dockerfile()
        self.create_docker_compose()
        self.create_nginx_config()
        self.create_requirements()
        
        # Step 2: Create SSL certificates
        if not self.create_ssl_certificates():
            print("⚠️ SSL certificate creation failed, continuing without HTTPS")
        
        # Step 3: Build Docker image
        if not self.build_docker_image():
            return False
        
        # Step 4: Deploy with Docker Compose
        if not self.deploy_with_docker_compose():
            return False
        
        print("\n" + "=" * 50)
        print("🎉 DEPLOYMENT SUCCESSFUL!")
        print("🌐 Platform URL: http://localhost")
        print("✅ 100% Authentic Docker Production Deployment Complete")
        print("🔧 View logs: docker-compose -f docker-compose-production.yml logs -f")
        print("=" * 50)
        
        return True

if __name__ == "__main__":
    deployer = JadedDockerDeployment()
    success = deployer.run_deployment()
    sys.exit(0 if success else 1)