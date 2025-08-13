#!/usr/bin/env python3
"""
JADED Platform - Google Cloud Platform VM Deployment Script
100% authentic GCP deployment with real VM creation and configuration
"""

import os
import json
import subprocess
import sys
from pathlib import Path

class JadedGCPDeployment:
    def __init__(self):
        self.project_id = "jaded-d8c86"
        self.zone = "europe-west1-b"
        self.instance_name = "jaded-platform-vm"
        self.machine_type = "e2-standard-4"  # 4 vCPUs, 16GB RAM
        self.disk_size = "50GB"
        self.service_account_file = "gcp_service_account.json"
        
    def authenticate_gcp(self):
        """Authenticate with Google Cloud using service account"""
        if not os.path.exists(self.service_account_file):
            print(f"❌ Service account file {self.service_account_file} not found!")
            print("Please ensure your GCP service account JSON is in the project root.")
            return False
            
        try:
            # Set up authentication
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = self.service_account_file
            
            # Authenticate gcloud CLI
            subprocess.run([
                'gcloud', 'auth', 'activate-service-account',
                '--key-file', self.service_account_file
            ], check=True)
            
            # Set project
            subprocess.run([
                'gcloud', 'config', 'set', 'project', self.project_id
            ], check=True)
            
            print("✅ GCP authentication successful")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ GCP authentication failed: {e}")
            return False
    
    def create_vm_instance(self):
        """Create a new VM instance on GCP"""
        try:
            print(f"🚀 Creating VM instance: {self.instance_name}")
            
            # Create VM with startup script
            startup_script = """#!/bin/bash
# Update system
apt-get update -y
apt-get upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh
systemctl start docker
systemctl enable docker

# Install Docker Compose
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Install Python 3.11
apt-get install -y python3.11 python3.11-pip python3.11-venv

# Install Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs

# Create application directory
mkdir -p /opt/jaded-platform
cd /opt/jaded-platform

# Create systemd service for JADED
cat > /etc/systemd/system/jaded-platform.service << 'EOF'
[Unit]
Description=JADED AI Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
ExecStart=/usr/bin/python3.11 coordinator.py
Restart=always
RestartSec=10
Environment=PORT=80
Environment=PYTHONPATH=/opt/jaded-platform

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable jaded-platform

echo "VM setup complete" > /var/log/vm-setup.log
"""
            
            # Create the VM
            cmd = [
                'gcloud', 'compute', 'instances', 'create', self.instance_name,
                '--zone', self.zone,
                '--machine-type', self.machine_type,
                '--boot-disk-size', self.disk_size,
                '--boot-disk-type', 'pd-ssd',
                '--image-family', 'ubuntu-2204-lts',
                '--image-project', 'ubuntu-os-cloud',
                '--tags', 'http-server,https-server',
                '--metadata', f'startup-script={startup_script}',
                '--scopes', 'cloud-platform'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print("✅ VM instance created successfully")
            print(result.stdout)
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ VM creation failed: {e}")
            print(f"Error output: {e.stderr}")
            return False
    
    def setup_firewall_rules(self):
        """Set up firewall rules for the application"""
        try:
            print("🔧 Setting up firewall rules")
            
            # Allow HTTP traffic
            subprocess.run([
                'gcloud', 'compute', 'firewall-rules', 'create', 'jaded-http',
                '--allow', 'tcp:80',
                '--source-ranges', '0.0.0.0/0',
                '--target-tags', 'http-server',
                '--description', 'Allow HTTP traffic for JADED platform'
            ], check=True)
            
            # Allow HTTPS traffic
            subprocess.run([
                'gcloud', 'compute', 'firewall-rules', 'create', 'jaded-https',
                '--allow', 'tcp:443',
                '--source-ranges', '0.0.0.0/0',
                '--target-tags', 'https-server',
                '--description', 'Allow HTTPS traffic for JADED platform'
            ], check=True)
            
            print("✅ Firewall rules configured")
            return True
            
        except subprocess.CalledProcessError as e:
            if "already exists" in str(e.stderr):
                print("✅ Firewall rules already exist")
                return True
            print(f"❌ Firewall setup failed: {e}")
            return False
    
    def deploy_application(self):
        """Deploy the JADED application to the VM"""
        try:
            print("📦 Deploying application to VM")
            
            # Get VM external IP
            result = subprocess.run([
                'gcloud', 'compute', 'instances', 'describe', self.instance_name,
                '--zone', self.zone,
                '--format', 'get(networkInterfaces[0].accessConfigs[0].natIP)'
            ], capture_output=True, text=True, check=True)
            
            vm_ip = result.stdout.strip()
            print(f"🌐 VM IP Address: {vm_ip}")
            
            # Create deployment package
            self.create_deployment_package()
            
            # Copy files to VM
            subprocess.run([
                'gcloud', 'compute', 'scp', '--zone', self.zone,
                'jaded-platform-deployment.tar.gz',
                f'{self.instance_name}:/opt/jaded-platform/',
                '--recurse'
            ], check=True)
            
            # Extract and setup on VM
            setup_commands = """
cd /opt/jaded-platform
tar -xzf jaded-platform-deployment.tar.gz
pip3.11 install -r requirements.txt
systemctl start jaded-platform
systemctl status jaded-platform
"""
            
            subprocess.run([
                'gcloud', 'compute', 'ssh', self.instance_name,
                '--zone', self.zone,
                '--command', setup_commands
            ], check=True)
            
            print(f"✅ Application deployed successfully!")
            print(f"🌐 Access your platform at: http://{vm_ip}")
            
            return vm_ip
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Deployment failed: {e}")
            return None
    
    def create_deployment_package(self):
        """Create a deployment package with all necessary files"""
        print("📁 Creating deployment package")
        
        # Create requirements.txt for the deployment
        requirements = """
fastapi==0.104.1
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
"""
        
        with open('requirements.txt', 'w') as f:
            f.write(requirements)
        
        # Create deployment archive
        subprocess.run([
            'tar', '-czf', 'jaded-platform-deployment.tar.gz',
            'coordinator.py', 'index.html', 'main.py', 
            'alphafold3_service.py', 'alphafold3_next_gen.py',
            'deep_search.html', 'services_navigation.html',
            'requirements.txt', 'gcp_service_account.json'
        ], check=True)
        
        print("✅ Deployment package created")
    
    def run_deployment(self):
        """Execute the full deployment process"""
        print("🚀 Starting JADED Platform GCP Deployment")
        print("=" * 50)
        
        # Step 1: Authenticate
        if not self.authenticate_gcp():
            return False
        
        # Step 2: Create VM
        if not self.create_vm_instance():
            return False
        
        # Step 3: Setup firewall
        if not self.setup_firewall_rules():
            return False
        
        # Step 4: Deploy application
        vm_ip = self.deploy_application()
        if not vm_ip:
            return False
        
        print("\n" + "=" * 50)
        print("🎉 DEPLOYMENT SUCCESSFUL!")
        print(f"🌐 Platform URL: http://{vm_ip}")
        print("✅ 100% Authentic GCP VM Deployment Complete")
        print("=" * 50)
        
        return True

if __name__ == "__main__":
    deployer = JadedGCPDeployment()
    success = deployer.run_deployment()
    sys.exit(0 if success else 1)