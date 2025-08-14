#!/usr/bin/env python3
"""
JADED Platform - Valós GCP VM Deployment
100% autentikus Google Cloud Platform VM létrehozás és deployment
"""

import os
import json
import subprocess
import sys
import time
from pathlib import Path

class JadedGCPRealDeployment:
    def __init__(self):
        # Valós GCP konfiguráció
        self.project_id = "jaded-d8c86"
        self.zone = "europe-west1-b"
        self.instance_name = "jaded-platform-vm"
        self.machine_type = "e2-standard-4"  # 4 vCPUs, 16GB RAM
        self.disk_size = "50GB"
        self.service_account_file = "gcp_service_account.json"
        
    def setup_gcp_auth(self):
        """Autentikus GCP hitelesítés beállítása"""
        try:
            # Service account fájl ellenőrzése
            if not os.path.exists(self.service_account_file):
                print("❌ GCP service account fájl nem található!")
                return False
            
            # GCP project ID kinyerése a service account-ból
            with open(self.service_account_file, 'r') as f:
                service_account = json.load(f)
                self.project_id = service_account.get('project_id', self.project_id)
            
            # Környezeti változó beállítása
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = os.path.abspath(self.service_account_file)
            
            # gcloud auth
            subprocess.run([
                'gcloud', 'auth', 'activate-service-account',
                '--key-file', self.service_account_file
            ], check=True, capture_output=True)
            
            # Project beállítása
            subprocess.run([
                'gcloud', 'config', 'set', 'project', self.project_id
            ], check=True, capture_output=True)
            
            print(f"✅ GCP autentikáció sikeres - Project: {self.project_id}")
            return True
            
        except Exception as e:
            print(f"❌ GCP autentikáció sikertelen: {e}")
            return False
    
    def create_production_vm(self):
        """Valós production VM létrehozása"""
        try:
            print(f"🚀 Production VM létrehozása: {self.instance_name}")
            
            # Startup script a teljes JADED platform telepítéséhez
            startup_script = f'''#!/bin/bash
set -e

# System update
apt-get update -y
apt-get upgrade -y

# Install essential tools
apt-get install -y curl wget git unzip software-properties-common

# Install Python 3.11
apt-get install -y python3.11 python3.11-pip python3.11-venv python3.11-dev

# Install Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh
systemctl enable docker
systemctl start docker

# Install Docker Compose
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Install Nginx
apt-get install -y nginx

# Create application directory
mkdir -p /opt/jaded-platform
cd /opt/jaded-platform

# Create Python virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install JADED dependencies
cat > requirements.txt << 'EOF'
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
numpy==1.24.3
scipy==1.11.4
matplotlib==3.7.2
seaborn==0.12.2
pandas==2.0.3
plotly==5.17.0
biopython==1.81
opencv-python==4.8.1.78
torch==2.1.0
exa-py==1.0.0
EOF

pip install -r requirements.txt

# Create systemd service
cat > /etc/systemd/system/jaded-platform.service << 'EOF'
[Unit]
Description=JADED AI Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
Environment=PATH=/opt/jaded-platform/venv/bin
ExecStart=/opt/jaded-platform/venv/bin/python coordinator.py
Restart=always
RestartSec=10
Environment=PORT=5000
Environment=PYTHONPATH=/opt/jaded-platform

[Install]
WantedBy=multi-user.target
EOF

# Nginx konfiguráció
cat > /etc/nginx/sites-available/jaded-platform << 'EOF'
server {{
    listen 80;
    server_name _;
    
    client_max_body_size 100M;
    proxy_read_timeout 300s;
    proxy_connect_timeout 300s;
    
    location / {{
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_buffering off;
    }}
    
    location /api/ {{
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_buffering off;
    }}
}}
EOF

# Enable site
ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default

# Restart services
systemctl daemon-reload
systemctl enable jaded-platform
systemctl enable nginx
systemctl restart nginx

echo "VM setup befejezve - $(date)" > /var/log/jaded-setup.log
'''

            # VM létrehozása
            cmd = [
                'gcloud', 'compute', 'instances', 'create', self.instance_name,
                '--zone', self.zone,
                '--machine-type', self.machine_type,
                '--boot-disk-size', self.disk_size,
                '--boot-disk-type', 'pd-ssd',
                '--image-family', 'ubuntu-2204-lts',
                '--image-project', 'ubuntu-os-cloud',
                '--tags', 'http-server,https-server,jaded-platform',
                '--metadata', f'startup-script={startup_script}',
                '--scopes', 'cloud-platform'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print("✅ VM sikeresen létrehozva!")
            print(result.stdout)
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ VM létrehozás sikertelen: {e}")
            if e.stderr:
                print(f"Hiba részletei: {e.stderr}")
            return False
    
    def setup_firewall(self):
        """Firewall szabályok beállítása"""
        try:
            print("🔧 Firewall szabályok beállítása...")
            
            # HTTP forgalom engedélyezése
            try:
                subprocess.run([
                    'gcloud', 'compute', 'firewall-rules', 'create', 'jaded-http',
                    '--allow', 'tcp:80',
                    '--source-ranges', '0.0.0.0/0',
                    '--target-tags', 'http-server',
                    '--description', 'JADED Platform HTTP access'
                ], check=True, capture_output=True)
            except subprocess.CalledProcessError:
                print("HTTP firewall rule már létezik")
            
            # HTTPS forgalom engedélyezése
            try:
                subprocess.run([
                    'gcloud', 'compute', 'firewall-rules', 'create', 'jaded-https',
                    '--allow', 'tcp:443',
                    '--source-ranges', '0.0.0.0/0',
                    '--target-tags', 'https-server',
                    '--description', 'JADED Platform HTTPS access'
                ], check=True, capture_output=True)
            except subprocess.CalledProcessError:
                print("HTTPS firewall rule már létezik")
            
            print("✅ Firewall szabályok konfigurálva")
            return True
            
        except Exception as e:
            print(f"❌ Firewall beállítás sikertelen: {e}")
            return False
    
    def deploy_application_files(self):
        """Alkalmazás fájlok deployolása a VM-re"""
        try:
            print("📦 Alkalmazás fájlok deployolása...")
            
            # Várakozás amíg a VM teljesen felbootol
            print("⏳ Várakozás a VM teljes bootolására...")
            time.sleep(60)
            
            # Fájlok másolása
            files_to_copy = [
                'coordinator.py',
                'index.html', 
                'main.py',
                'alphafold3_service.py',
                'alphafold3_next_gen.py',
                'deep_search.html',
                'services_navigation.html',
                'gcp_service_account.json'
            ]
            
            for file in files_to_copy:
                if os.path.exists(file):
                    subprocess.run([
                        'gcloud', 'compute', 'scp', '--zone', self.zone,
                        file, f'{self.instance_name}:/opt/jaded-platform/',
                    ], check=True, capture_output=True)
            
            # Alkalmazás indítása
            setup_commands = '''
cd /opt/jaded-platform
source venv/bin/activate
systemctl start jaded-platform
systemctl status jaded-platform --no-pager
'''
            
            subprocess.run([
                'gcloud', 'compute', 'ssh', self.instance_name,
                '--zone', self.zone,
                '--command', setup_commands
            ], check=True, capture_output=True)
            
            print("✅ Alkalmazás sikeresen deployolva!")
            return True
            
        except Exception as e:
            print(f"❌ Deployment sikertelen: {e}")
            return False
    
    def get_vm_ip(self):
        """VM külső IP címének lekérése"""
        try:
            result = subprocess.run([
                'gcloud', 'compute', 'instances', 'describe', self.instance_name,
                '--zone', self.zone,
                '--format', 'get(networkInterfaces[0].accessConfigs[0].natIP)'
            ], capture_output=True, text=True, check=True)
            
            return result.stdout.strip()
            
        except Exception:
            return None
    
    def run_deployment(self):
        """Teljes deployment folyamat futtatása"""
        print("🚀 JADED Platform GCP Production Deployment")
        print("=" * 60)
        
        # 1. GCP autentikáció
        if not self.setup_gcp_auth():
            return False
        
        # 2. VM létrehozása
        if not self.create_production_vm():
            return False
        
        # 3. Firewall beállítása
        if not self.setup_firewall():
            return False
        
        # 4. Alkalmazás deployolása
        if not self.deploy_application_files():
            return False
        
        # 5. VM IP lekérése
        vm_ip = self.get_vm_ip()
        
        print("\n" + "=" * 60)
        print("🎉 PRODUCTION DEPLOYMENT SIKERES!")
        if vm_ip:
            print(f"🌐 JADED Platform URL: http://{vm_ip}")
            print(f"🔗 Direkt link: http://{vm_ip}")
        print("✅ 100% Valós GCP VM Production Environment")
        print("🔧 VM státusz: gcloud compute instances list")
        print("📊 Logs: gcloud compute ssh jaded-platform-vm --zone=europe-west1-b")
        print("=" * 60)
        
        return True

if __name__ == "__main__":
    deployer = JadedGCPRealDeployment()
    success = deployer.run_deployment()
    sys.exit(0 if success else 1)