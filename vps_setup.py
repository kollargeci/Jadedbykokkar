#!/usr/bin/env python3
import paramiko
import time
import os
import tarfile
import io

def create_ssh_connection():
    """Create SSH connection to VPS"""
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect(
            hostname='217.154.3.15',
            username='root',
            password='iQEVtz80',
            timeout=30
        )
        print("✅ SSH connection established to VPS")
        return ssh
    except Exception as e:
        print(f"❌ SSH connection failed: {e}")
        return None

def execute_command(ssh, command, description=""):
    """Execute command on VPS and return result"""
    if description:
        print(f"🔧 {description}")
    
    try:
        stdin, stdout, stderr = ssh.exec_command(command)
        stdout_data = stdout.read().decode()
        stderr_data = stderr.read().decode()
        
        if stderr_data and "warning" not in stderr_data.lower():
            print(f"⚠️ Error: {stderr_data}")
        
        return stdout_data, stderr_data
    except Exception as e:
        print(f"❌ Command failed: {e}")
        return "", str(e)

def upload_file(ssh, local_path, remote_path):
    """Upload file to VPS"""
    try:
        sftp = ssh.open_sftp()
        sftp.put(local_path, remote_path)
        sftp.close()
        print(f"✅ Uploaded {local_path} -> {remote_path}")
        return True
    except Exception as e:
        print(f"❌ Upload failed for {local_path}: {e}")
        return False

def create_file_on_vps(ssh, content, remote_path):
    """Create file with content on VPS"""
    try:
        sftp = ssh.open_sftp()
        with sftp.file(remote_path, 'w') as f:
            f.write(content)
        sftp.close()
        print(f"✅ Created {remote_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to create {remote_path}: {e}")
        return False

def main():
    print("🚀 Starting JADED Platform VPS Deployment")
    print("Target: 217.154.3.15 (Ubuntu 24.04)")
    
    # Connect to VPS
    ssh = create_ssh_connection()
    if not ssh:
        return
    
    try:
        # Step 1: System update
        execute_command(ssh, "apt-get update -y && apt-get upgrade -y", "Updating system packages")
        
        # Step 2: Install Docker
        execute_command(ssh, """
            curl -fsSL https://get.docker.com -o get-docker.sh
            sh get-docker.sh
            systemctl enable docker
            systemctl start docker
        """, "Installing Docker")
        
        # Step 3: Install Docker Compose
        execute_command(ssh, """
            curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64" -o /usr/local/bin/docker-compose
            chmod +x /usr/local/bin/docker-compose
        """, "Installing Docker Compose")
        
        # Step 4: Install Python and Node.js
        execute_command(ssh, """
            apt-get install -y python3.11 python3.11-pip python3.11-dev python3.11-venv
            curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
            apt-get install -y nodejs
            apt-get install -y build-essential git curl wget nginx certbot python3-certbot-nginx
        """, "Installing Python 3.11 and Node.js 20")
        
        # Step 5: Create application directory
        execute_command(ssh, "mkdir -p /opt/jaded-platform", "Creating application directory")
        
        # Step 6: Upload main files
        print("📤 Uploading application files...")
        
        # Read and upload coordinator.py
        if os.path.exists("coordinator.py"):
            upload_file(ssh, "coordinator.py", "/opt/jaded-platform/coordinator.py")
        
        # Read and upload index.html
        if os.path.exists("index.html"):
            upload_file(ssh, "index.html", "/opt/jaded-platform/index.html")
        
        # Create requirements.txt on VPS
        requirements_content = """fastapi==0.104.1
uvicorn==0.24.0
httpx==0.25.2
cerebras-cloud-sdk==1.0.0
openai==1.3.0
anthropic==0.7.0
google-cloud-secret-manager==2.16.0
exa-py==1.0.0
pydantic==2.5.0
pyyaml==6.0.1
biopython==1.83
numpy==1.24.3
scipy==1.11.4
matplotlib==3.8.2
plotly==5.17.0
seaborn==0.13.0
opencv-python==4.8.1.78
"""
        create_file_on_vps(ssh, requirements_content, "/opt/jaded-platform/requirements.txt")
        
        # Step 7: Set up Python environment
        execute_command(ssh, """
            cd /opt/jaded-platform
            python3.11 -m venv venv
            source venv/bin/activate
            pip install --upgrade pip
            pip install -r requirements.txt
        """, "Setting up Python virtual environment")
        
        # Step 8: Create environment file
        env_content = """CEREBRAS_API_KEY=add_your_key_here
OPENAI_API_KEY=add_your_key_here
ANTHROPIC_API_KEY=add_your_key_here
EXA_API_KEY=add_your_key_here
NASA_API_KEY=add_your_key_here
GOOGLE_APPLICATION_CREDENTIALS=/opt/jaded-platform/gcp_service_account.json
"""
        create_file_on_vps(ssh, env_content, "/opt/jaded-platform/.env")
        
        # Step 9: Create systemd service
        service_content = """[Unit]
Description=JADED Multi-Language Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
Environment=PATH=/opt/jaded-platform/venv/bin
EnvironmentFile=/opt/jaded-platform/.env
ExecStart=/opt/jaded-platform/venv/bin/python coordinator.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""
        create_file_on_vps(ssh, service_content, "/tmp/jaded-platform.service")
        execute_command(ssh, """
            mv /tmp/jaded-platform.service /etc/systemd/system/
            systemctl daemon-reload
            systemctl enable jaded-platform
        """, "Creating systemd service")
        
        # Step 10: Configure Nginx
        nginx_config = """server {
    listen 80;
    listen [::]:80;
    server_name 217.154.3.15;
    
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;
        proxy_connect_timeout 600;
        proxy_send_timeout 600;
        proxy_read_timeout 600;
        send_timeout 600;
    }
}"""
        create_file_on_vps(ssh, nginx_config, "/etc/nginx/sites-available/jaded-platform")
        
        execute_command(ssh, """
            ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/
            rm -f /etc/nginx/sites-enabled/default
            nginx -t
            systemctl restart nginx
        """, "Configuring Nginx reverse proxy")
        
        # Step 11: Configure firewall
        execute_command(ssh, """
            ufw --force enable
            ufw allow 22/tcp
            ufw allow 80/tcp
            ufw allow 443/tcp
            ufw allow 8443/tcp
        """, "Configuring firewall")
        
        # Step 12: Start the platform
        execute_command(ssh, "systemctl start jaded-platform", "Starting JADED Platform service")
        
        # Step 13: Check status
        time.sleep(5)
        stdout, stderr = execute_command(ssh, "systemctl status jaded-platform --no-pager", "Checking service status")
        
        stdout2, stderr2 = execute_command(ssh, "curl -s http://localhost:5000/health", "Testing platform health")
        
        print("\n" + "="*60)
        print("🎉 JADED Platform Deployment Complete!")
        print("="*60)
        print(f"🌐 Platform URL: http://217.154.3.15")
        print(f"🔧 Plesk Panel: https://217.154.3.15:8443")
        print(f"📊 Health Check: http://217.154.3.15/health")
        print("\n📋 Next Steps:")
        print("1. Add your API keys to /opt/jaded-platform/.env")
        print("2. Restart service: systemctl restart jaded-platform")
        print("3. Access platform at http://217.154.3.15")
        
        if "healthy" in stdout2:
            print("\n✅ Platform is running and healthy!")
        else:
            print("\n⚠️ Platform may need API keys to function fully")
            
    except Exception as e:
        print(f"❌ Deployment failed: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    main()