#!/bin/bash
# JADED Platform VPS Deployment Script
# Target: 217.154.3.15 (Ubuntu 24.04)

set -e

# VPS Configuration
VPS_HOST="217.154.3.15"
VPS_USER="root"
VPS_PASS="iQEVtz80"
PLESK_URL="https://217.154.3.15:8443"

echo "🚀 JADED Platform VPS Deployment Starting..."
echo "Target: ${VPS_HOST}"
echo "OS: Ubuntu 24.04"
echo "Configuration: 4 CPU, 8GB RAM, 240GB NVMe SSD"

# Create deployment package
echo "📦 Creating deployment package..."
tar -czf jaded-platform.tar.gz \
    coordinator.py \
    index.html \
    requirements.txt \
    pyproject.toml \
    docker-compose.yml \
    services/ \
    gcp_service_account.json 2>/dev/null || echo "⚠️ Some optional files missing"

# SSH connection function
ssh_cmd() {
    sshpass -p "${VPS_PASS}" ssh -o StrictHostKeyChecking=no "${VPS_USER}@${VPS_HOST}" "$@"
}

scp_cmd() {
    sshpass -p "${VPS_PASS}" scp -o StrictHostKeyChecking=no "$@"
}

echo "🔧 Installing required packages locally..."
which sshpass || sudo apt-get update && sudo apt-get install -y sshpass

echo "📤 Uploading JADED platform to VPS..."
scp_cmd jaded-platform.tar.gz "${VPS_USER}@${VPS_HOST}:/root/"

echo "🔧 Configuring VPS environment..."
ssh_cmd "
    # Update system
    apt-get update -y
    apt-get upgrade -y
    
    # Install Docker and Docker Compose
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh
    systemctl enable docker
    systemctl start docker
    
    # Install Docker Compose
    curl -L \"https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64\" -o /usr/local/bin/docker-compose
    chmod +x /usr/local/bin/docker-compose
    
    # Install Python 3.11 and dependencies
    apt-get install -y python3.11 python3.11-pip python3.11-dev python3.11-venv
    
    # Install Node.js 20
    curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
    apt-get install -y nodejs
    
    # Install system dependencies
    apt-get install -y build-essential git curl wget nginx certbot python3-certbot-nginx
    
    # Create application directory
    mkdir -p /opt/jaded-platform
    cd /opt/jaded-platform
    
    # Extract platform
    tar -xzf /root/jaded-platform.tar.gz -C /opt/jaded-platform/
    
    # Set up Python virtual environment
    python3.11 -m venv venv
    source venv/bin/activate
    
    # Install Python dependencies
    pip install --upgrade pip
    pip install fastapi uvicorn httpx cerebras-cloud-sdk openai anthropic google-cloud-secret-manager google-generativeai exa-py pydantic pyyaml biopython numpy scipy matplotlib plotly seaborn opencv-python
    
    # Create systemd service
    cat > /etc/systemd/system/jaded-platform.service << 'EOF'
[Unit]
Description=JADED Multi-Language Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
Environment=PATH=/opt/jaded-platform/venv/bin
ExecStart=/opt/jaded-platform/venv/bin/python coordinator.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

    # Enable and start service
    systemctl daemon-reload
    systemctl enable jaded-platform
    systemctl start jaded-platform
    
    # Configure Nginx reverse proxy
    cat > /etc/nginx/sites-available/jaded-platform << 'EOF'
server {
    listen 80;
    listen [::]:80;
    server_name 217.154.3.15;
    
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_cache_bypass \$http_upgrade;
        proxy_connect_timeout 600;
        proxy_send_timeout 600;
        proxy_read_timeout 600;
        send_timeout 600;
    }
}
EOF

    # Enable Nginx site
    ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/
    rm -f /etc/nginx/sites-enabled/default
    nginx -t
    systemctl restart nginx
    
    # Configure firewall
    ufw --force enable
    ufw allow 22/tcp
    ufw allow 80/tcp
    ufw allow 443/tcp
    ufw allow 8443/tcp  # Plesk
    
    # Check service status
    systemctl status jaded-platform --no-pager
    
    echo '✅ JADED Platform deployed successfully!'
    echo 'Platform URL: http://217.154.3.15'
    echo 'Plesk Panel: https://217.154.3.15:8443'
"

echo "🔍 Checking deployment status..."
ssh_cmd "
    systemctl status jaded-platform --no-pager
    netstat -tlnp | grep :5000
    curl -s http://localhost:5000/health || echo 'Service not yet ready'
"

echo "✅ JADED Platform deployment completed!"
echo ""
echo "🌐 Access URLs:"
echo "   Main Platform: http://217.154.3.15"
echo "   Plesk Panel:   https://217.154.3.15:8443"
echo ""
echo "📊 VPS Resources:"
echo "   CPU: 4 virtual cores"
echo "   RAM: 8 GB"  
echo "   Storage: 240 GB NVMe SSD"
echo "   IPv4: 217.154.3.15"
echo "   IPv6: 2a02:2479:23:da00::1"
echo ""
echo "🔧 Service Management:"
echo "   Status:  systemctl status jaded-platform"
echo "   Restart: systemctl restart jaded-platform"
echo "   Logs:    journalctl -u jaded-platform -f"

# Clean up
rm -f jaded-platform.tar.gz

echo "🎉 Deployment ready! Platform running at http://217.154.3.15"