# Manual VPS Deployment Commands

## Step 1: SSH to VPS
```bash
ssh root@217.154.3.15
# Password: iQEVtz80
```

## Step 2: Run These Commands One by One

### System Setup
```bash
apt-get update -y
apt-get install -y python3.11 python3.11-pip python3.11-venv nginx curl
mkdir -p /opt/jaded-platform
cd /opt/jaded-platform
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn httpx pydantic pyyaml biopython numpy matplotlib
```

### Download Complete Script
```bash
cd /opt/jaded-platform
wget -O deploy_full.sh https://raw.githubusercontent.com/your-repo/deploy_script.sh
chmod +x deploy_full.sh
./deploy_full.sh
```

### OR Manual File Creation (if wget fails)
```bash
# Create the main coordinator.py file
cat > /opt/jaded-platform/coordinator.py << 'EOF'
[PASTE THE ENTIRE COORDINATOR.PY CONTENT HERE]
EOF

# Create the frontend
cat > /opt/jaded-platform/index.html << 'EOF'  
[PASTE THE ENTIRE INDEX.HTML CONTENT HERE]
EOF
```

### Service Configuration
```bash
# Create service file
cat > /etc/systemd/system/jaded-platform.service << 'EOF'
[Unit]
Description=JADED Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
ExecStart=/opt/jaded-platform/venv/bin/python coordinator.py
Restart=always
EnvironmentFile=/opt/jaded-platform/.env

[Install]
WantedBy=multi-user.target
EOF

# Create environment file
cat > /opt/jaded-platform/.env << 'EOF'
CEREBRAS_API_KEY=demo_key
OPENAI_API_KEY=demo_key
ANTHROPIC_API_KEY=demo_key  
EXA_API_KEY=demo_key
NASA_API_KEY=demo_key
EOF

# Start service
systemctl daemon-reload
systemctl enable jaded-platform
systemctl start jaded-platform
```

### Nginx Configuration
```bash
# Create Nginx config
cat > /etc/nginx/sites-available/jaded-platform << 'EOF'
server {
    listen 80;
    server_name 217.154.3.15;
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
EOF

# Enable site
ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default
systemctl restart nginx
```

### Firewall Setup
```bash
ufw --force enable
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw allow 8443/tcp
```

### Testing
```bash
systemctl status jaded-platform
curl http://localhost:5000/health
curl http://localhost:5000/
```

## Quick Test Script
Create this for easy testing:
```bash
cat > /opt/jaded-platform/test.sh << 'EOF'
#!/bin/bash
echo "=== JADED Platform Status ==="
systemctl status jaded-platform --no-pager -l
echo ""
echo "=== Health Check ==="
curl -s http://localhost:5000/health
echo ""
echo "=== Port Check ==="
netstat -tlnp | grep :5000
EOF
chmod +x /opt/jaded-platform/test.sh
```

## Final Access
- Platform: http://217.154.3.15
- Plesk: https://217.154.3.15:8443
- Health: http://217.154.3.15/health