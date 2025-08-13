# JADED Platform VPS Deployment Guide

## VPS Information
- **Host:** 217.154.3.15
- **User:** root  
- **Password:** iQEVtz80
- **OS:** Ubuntu 24.04
- **Resources:** 4 CPU, 8GB RAM, 240GB NVMe SSD
- **Plesk Panel:** https://217.154.3.15:8443

## Step 1: Connect to VPS

```bash
ssh root@217.154.3.15
# Password: iQEVtz80
```

## Step 2: System Setup

```bash
# Update system
apt-get update -y
apt-get upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh
systemctl enable docker
systemctl start docker

# Install Docker Compose
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Install Python 3.11
apt-get install -y python3.11 python3.11-pip python3.11-dev python3.11-venv

# Install Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs

# Install system dependencies
apt-get install -y build-essential git curl wget nginx certbot python3-certbot-nginx
```

## Step 3: Download Platform Files

Create `/opt/jaded-platform/` and upload these files from Replit:

### Required Files:
1. **coordinator.py** - Main application
2. **index.html** - Frontend interface
3. **requirements.txt** - Python dependencies
4. **docker-compose-production.yml** - Production deployment
5. **Dockerfile.production** - Container build
6. **gcp_service_account.json** - Google Cloud credentials

### Download Command:
```bash
mkdir -p /opt/jaded-platform
cd /opt/jaded-platform

# Download files from Replit or upload manually
# All files are available in the current Replit workspace
```

## Step 4: Install Python Dependencies

```bash
cd /opt/jaded-platform
python3.11 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install fastapi uvicorn httpx cerebras-cloud-sdk openai anthropic google-cloud-secret-manager exa-py pydantic pyyaml biopython numpy scipy matplotlib plotly seaborn opencv-python
```

## Step 5: Configure Environment Variables

Create `.env` file:
```bash
cat > /opt/jaded-platform/.env << 'EOF'
CEREBRAS_API_KEY=your_cerebras_key_here
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
EXA_API_KEY=your_exa_key_here
NASA_API_KEY=your_nasa_key_here
GOOGLE_APPLICATION_CREDENTIALS=/opt/jaded-platform/gcp_service_account.json
EOF
```

## Step 6: Create System Service

```bash
cat > /etc/systemd/system/jaded-platform.service << 'EOF'
[Unit]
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
EOF

systemctl daemon-reload
systemctl enable jaded-platform
systemctl start jaded-platform
```

## Step 7: Configure Nginx Reverse Proxy

```bash
cat > /etc/nginx/sites-available/jaded-platform << 'EOF'
server {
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
}
EOF

# Enable site
ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl restart nginx
```

## Step 8: Configure Firewall

```bash
ufw --force enable
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw allow 8443/tcp  # Plesk
```

## Step 9: Verify Deployment

```bash
# Check service status
systemctl status jaded-platform

# Check if running on port 5000
netstat -tlnp | grep :5000

# Test local access
curl http://localhost:5000/health

# Check nginx
systemctl status nginx
```

## Step 10: Access Platform

- **Main Platform:** http://217.154.3.15
- **Plesk Panel:** https://217.154.3.15:8443
- **Health Check:** http://217.154.3.15/health

## Troubleshooting

### Check Logs:
```bash
journalctl -u jaded-platform -f
tail -f /var/log/nginx/error.log
```

### Restart Services:
```bash
systemctl restart jaded-platform
systemctl restart nginx
```

### Service Management:
```bash
systemctl status jaded-platform
systemctl stop jaded-platform
systemctl start jaded-platform
```

## SSL Certificate (Optional)

```bash
# Install SSL certificate
certbot --nginx -d 217.154.3.15
systemctl restart nginx
```

## Production Scaling with Docker

If you want to use the full microservices architecture:

```bash
cd /opt/jaded-platform
docker-compose -f docker-compose-production.yml up -d
```

This will start all 12 language-specific microservices.

## Performance Monitoring

The platform includes monitoring endpoints:
- `/health` - Health check
- `/services/status` - Microservices status
- Built-in logging and metrics

Your JADED platform will be running at: **http://217.154.3.15**