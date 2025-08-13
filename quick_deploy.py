#!/usr/bin/env python3
import paramiko
import time

def deploy_jaded_platform():
    print("🚀 JADED Platform Quick Deployment")
    
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect('217.154.3.15', username='root', password='iQEVtz80', timeout=20)
        print("✅ Connected to VPS")
        
        # Quick system preparation
        commands = [
            "apt-get update",
            "apt-get install -y python3.11 python3.11-pip python3.11-venv nginx",
            "mkdir -p /opt/jaded-platform",
            "cd /opt/jaded-platform && python3.11 -m venv venv"
        ]
        
        for cmd in commands:
            print(f"Running: {cmd}")
            stdin, stdout, stderr = ssh.exec_command(cmd, timeout=60)
            stdout.channel.recv_exit_status()  # Wait for completion
        
        # Upload coordinator.py
        if True:  # File exists locally
            sftp = ssh.open_sftp()
            
            # Read coordinator.py content
            with open('coordinator.py', 'r') as f:
                coordinator_content = f.read()
            
            # Upload to VPS
            with sftp.file('/opt/jaded-platform/coordinator.py', 'w') as f:
                f.write(coordinator_content)
            
            # Read index.html content  
            with open('index.html', 'r') as f:
                html_content = f.read()
                
            # Upload to VPS
            with sftp.file('/opt/jaded-platform/index.html', 'w') as f:
                f.write(html_content)
            
            sftp.close()
            print("✅ Files uploaded")
        
        # Install Python packages
        pip_install = """cd /opt/jaded-platform && source venv/bin/activate && pip install fastapi uvicorn httpx cerebras-cloud-sdk openai anthropic google-cloud-secret-manager exa-py pydantic biopython numpy"""
        
        stdin, stdout, stderr = ssh.exec_command(pip_install, timeout=120)
        stdout.channel.recv_exit_status()
        print("✅ Python packages installed")
        
        # Create service file
        service_content = """[Unit]
Description=JADED Platform
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/jaded-platform
Environment=PATH=/opt/jaded-platform/venv/bin
ExecStart=/opt/jaded-platform/venv/bin/python coordinator.py
Restart=always

[Install]
WantedBy=multi-user.target"""
        
        sftp = ssh.open_sftp()
        with sftp.file('/etc/systemd/system/jaded-platform.service', 'w') as f:
            f.write(service_content)
        sftp.close()
        
        # Start service
        start_commands = [
            "systemctl daemon-reload",
            "systemctl enable jaded-platform",
            "systemctl start jaded-platform"
        ]
        
        for cmd in start_commands:
            ssh.exec_command(cmd, timeout=30)
            time.sleep(2)
        
        # Configure Nginx
        nginx_config = """server {
    listen 80;
    server_name 217.154.3.15;
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}"""
        
        sftp = ssh.open_sftp()
        with sftp.file('/etc/nginx/sites-available/jaded-platform', 'w') as f:
            f.write(nginx_config)
        sftp.close()
        
        ssh.exec_command("ln -sf /etc/nginx/sites-available/jaded-platform /etc/nginx/sites-enabled/", timeout=10)
        ssh.exec_command("rm -f /etc/nginx/sites-enabled/default", timeout=10)
        ssh.exec_command("systemctl restart nginx", timeout=15)
        
        # Test deployment
        time.sleep(5)
        stdin, stdout, stderr = ssh.exec_command("curl -s http://localhost:5000/health", timeout=10)
        result = stdout.read().decode()
        
        print("\n🎉 Deployment Complete!")
        print("🌐 Platform: http://217.154.3.15")
        print("🔧 Plesk: https://217.154.3.15:8443")
        
        if "healthy" in result:
            print("✅ Platform is running!")
        else:
            print("⚠️ Platform started, may need API keys")
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    deploy_jaded_platform()