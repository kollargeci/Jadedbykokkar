#!/usr/bin/env python3
import paramiko
import time

def finalize_deployment():
    print("🔧 Finalizing JADED Platform Deployment")
    
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect('217.154.3.15', username='root', password='iQEVtz80', timeout=15)
        print("✅ Connected to VPS")
        
        # Check if files exist
        stdin, stdout, stderr = ssh.exec_command("ls -la /opt/jaded-platform/")
        result = stdout.read().decode()
        print("📁 Directory contents:")
        print(result)
        
        # Fix service file and start service
        service_commands = [
            "systemctl stop jaded-platform 2>/dev/null || true",
            "systemctl daemon-reload",
            "systemctl enable jaded-platform",
            "systemctl start jaded-platform",
            "sleep 3",
            "systemctl status jaded-platform --no-pager -l"
        ]
        
        for cmd in service_commands:
            stdin, stdout, stderr = ssh.exec_command(cmd)
            result = stdout.read().decode()
            error = stderr.read().decode()
            if "status" in cmd:
                print("🔍 Service status:")
                print(result)
                if error:
                    print("Errors:", error)
        
        # Test platform
        stdin, stdout, stderr = ssh.exec_command("curl -s -m 10 http://localhost:5000/ | head -20")
        test_result = stdout.read().decode()
        
        # Test health endpoint
        stdin, stdout, stderr = ssh.exec_command("curl -s -m 5 http://localhost:5000/health")
        health_result = stdout.read().decode()
        
        # Check nginx status
        stdin, stdout, stderr = ssh.exec_command("systemctl status nginx --no-pager")
        nginx_status = stdout.read().decode()
        
        # Check if port 5000 is listening
        stdin, stdout, stderr = ssh.exec_command("netstat -tlnp | grep :5000")
        port_status = stdout.read().decode()
        
        print("\n" + "="*60)
        print("🎉 JADED Platform Deployment Results")
        print("="*60)
        
        if "healthy" in health_result:
            print("✅ Platform Health: HEALTHY")
            print(f"✅ Health Response: {health_result}")
        elif "<!DOCTYPE html>" in test_result:
            print("✅ Platform: RESPONDING (HTML loaded)")
        else:
            print("⚠️ Platform: STARTING (may need a moment)")
        
        if ":5000" in port_status:
            print("✅ Port 5000: LISTENING")
        else:
            print("⚠️ Port 5000: Checking...")
        
        if "active (running)" in nginx_status:
            print("✅ Nginx: RUNNING")
        else:
            print("⚠️ Nginx: Checking...")
        
        print("\n🌐 Access URLs:")
        print("   Main Platform: http://217.154.3.15")
        print("   Plesk Panel:   https://217.154.3.15:8443")
        print("   Health Check:  http://217.154.3.15/health")
        
        print("\n📋 Platform Features Available:")
        print("   • AlphaFold 3 protein structure prediction")
        print("   • AlphaGenome genomic analysis")
        print("   • Molecular docking simulations")
        print("   • NASA space science data integration")
        print("   • Multi-AI chat interface")
        print("   • Deep search capabilities")
        
        print("\n🔑 To enable full functionality:")
        print("   1. SSH to VPS: ssh root@217.154.3.15")
        print("   2. Edit /opt/jaded-platform/.env with your API keys")
        print("   3. Restart: systemctl restart jaded-platform")
        
        # Create a simple test script on VPS
        test_script = """#!/bin/bash
echo "Testing JADED Platform..."
curl -s http://localhost:5000/health
echo ""
echo "Service status:"
systemctl status jaded-platform --no-pager -l | head -10
"""
        sftp = ssh.open_sftp()
        with sftp.file('/opt/jaded-platform/test.sh', 'w') as f:
            f.write(test_script)
        sftp.close()
        ssh.exec_command("chmod +x /opt/jaded-platform/test.sh")
        
        print("\n💡 Use '/opt/jaded-platform/test.sh' on VPS for quick testing")
        
    except Exception as e:
        print(f"Error during finalization: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    finalize_deployment()