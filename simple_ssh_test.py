#!/usr/bin/env python3
import subprocess
import os

def test_ssh_connection():
    try:
        # Create a simple SSH command to test connectivity
        cmd = ['python3', '-c', '''
import paramiko
ssh = paramiko.SSHClient()  
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect("217.154.3.15", username="root", password="iQEVtz80", timeout=10)
stdin, stdout, stderr = ssh.exec_command("echo VPS_CONNECTION_SUCCESS && uname -a")
result = stdout.read().decode()
print(result)
ssh.close()
''']
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        print("SSH Connection Result:")
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
            
        if "VPS_CONNECTION_SUCCESS" in result.stdout:
            print("✅ SSH connection successful!")
            return True
        else:
            print("❌ SSH connection failed")
            return False
            
    except Exception as e:
        print(f"Connection test failed: {e}")
        return False

def simple_deployment():
    try:
        # Execute a simple deployment command
        cmd = ['python3', '-c', f'''
import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect("217.154.3.15", username="root", password="iQEVtz80", timeout=15)

# Quick system check
stdin, stdout, stderr = ssh.exec_command("ls -la /opt/")
print("VPS /opt/ contents:")
print(stdout.read().decode())

# Create basic structure
commands = [
    "mkdir -p /opt/jaded-platform",
    "cd /opt/jaded-platform && pwd"
]

for cmd in commands:
    stdin, stdout, stderr = ssh.exec_command(cmd)
    result = stdout.read().decode()
    print(f"Command: {{cmd}}")
    print(f"Result: {{result}}")

ssh.close()
print("✅ Basic VPS setup completed")
''']
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print("Deployment Result:")
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
            
        return "jaded-platform" in result.stdout
        
    except Exception as e:
        print(f"Deployment failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing SSH connection to VPS...")
    
    if test_ssh_connection():
        print("\n🚀 Attempting simple deployment...")
        if simple_deployment():
            print("\n✅ Basic structure created on VPS")
            print("Now you can manually complete the deployment with manual_commands.md")
        else:
            print("\n⚠️ Some issues during deployment")
    else:
        print("\n❌ Cannot establish SSH connection")
        print("Please check VPS credentials or network connectivity")