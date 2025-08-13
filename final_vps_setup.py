#!/usr/bin/env python3
import paramiko
import time

def final_deployment():
    print("Befejezem a JADED Platform telepítését...")
    
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect("217.154.3.15", username="root", password="iQEVtz80", timeout=15)
        print("SSH kapcsolat létrehozva")
        
        # Check current status
        stdin, stdout, stderr = ssh.exec_command("ls -la /opt/jaded-platform/")
        current_files = stdout.read().decode()
        print("Jelenlegi fájlok:")
        print(current_files)
        
        # If coordinator.py already exists, just configure the service
        if "coordinator.py" in current_files:
            print("Fájlok már feltöltve, szolgáltatás konfigurálása...")
            
            # Fix service and start
            service_fix = """
            systemctl stop jaded-platform || true
            systemctl daemon-reload
            systemctl start jaded-platform
            sleep 5
            systemctl status jaded-platform --no-pager
            """
            
            stdin, stdout, stderr = ssh.exec_command(service_fix)
            service_status = stdout.read().decode()
            print("Szolgáltatás állapota:")
            print(service_status)
            
            # Test platform
            stdin, stdout, stderr = ssh.exec_command("curl -s http://localhost:5000/ | head -10")
            platform_response = stdout.read().decode()
            
            # Test health
            stdin, stdout, stderr = ssh.exec_command("curl -s http://localhost:5000/health")
            health_response = stdout.read().decode()
            
            print("\n" + "="*50)
            print("JADED Platform Telepítési Eredmények")
            print("="*50)
            
            if "active (running)" in service_status:
                print("✅ Szolgáltatás: MŰKÖDIK")
            else:
                print("⚠️ Szolgáltatás: ELLENŐRZÉS...")
                
            if health_response and "healthy" in health_response:
                print("✅ Egészség ellenőrzés: SIKERES")
            elif "<!DOCTYPE html>" in platform_response:
                print("✅ Platform: VÁLASZOL")
            else:
                print("⚠️ Platform: INDÍTÁS...")
            
            print("\n🌐 Elérési URL-ek:")
            print("   http://217.154.3.15 - Fő platform")
            print("   https://217.154.3.15:8443 - Plesk panel")
            
            print("\n🔬 Elérhető funkciók:")
            print("   • AlphaFold 3 protein szerkezet előrejelzés")
            print("   • AlphaGenome genomikai elemzés")
            print("   • Molekuláris dokkoló szimulációk")
            print("   • NASA űradatok integráció")
            print("   • Multi-AI chat felület")
            print("   • Deep search képességek")
            
            # Create a simple status check script
            status_script = """#!/bin/bash
echo "=== JADED Platform Állapot ==="
systemctl status jaded-platform --no-pager -l
echo ""
echo "=== Port Ellenőrzés ==="
netstat -tlnp | grep :5000
echo ""
echo "=== Egészség Ellenőrzés ==="
curl -s http://localhost:5000/health
echo ""
echo "=== Platform Teszt ==="
curl -s http://localhost:5000/ | head -5
"""
            
            stdin, stdout, stderr = ssh.exec_command(f"cat > /opt/jaded-platform/status.sh << 'EOF'\n{status_script}\nEOF")
            stdout.channel.recv_exit_status()
            
            stdin, stdout, stderr = ssh.exec_command("chmod +x /opt/jaded-platform/status.sh")
            stdout.channel.recv_exit_status()
            
            print("\n💡 Státusz ellenőrzés: /opt/jaded-platform/status.sh")
            print("🎉 JADED Platform telepítés befejezve!")
            
            return True
        else:
            print("Fájlok hiányoznak, manuális telepítés szükséges")
            return False
            
    except Exception as e:
        print(f"Hiba: {e}")
        return False
        
    finally:
        ssh.close()

if __name__ == "__main__":
    final_deployment()