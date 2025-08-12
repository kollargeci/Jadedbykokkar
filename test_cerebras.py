
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JADED - Cerebras AI teszt script
Magyar nyelvű AI válaszokkal - JAVÍTOTT VERZIÓ
"""

import os
from cerebras.cloud.sdk import Cerebras

# Digitális ujjlenyomat - JADED_CEREBRAS_TEST_2025_01_15_MAGYAR_AI_PLATFORM
DIGITAL_FINGERPRINT = "JADED_CEREBRAS_2025_MAGYAR_TELJES_KOD_JAVITVA"

def main():
    """Cerebras API teszt javított paraméterekkel"""
    
    # API key ellenőrzés
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        print("❌ CEREBRAS_API_KEY környezeti változó hiányzik!")
        print("Kérlek add meg a Secrets menüben.")
        return
    
    # Cerebras kliens inicializálás
    client = Cerebras(api_key=api_key)
    
    try:
        print("🚀 Cerebras API teszt indítása...")
        print("🧠 Modell: llama3.1-70b")
        print("🌐 Platform: JADED Multi-Language AI")
        print("-" * 50)
        
        # Streaming válasz JAVÍTOTT paraméterekkel
        stream = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "Te a JADED Multi-Language AI Platform része vagy. Válaszolj magyarul, legyen informatív és precíz. A platform 12 programozási nyelvet támogat és tudományos kutatásokra specializálódott."
                },
                {
                    "role": "user",
                    "content": "Mutatkozz be röviden és magyarázd el, mire képes a JADED platform!"
                }
            ],
            model="llama3.1-70b",  # ✅ JAVÍTVA: Érvényes Cerebras modell
            stream=True,
            max_completion_tokens=2000,  # ✅ JAVÍTVA: Ésszerű limit (65536 helyett)
            temperature=0.3,  # ✅ JAVÍTVA: Kiegyensúlyozott érték (0.03 helyett)
            top_p=0.9  # ✅ JAVÍTVA: Jobb diverzitás (0.01 helyett)
            # ✅ ELTÁVOLÍTVA: reasoning_effort - nem támogatott Cerebras-nál
        )
        
        # Válasz megjelenítése
        response_text = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                response_text += content
        
        print("\n")
        print("-" * 50)
        print(f"✅ Teszt sikeres! Válasz hossza: {len(response_text)} karakter")
        print(f"🔐 Ujjlenyomat: {DIGITAL_FINGERPRINT}")
        
    except Exception as e:
        print(f"\n❌ Hiba történt: {str(e)}")
        print("Ellenőrizd az API key-t és a hálózati kapcsolatot.")
        print("\n📋 Főbb hibaokok:")
        print("• Érvénytelen API key")
        print("• Hálózati kapcsolat probléma") 
        print("• Nem támogatott modell vagy paraméter")

if __name__ == "__main__":
    main()
