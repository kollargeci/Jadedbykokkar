#!/usr/bin/env python3
"""
Test GPT-OSS-120B model on Cerebras API
"""

import os
from cerebras.cloud.sdk import Cerebras

def main():
    # Check API key
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        print("❌ CEREBRAS_API_KEY environment variable is missing!")
        return
    
    client = Cerebras(api_key=api_key)
    
    try:
        print("🚀 Testing GPT-OSS-120B model...")
        print("🧠 Model: gpt-oss-120b")
        print("-" * 50)
        
        # Test with your original parameters but fixed
        stream = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant powered by GPT-OSS-120B."
                },
                {
                    "role": "user",
                    "content": "Hello! Please confirm you are GPT-OSS-120B and introduce yourself."
                }
            ],
            model="gpt-oss-120b",
            stream=True,
            max_completion_tokens=2000,  # Reduced from 65536
            temperature=0.03,
            top_p=0.01
            # Removed reasoning_effort - not supported
        )
        
        response_text = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                response_text += content
        
        print("\n")
        print("-" * 50)
        print(f"✅ GPT-OSS-120B test successful! Response length: {len(response_text)} characters")
        
    except Exception as e:
        print(f"\n❌ Error with GPT-OSS-120B: {str(e)}")
        
        # Try alternative approach - check available models
        try:
            print("\n🔍 Let me check what GPT models are available...")
            # This might work to list models
            models_response = client.models.list()
            gpt_models = [model.id for model in models_response.data if 'gpt' in model.id.lower()]
            if gpt_models:
                print(f"Available GPT models: {gpt_models}")
            else:
                print("No GPT models found in available models list")
        except:
            print("Could not retrieve models list")

if __name__ == "__main__":
    main()