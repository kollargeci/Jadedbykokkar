#!/usr/bin/env python3
"""
Corrected Cerebras API Example
Fixed version of the user's code with proper parameters and error handling
"""

import os
from cerebras.cloud.sdk import Cerebras

def main():
    # Check if API key exists
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        print("❌ CEREBRAS_API_KEY environment variable is missing!")
        print("Please add it in the Secrets panel.")
        return
    
    # Initialize Cerebras client
    client = Cerebras(api_key=api_key)
    
    try:
        print("🚀 Starting Cerebras API test...")
        print("🧠 Model: llama3.1-8b")
        print("-" * 50)
        
        # Create streaming completion with corrected parameters
        stream = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant. Provide clear and informative responses."
                    # Fixed: Added proper system message instead of empty string
                },
                {
                    "role": "user", 
                    "content": "Hello! Please introduce yourself and explain what you can do."
                }
            ],
            model="llama3.1-8b",  # Fixed: Using available Cerebras model 
            stream=True,
            max_completion_tokens=2000,  # Reduced from 65536 to reasonable limit
            temperature=0.3,  # Adjusted from 0.03
            top_p=0.9  # Adjusted from 0.01
            # Removed: reasoning_effort - not supported by Cerebras API
        )
        
        # Display response
        response_text = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                response_text += content
        
        print("\n")
        print("-" * 50)
        print(f"✅ Test successful! Response length: {len(response_text)} characters")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("Please check your API key and network connection.")

if __name__ == "__main__":
    main()