#!/usr/bin/env python3
"""
Simple test script to verify the web interface is working
"""

import requests
import time
import subprocess
import sys
from pathlib import Path

def test_web_interface():
    """Test if the web interface is accessible."""
    print("🧪 Testing AI Data Synthesis Agent Web Interface...")
    
    try:
        # Test if server responds
        response = requests.get('http://localhost:5001', timeout=5)
        
        if response.status_code == 200:
            print("✅ Web interface is accessible!")
            print(f"📄 Response length: {len(response.text)} characters")
            
            # Check if key elements are present
            if 'Datatoolpack' in response.text:
                print("✅ Datatoolpack branding found")
            if 'AutoData Agent' in response.text:
                print("✅ AutoData Agent title found")
            if 'socket.io' in response.text:
                print("✅ Socket.IO integration found")
            if 'chat-messages' in response.text:
                print("✅ Chat interface found")
                
            print("\n🎉 Web interface test passed!")
            return True
        else:
            print(f"❌ Server responded with status code: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to web interface at http://localhost:5001")
        print("💡 Make sure the server is running: python interfaces/web/run_web.py")
        return False
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False

if __name__ == '__main__':
    success = test_web_interface()
    sys.exit(0 if success else 1)