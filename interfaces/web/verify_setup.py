#!/usr/bin/env python3
"""
Verification script for AI Data Synthesis Agent Web Interface
"""

import sys
import os
from pathlib import Path

def verify_setup():
    """Verify the web interface setup is correct."""
    print("🔍 Verifying AI Data Synthesis Agent Web Interface Setup...")
    print("=" * 60)
    
    # Check Python version
    python_version = sys.version_info
    print(f"🐍 Python Version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    else:
        print("✅ Python version OK")
    
    # Check required files
    required_files = [
        'app.py',
        'run_web.py', 
        'requirements.txt',
        'templates/index.html',
        'uploads'
    ]
    
    print("\n📁 Checking Required Files:")
    all_files_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - MISSING")
            all_files_exist = False
    
    # Check imports
    print("\n📦 Checking Dependencies:")
    try:
        import flask
        print(f"✅ Flask {flask.__version__}")
    except ImportError:
        print("❌ Flask - MISSING")
        all_files_exist = False
    
    try:
        import flask_socketio
        print(f"✅ Flask-SocketIO {flask_socketio.__version__}")
    except ImportError:
        print("❌ Flask-SocketIO - MISSING")
        all_files_exist = False
    
    try:
        from dotenv import load_dotenv
        print("✅ python-dotenv")
    except ImportError:
        print("❌ python-dotenv - MISSING")
        all_files_exist = False
    
    # Check Flask app
    print("\n🚀 Testing Flask App Import:")
    try:
        # Import from local app.py (not root)
        import app as web_app
        print("✅ Flask app imports successfully")
        
        # Check if we're in demo mode
        mode = "Demo Mode (mock responses)" if web_app.DEMO_MODE else "Full Mode (Claude AI)"
        print(f"🎮 Running in: {mode}")
        
    except Exception as e:
        print(f"❌ Flask app import failed: {e}")
        all_files_exist = False
    
    # Check environment
    print("\n🔑 Environment Check:")
    env_path = Path('../../.env')
    if env_path.exists():
        print("✅ .env file found")
        
        # Check for API key
        with open(env_path) as f:
            content = f.read()
            if 'ANTHROPIC_API_KEY' in content:
                print("✅ ANTHROPIC_API_KEY configured")
            else:
                print("⚠️ ANTHROPIC_API_KEY not set (demo mode only)")
    else:
        print("⚠️ .env file not found (demo mode only)")
    
    print("\n" + "=" * 60)
    
    if all_files_exist:
        print("🎉 Setup verification PASSED!")
        print("\n🚀 Ready to run:")
        print("   python run_web.py")
        print("\n🌐 Then visit:")
        print("   http://localhost:5001")
        return True
    else:
        print("❌ Setup verification FAILED!")
        print("\n🔧 To fix issues:")
        print("   pip install -r requirements.txt")
        return False

if __name__ == '__main__':
    success = verify_setup()
    sys.exit(0 if success else 1)