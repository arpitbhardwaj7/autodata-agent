#!/usr/bin/env python3
"""
Startup script for the AI Data Synthesis Agent Web Interface
"""

import os
import sys
import logging
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def check_environment():
    """Check if required environment variables are set."""
    required_vars = ['ANTHROPIC_API_KEY']
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        logger.warning(f"Missing environment variables: {', '.join(missing_vars)}")
        logger.warning("Running in DEMO MODE - set ANTHROPIC_API_KEY for full AI integration")
        return True  # Allow demo mode
    
    return True

def main():
    """Main entry point."""
    logger.info("🚀 Starting AI Data Synthesis Agent Web Interface...")
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        env_path = project_root / '.env'
        if env_path.exists():
            load_dotenv(env_path)
            logger.info(f"Loaded environment from {env_path}")
        else:
            logger.warning("No .env file found, using system environment variables")
    except ImportError:
        logger.warning("python-dotenv not installed, using system environment variables")
    
    # Check environment
    if not check_environment():
        sys.exit(1)
    
    # Import and run the Flask app from current directory
    try:
        # Change to web interface directory to ensure we import the local app.py
        web_dir = Path(__file__).parent
        original_cwd = os.getcwd()
        os.chdir(web_dir)
        
        # Remove project root from path temporarily to avoid conflicts
        if str(project_root) in sys.path:
            sys.path.remove(str(project_root))
        
        # Now import the local app.py (not the root one)
        import app as web_app
        app = web_app.app
        socketio = web_app.socketio
        
        # Restore original directory
        os.chdir(original_cwd)
        
        # Configuration
        host = os.getenv('WEB_HOST', '0.0.0.0')
        port = int(os.getenv('WEB_PORT', 5001))
        debug = os.getenv('FLASK_ENV') == 'development'
        
        logger.info(f"🌐 Web interface will be available at: http://localhost:{port}")
        logger.info(f"🤖 Agent backend: {os.getenv('BACKEND_BASE_URL', 'Not configured')}")
        logger.info(f"🔑 Claude API: {'Configured' if os.getenv('ANTHROPIC_API_KEY') else 'Not configured'}")
        
        # Start the server
        socketio.run(
            app,
            host=host,
            port=port,
            debug=debug,
            allow_unsafe_werkzeug=True  # For development
        )
        
    except ImportError as e:
        logger.error(f"Failed to import Flask app: {e}")
        logger.error("Make sure you've installed the requirements: pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to start web interface: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()