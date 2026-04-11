#!/usr/bin/env python3
"""
Script to run the AI Data Synthesis Agent.
"""

import sys
import os
import asyncio
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agent.main import main

if __name__ == "__main__":
    print("🚀 Starting AI Data Synthesis Agent...")
    print("Make sure you have set your ANTHROPIC_API_KEY environment variable.")
    print()
    
    # Check for API key
    if not os.getenv('ANTHROPIC_API_KEY'):
        print("❌ Error: ANTHROPIC_API_KEY environment variable not set")
        print("Please set it with: export ANTHROPIC_API_KEY=your_api_key_here")
        sys.exit(1)
    
    # Run the agent
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Agent stopped by user")
    except Exception as e:
        print(f"❌ Error running agent: {e}")
        sys.exit(1)