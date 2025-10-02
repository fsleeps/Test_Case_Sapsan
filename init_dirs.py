#!/usr/bin/env python3
"""
Script to initialize data directories for the Document QA System.
This script creates all necessary directories for storing files, FAISS indices, and the database.

This is a lightweight version that only creates directories.
For full system initialization, use initialize_system.py instead.
"""

import sys
import logging
from pathlib import Path

# Add app directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings
from app.startup import create_data_directories


def main():
    """Initialize all required data directories."""
    print("Initializing data directories for Document QA System...")
    print("-" * 60)
    
    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    try:
        # Create directories using the startup module
        success = create_data_directories(settings)
        
        print("-" * 60)
        
        if success:
            print("✓ All directories initialized successfully!")
            print("For full system initialization, run: python initialize_system.py")
            return 0
        else:
            print("✗ Some directories failed to initialize. Please check errors above.", file=sys.stderr)
            return 1
            
    except Exception as e:
        print(f"✗ Error during directory initialization: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
