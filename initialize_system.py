#!/usr/bin/env python3
"""
Standalone system initialization script for Document QA System.

This script can be run independently to initialize the system
without starting the FastAPI server. It performs:
- System requirements verification
- Directory creation
- Configuration validation
- Dependency checks

Usage:
    python initialize_system.py
    
Exit codes:
    0: Success
    1: Initialization failed
"""

import sys
import logging
from pathlib import Path

# Add app directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings
from app.startup import initialize_system


def setup_standalone_logging():
    """Setup logging for standalone execution."""
    # Create logs directory
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Configure logging
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(logs_dir / "initialization.log", encoding='utf-8')
        ]
    )


def main():
    """Main initialization function."""
    # Setup logging
    setup_standalone_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("Starting standalone system initialization...")
    
    try:
        # Run complete system initialization
        success = initialize_system(settings)
        
        if success:
            logger.info("✅ System initialization completed successfully!")
            logger.info("You can now start the API server with: uvicorn app.main:app --host 0.0.0.0 --port 8000")
            return 0
        else:
            logger.error("❌ System initialization failed!")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Initialization interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error during initialization: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())