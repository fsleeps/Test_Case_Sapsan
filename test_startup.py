#!/usr/bin/env python3
"""
Test script for startup functionality.

This script tests the startup components without starting the full FastAPI server.
"""

import sys
import logging
from pathlib import Path

# Add app directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings
from app.startup import (
    get_system_information,
    log_system_information,
    log_configuration_information,
    create_data_directories,
    verify_system_requirements,
    initialize_system
)


def setup_test_logging():
    """Setup logging for testing."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def test_system_information():
    """Test system information gathering."""
    print("Testing system information gathering...")
    
    info = get_system_information()
    
    assert "python_version" in info
    assert "platform" in info
    assert "architecture" in info
    assert "dependencies" in info
    assert "cuda_available" in info
    assert "cuda_devices" in info
    
    print("✓ System information gathering works")


def test_configuration_logging():
    """Test configuration logging."""
    print("Testing configuration logging...")
    
    # This should not raise any exceptions
    log_configuration_information(settings)
    
    print("✓ Configuration logging works")


def test_directory_creation():
    """Test directory creation."""
    print("Testing directory creation...")
    
    success = create_data_directories(settings)
    
    assert success, "Directory creation failed"
    
    # Verify directories exist
    assert settings.upload_path.exists(), "Upload directory not created"
    assert settings.faiss_path.exists(), "FAISS directory not created"
    assert settings.db_path.parent.exists(), "Database directory not created"
    assert Path("logs").exists(), "Logs directory not created"
    
    print("✓ Directory creation works")


def test_system_requirements():
    """Test system requirements verification."""
    print("Testing system requirements verification...")
    
    # This should return True or False without raising exceptions
    result = verify_system_requirements()
    
    assert isinstance(result, bool), "System requirements check should return boolean"
    
    print("✓ System requirements verification works")


def main():
    """Run all startup tests."""
    setup_test_logging()
    
    print("=" * 60)
    print("TESTING STARTUP FUNCTIONALITY")
    print("=" * 60)
    
    try:
        test_system_information()
        test_configuration_logging()
        test_directory_creation()
        test_system_requirements()
        
        print("=" * 60)
        print("✅ ALL STARTUP TESTS PASSED!")
        print("=" * 60)
        
        return 0
        
    except Exception as e:
        print("=" * 60)
        print(f"❌ STARTUP TEST FAILED: {e}")
        print("=" * 60)
        logging.error("Test error details:", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())