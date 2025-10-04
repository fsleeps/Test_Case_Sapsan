"""
Startup initialization module for Document QA System.

This module contains all startup-related functions that can be used
both by the FastAPI application and standalone initialization scripts.
"""

import sys
import platform
from pathlib import Path
from typing import Dict, Any

from app.logging_config import get_logger, log_exception
# Removed unused exception imports

logger = get_logger(__name__)


def get_system_information() -> Dict[str, Any]:
    """
    Get comprehensive system information.
    
    Returns:
        Dictionary containing system and dependency information
    """
    system_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "architecture": platform.architecture()[0],
        "dependencies": {},
        "cuda_available": False,
        "cuda_devices": []
    }
    
    # Try to import and get version info for each dependency
    dependencies_to_check = [
        ("fastapi", "fastapi"),
        ("transformers", "transformers"),
        ("sentence_transformers", "sentence_transformers"),
        ("torch", "torch"),
        ("faiss", "faiss"),
        ("sqlalchemy", "sqlalchemy"),
        ("pydantic", "pydantic"),
        ("uvicorn", "uvicorn"),
    ]
    
    for name, module_name in dependencies_to_check:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "unknown")
            system_info["dependencies"][name] = version
        except ImportError as e:
            logger.warning(f"Could not import {module_name}: {e}")
            system_info["dependencies"][name] = "not installed"
        except Exception as e:
            log_exception(logger, e, f"checking version for {module_name}")
            system_info["dependencies"][name] = "error"
    
    # Check CUDA availability
    try:
        import torch
        system_info["cuda_available"] = torch.cuda.is_available()
        
        # Get GPU information if available
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            
            for i in range(device_count):
                try:
                    gpu_info = {
                        "id": i,
                        "name": torch.cuda.get_device_name(i),
                        "memory_gb": torch.cuda.get_device_properties(i).total_memory / 1024**3
                    }
                    system_info["cuda_devices"].append(gpu_info)
                except Exception as e:
                    log_exception(logger, e, f"getting info for GPU {i}")
                    
    except ImportError:
        pass
    except Exception as e:
        log_exception(logger, e, "checking CUDA availability")
    return system_info


def log_system_information():
    """Log comprehensive system and dependency information."""
    # System information gathering removed - only log warnings/errors


def log_configuration_information(settings):
    """
    Log current application configuration.
    
    Args:
        settings: Application settings object
    """
    # Configuration logging removed - only log warnings/errors


def create_data_directories(settings) -> bool:
    """
    Create all necessary data directories.
    
    Args:
        settings: Application settings object
        
    Returns:
        True if all directories created successfully, False otherwise
    """
    directories = [
        (settings.upload_path, "Upload directory for DOCX files"),
        (settings.faiss_path, "FAISS vector store indices"),
        (settings.db_path.parent, "SQLite database directory"),
        (Path("logs"), "Application logs directory"),
    ]
    
    success = True
    
    for dir_path, description in directories:
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Verify directory is writable
            test_file = dir_path / ".write_test"
            try:
                test_file.touch()
                test_file.unlink()
            except Exception as e:
                logger.warning(f"Directory {dir_path} may not be writable: {e}")
                
        except PermissionError as e:
            logger.error(f"Permission denied creating {description} at {dir_path}: {e}")
            success = False
        except OSError as e:
            logger.error(f"OS error creating {description} at {dir_path}: {e}")
            success = False
        except Exception as e:
            log_exception(logger, e, f"creating {description} at {dir_path}")
            success = False
    
    return success


def verify_gpu_setup() -> bool:
    """
    Verify GPU setup and configuration.
    
    Returns:
        True if GPU is properly configured, False otherwise
    """
    gpu_available = False
    
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            
            for i in range(gpu_count):
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                
                if gpu_memory < 6:
                    logger.warning(f"GPU {i} has limited memory ({gpu_memory:.1f}GB) - consider using smaller models")
            
            gpu_available = True
            
            # Test GPU memory allocation
            try:
                test_tensor = torch.randn(1000, 1000).cuda()
                del test_tensor
                torch.cuda.empty_cache()
            except Exception as e:
                logger.warning(f"GPU memory test failed: {e}")
                
        else:
            logger.warning("CUDA not available - using CPU mode")
            
    except ImportError:
        logger.warning("PyTorch not available - cannot check GPU")
    except Exception as e:
        logger.error(f"GPU check failed: {e}")
    
    # Check FAISS GPU support
    try:
        import faiss
        if hasattr(faiss, 'StandardGpuResources') and gpu_available:
            try:
                gpu_res = faiss.StandardGpuResources()
            except Exception as e:
                logger.warning(f"FAISS GPU initialization failed: {e}")
    except ImportError:
        logger.warning("FAISS not available")
    
    return gpu_available


def verify_system_requirements() -> bool:
    """
    Verify that system meets minimum requirements.
    
    Returns:
        True if system meets requirements, False otherwise
    """
    requirements_met = True
    
    # Check Python version (minimum 3.8)
    python_version = sys.version_info
    if python_version < (3, 8):
        logger.error(f"Python 3.8+ required, found {python_version.major}.{python_version.minor}")
        requirements_met = False
    
    # Check available memory (basic check)
    try:
        import psutil
        memory_info = psutil.virtual_memory()
        memory_gb = memory_info.total / 1024**3
        available_gb = memory_info.available / 1024**3
        
        if memory_gb < 8:
            logger.warning(f"Low total memory: {memory_gb:.1f} GB (recommended: 16+ GB)")
            
        if available_gb < 4:
            logger.warning(f"Low available memory: {available_gb:.1f} GB")
            
    except ImportError:
        logger.info("   - Memory check skipped (psutil not available)")
    except Exception as e:
        log_exception(logger, e, "checking system memory")
        logger.info("   - Memory check failed")
    
    # Check disk space
    try:
        import shutil
        usage = shutil.disk_usage(".")
        free_space_gb = usage.free / 1024**3
        total_space_gb = usage.total / 1024**3
        
        logger.debug(f"Disk space: total={total_space_gb:.1f}GB, free={free_space_gb:.1f}GB")
        
        if free_space_gb < 10:
            logger.warning(f"   ⚠️  Low disk space: {free_space_gb:.1f} GB free (recommended: 20+ GB)")
        else:
            logger.info(f"   ✓ Available disk space: {free_space_gb:.1f} GB")
            
    except Exception as e:
        log_exception(logger, e, "checking disk space")
    
    # Check critical dependencies
    critical_deps = ["fastapi", "transformers", "torch", "sqlalchemy"]
    for dep in critical_deps:
        try:
            __import__(dep)
        except ImportError:
            logger.error(f"Critical dependency missing: {dep}")
            requirements_met = False
        except Exception as e:
            log_exception(logger, e, f"checking dependency {dep}")
            logger.warning(f"Error checking dependency {dep}")
    
    if not requirements_met:
        logger.error("Some system requirements not met")
    
    return requirements_met


def initialize_system(settings) -> bool:
    """
    Complete system initialization.
    
    Args:
        settings: Application settings object
        
    Returns:
        True if initialization successful, False otherwise
    """
    try:
        # Log system information
        log_system_information()
        
        # Log configuration
        log_configuration_information(settings)
        
        # Verify system requirements
        if not verify_system_requirements():
            logger.warning("System may not meet recommended requirements")
        
        # Verify GPU setup
        gpu_available = verify_gpu_setup()
        if not gpu_available:
            logger.warning("Running in CPU mode - expect slower performance")
        
        # Create directories
        if not create_data_directories(settings):
            logger.error("Failed to create required directories")
            return False
        
        return True
        
    except Exception as e:
        logger.error("System initialization failed!")
        logger.error(f"Error: {e}")
        logger.error("Initialization error details:", exc_info=True)
        return False


if __name__ == "__main__":
    """Standalone initialization script."""
    import logging
    from app.config import settings
    
    # Setup basic logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Run initialization
    success = initialize_system(settings)
    sys.exit(0 if success else 1)