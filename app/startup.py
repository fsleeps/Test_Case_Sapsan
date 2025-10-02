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
from app.exceptions import SystemResourceError, ConfigurationError

logger = get_logger(__name__)


def get_system_information() -> Dict[str, Any]:
    """
    Get comprehensive system information.
    
    Returns:
        Dictionary containing system and dependency information
    """
    logger.debug("Gathering system information...")
    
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
            logger.debug(f"Dependency {name}: {version}")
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
        logger.debug(f"CUDA available: {system_info['cuda_available']}")
        
        # Get GPU information if available
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            logger.debug(f"CUDA devices found: {device_count}")
            
            for i in range(device_count):
                try:
                    gpu_info = {
                        "id": i,
                        "name": torch.cuda.get_device_name(i),
                        "memory_gb": torch.cuda.get_device_properties(i).total_memory / 1024**3
                    }
                    system_info["cuda_devices"].append(gpu_info)
                    logger.debug(f"GPU {i}: {gpu_info['name']} ({gpu_info['memory_gb']:.1f} GB)")
                except Exception as e:
                    log_exception(logger, e, f"getting info for GPU {i}")
                    
    except ImportError:
        logger.debug("PyTorch not available - CUDA check skipped")
    except Exception as e:
        log_exception(logger, e, "checking CUDA availability")
    
    logger.debug("System information gathering completed")
    return system_info


def log_system_information():
    """Log comprehensive system and dependency information."""
    info = get_system_information()
    
    logger.info("📋 System Information:")
    logger.info(f"   - Python version: {info['python_version']}")
    logger.info(f"   - Platform: {info['platform']}")
    logger.info(f"   - Architecture: {info['architecture']}")
    
    if info["dependencies"]:
        logger.info("📦 Dependency Versions:")
        for name, version in info["dependencies"].items():
            logger.info(f"   - {name.title()}: {version}")
    
    # Log GPU availability
    if info["cuda_available"]:
        logger.info(f"   - CUDA available: Yes (devices: {len(info['cuda_devices'])})")
        for gpu in info["cuda_devices"]:
            logger.info(f"     - GPU {gpu['id']}: {gpu['name']} ({gpu['memory_gb']:.1f} GB)")
    else:
        logger.info("   - CUDA available: No (CPU-only mode)")


def log_configuration_information(settings):
    """
    Log current application configuration.
    
    Args:
        settings: Application settings object
    """
    logger.info("⚙️  Configuration:")
    logger.info(f"   - API Title: {settings.api_title}")
    logger.info(f"   - API Version: {settings.api_version}")
    logger.info(f"   - Host: {settings.api_host}")
    logger.info(f"   - Port: {settings.api_port}")
    logger.info(f"   - Log Level: {settings.log_level}")
    
    logger.info("📁 Storage Configuration:")
    logger.info(f"   - Upload directory: {settings.upload_path}")
    logger.info(f"   - FAISS index directory: {settings.faiss_path}")
    logger.info(f"   - Database path: {settings.db_path}")
    logger.info(f"   - Max file size: {settings.max_file_size / 1024 / 1024:.1f} MB")
    
    logger.info("🔧 RAG Configuration:")
    logger.info(f"   - Chunk size: {settings.chunk_size}")
    logger.info(f"   - Chunk overlap: {settings.chunk_overlap}")
    logger.info(f"   - Top-K results: {settings.top_k}")
    
    logger.info("🤖 Model Configuration:")
    logger.info(f"   - LLM Model: {settings.model_name}")
    logger.info(f"   - Embedding Model: {settings.embedding_model}")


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
            logger.debug(f"Creating directory: {dir_path}")
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"   ✓ {description}: {dir_path}")
            
            # Verify directory is writable
            test_file = dir_path / ".write_test"
            try:
                test_file.touch()
                test_file.unlink()
                logger.debug(f"Directory write test passed: {dir_path}")
            except Exception as e:
                logger.warning(f"   ⚠️  Directory {dir_path} may not be writable: {e}")
                # Don't fail completely for write test failures
                
        except PermissionError as e:
            logger.error(f"   ❌ Permission denied creating {description} at {dir_path}: {e}")
            success = False
        except OSError as e:
            logger.error(f"   ❌ OS error creating {description} at {dir_path}: {e}")
            success = False
        except Exception as e:
            log_exception(logger, e, f"creating {description} at {dir_path}")
            success = False
    
    return success


def verify_system_requirements() -> bool:
    """
    Verify that system meets minimum requirements.
    
    Returns:
        True if system meets requirements, False otherwise
    """
    logger.info("🔍 Verifying system requirements...")
    
    requirements_met = True
    
    # Check Python version (minimum 3.8)
    python_version = sys.version_info
    if python_version < (3, 8):
        logger.error(f"   ❌ Python 3.8+ required, found {python_version.major}.{python_version.minor}")
        requirements_met = False
    else:
        logger.info(f"   ✓ Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check available memory (basic check)
    try:
        import psutil
        memory_info = psutil.virtual_memory()
        memory_gb = memory_info.total / 1024**3
        available_gb = memory_info.available / 1024**3
        
        logger.debug(f"Memory info: total={memory_gb:.1f}GB, available={available_gb:.1f}GB")
        
        if memory_gb < 8:
            logger.warning(f"   ⚠️  Low total memory: {memory_gb:.1f} GB (recommended: 16+ GB)")
        else:
            logger.info(f"   ✓ Total memory: {memory_gb:.1f} GB")
            
        if available_gb < 4:
            logger.warning(f"   ⚠️  Low available memory: {available_gb:.1f} GB")
        else:
            logger.info(f"   ✓ Available memory: {available_gb:.1f} GB")
            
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
        logger.info("   - Disk space check failed")
    
    # Check critical dependencies
    critical_deps = ["fastapi", "transformers", "torch", "sqlalchemy"]
    for dep in critical_deps:
        try:
            __import__(dep)
            logger.debug(f"Critical dependency {dep}: OK")
        except ImportError:
            logger.error(f"   ❌ Critical dependency missing: {dep}")
            requirements_met = False
        except Exception as e:
            log_exception(logger, e, f"checking dependency {dep}")
            logger.warning(f"   ⚠️  Error checking dependency {dep}")
    
    if requirements_met:
        logger.info("   ✓ All system requirements met")
    else:
        logger.error("   ❌ Some system requirements not met")
    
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
        logger.info("=" * 70)
        logger.info("🚀 INITIALIZING DOCUMENT QA SYSTEM")
        logger.info("=" * 70)
        
        # Log system information
        log_system_information()
        
        # Log configuration
        log_configuration_information(settings)
        
        # Verify system requirements
        if not verify_system_requirements():
            logger.warning("⚠️  System may not meet recommended requirements")
        
        # Create directories
        logger.info("📁 Creating data directories...")
        if not create_data_directories(settings):
            logger.error("❌ Failed to create required directories")
            return False
        logger.info("✓ Data directories created successfully")
        
        logger.info("=" * 70)
        logger.info("✅ SYSTEM INITIALIZATION COMPLETED")
        logger.info("=" * 70)
        
        return True
        
    except Exception as e:
        logger.error("=" * 70)
        logger.error("❌ SYSTEM INITIALIZATION FAILED!")
        logger.error(f"Error: {e}")
        logger.error("=" * 70)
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