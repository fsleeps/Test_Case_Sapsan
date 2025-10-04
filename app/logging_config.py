"""
Comprehensive logging configuration for the Document QA System.

This module provides centralized logging setup with different levels,
formatters, and handlers for various components of the system.
"""
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
from app.config import settings


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors to console output."""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record):
        # Add color to levelname
        if hasattr(record, 'levelname'):
            color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
            record.levelname = f"{color}{record.levelname}{self.COLORS['RESET']}"
        
        return super().format(record)


class RequestResponseFilter(logging.Filter):
    """Filter to add request/response context to log records."""
    
    def filter(self, record):
        # Add request ID if available (can be set by middleware)
        if not hasattr(record, 'request_id'):
            record.request_id = getattr(self, '_current_request_id', 'N/A')
        return True


def setup_logging(
    log_level: Optional[str] = None,
    log_dir: Optional[str] = None,
    enable_colors: bool = True,
    max_file_size: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5
) -> None:
    """
    Configure comprehensive application logging.
    
    Sets up logging with both console and file output, configures
    appropriate log levels for different modules, and creates
    necessary log directories.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files (default: "logs")
        enable_colors: Whether to enable colored console output
        max_file_size: Maximum size for log files before rotation
        backup_count: Number of backup files to keep
    """
    # Use settings if parameters not provided
    log_level = log_level or settings.log_level
    log_dir = log_dir or "logs"
    
    # Create logs directory if it doesn't exist
    logs_path = Path(log_dir)
    logs_path.mkdir(exist_ok=True)
    
    # Determine log level
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Clear any existing handlers to prevent duplication
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.handlers.clear()
    
    # Also clear handlers from any existing app loggers
    for name in list(logging.Logger.manager.loggerDict.keys()):
        if name.startswith('app.'):
            logger = logging.getLogger(name)
            logger.handlers.clear()
    
    # Configure formatters
    detailed_format = (
        '%(asctime)s - %(name)s - %(levelname)s - '
        '[%(filename)s:%(lineno)d] - %(funcName)s() - %(message)s'
    )
    
    simple_format = '%(asctime)s - %(levelname)s - %(message)s'
    
    # Console formatter (with or without colors)
    if enable_colors and sys.stdout.isatty():
        console_formatter = ColoredFormatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
    else:
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
    
    # File formatters
    detailed_formatter = logging.Formatter(
        detailed_format,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    error_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - '
        '%(funcName)s() - %(message)s\n'
        'Exception: %(exc_info)s\n' + '-' * 80,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Create handlers
    handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(console_formatter)
    handlers.append(console_handler)
    
    # Main application log file (rotating)
    app_log_file = logs_path / "app.log"
    app_handler = logging.handlers.RotatingFileHandler(
        app_log_file,
        maxBytes=max_file_size,
        backupCount=backup_count,
        encoding='utf-8'
    )
    app_handler.setLevel(numeric_level)
    app_handler.setFormatter(detailed_formatter)
    handlers.append(app_handler)
    
    # Error log file (ERROR and above only)
    error_log_file = logs_path / "error.log"
    error_handler = logging.handlers.RotatingFileHandler(
        error_log_file,
        maxBytes=max_file_size,
        backupCount=backup_count,
        encoding='utf-8'
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(error_formatter)
    handlers.append(error_handler)
    
    # API access log file
    access_log_file = logs_path / "access.log"
    access_handler = logging.handlers.RotatingFileHandler(
        access_log_file,
        maxBytes=max_file_size,
        backupCount=backup_count,
        encoding='utf-8'
    )
    access_handler.setLevel(logging.INFO)
    access_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    # Performance log file
    perf_log_file = logs_path / "performance.log"
    perf_handler = logging.handlers.RotatingFileHandler(
        perf_log_file,
        maxBytes=max_file_size,
        backupCount=backup_count,
        encoding='utf-8'
    )
    perf_handler.setLevel(logging.INFO)
    perf_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    # Configure root logger
    root_logger.setLevel(numeric_level)
    for handler in handlers:
        root_logger.addHandler(handler)
    
    # Configure specific loggers
    configure_module_loggers(numeric_level, access_handler, perf_handler)
    
    # Log the logging configuration
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("🔧 LOGGING CONFIGURATION")
    logger.info("=" * 60)
    logger.info(f"Log Level: {log_level.upper()}")
    logger.info(f"Log Directory: {logs_path.absolute()}")
    logger.info(f"Console Colors: {'Enabled' if enable_colors else 'Disabled'}")
    logger.info(f"Log Files:")
    logger.info(f"  - Application: {app_log_file}")
    logger.info(f"  - Errors: {error_log_file}")
    logger.info(f"  - Access: {access_log_file}")
    logger.info(f"  - Performance: {perf_log_file}")
    logger.info(f"File Rotation: {max_file_size // (1024*1024)}MB, {backup_count} backups")
    logger.info("=" * 60)


def configure_module_loggers(
    app_level: int,
    access_handler: logging.Handler,
    perf_handler: logging.Handler
) -> None:
    """Configure logging levels for different modules."""
    
    # Application modules - use app level
    app_modules = [
        "app",
        "app.main",
        "app.file_handler",
        "app.database",
        "app.rag_pipeline",
        "app.vector_store",
        "app.embedding_model",
        "app.llm_manager",
        "app.document_processor",
        "app.startup",
        "app.exceptions"
    ]
    
    for module in app_modules:
        logger = logging.getLogger(module)
        logger.setLevel(app_level)
    
    # Create specialized loggers
    
    # Access logger for HTTP requests
    access_logger = logging.getLogger("app.access")
    access_logger.setLevel(logging.INFO)
    access_logger.addHandler(access_handler)
    access_logger.propagate = False  # Don't propagate to root logger
    
    # Performance logger for timing information
    perf_logger = logging.getLogger("app.performance")
    perf_logger.setLevel(logging.INFO)
    perf_logger.addHandler(perf_handler)
    perf_logger.propagate = False
    
    # External libraries - reduce noise but keep important messages
    external_loggers = {
        "uvicorn": logging.INFO,
        "uvicorn.access": logging.WARNING,  # Reduce access log noise
        "fastapi": logging.INFO,
        "transformers": logging.WARNING,
        "sentence_transformers": logging.WARNING,
        "torch": logging.WARNING,
        "huggingface_hub": logging.WARNING,
        "faiss": logging.WARNING,
        "sqlalchemy": logging.WARNING,
        "sqlalchemy.engine": logging.WARNING,
        "httpx": logging.WARNING,
        "urllib3": logging.WARNING,
    }
    
    for module, level in external_loggers.items():
        logging.getLogger(module).setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for the specified module.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)


def get_access_logger() -> logging.Logger:
    """Get the access logger for HTTP request logging."""
    return logging.getLogger("app.access")


def get_performance_logger() -> logging.Logger:
    """Get the performance logger for timing information."""
    return logging.getLogger("app.performance")


def log_exception(logger: logging.Logger, exc: Exception, context: str = "") -> None:
    """
    Log an exception with full traceback and context.
    
    Args:
        logger: Logger instance to use
        exc: Exception to log
        context: Additional context information
    """
    context_msg = f" ({context})" if context else ""
    logger.error(f"Exception occurred{context_msg}: {exc}", exc_info=True)


def log_performance(operation: str, duration: float, **kwargs) -> None:
    """
    Log performance information.
    
    Args:
        operation: Name of the operation
        duration: Duration in seconds
        **kwargs: Additional performance metrics
    """
    perf_logger = get_performance_logger()
    
    metrics = [f"duration={duration:.3f}s"]
    for key, value in kwargs.items():
        metrics.append(f"{key}={value}")
    
    perf_logger.info(f"PERF: {operation} - {', '.join(metrics)}")


def log_request(method: str, url: str, status_code: int, duration: float, **kwargs) -> None:
    """
    Log HTTP request information.
    
    Args:
        method: HTTP method
        url: Request URL
        status_code: Response status code
        duration: Request duration in seconds
        **kwargs: Additional request information
    """
    access_logger = get_access_logger()
    
    # Build log message
    msg_parts = [
        f"{method} {url}",
        f"status={status_code}",
        f"duration={duration:.3f}s"
    ]
    
    for key, value in kwargs.items():
        msg_parts.append(f"{key}={value}")
    
    access_logger.info(" - ".join(msg_parts))


class LoggingContext:
    """Context manager for adding context to log messages."""
    
    def __init__(self, logger: logging.Logger, **context):
        self.logger = logger
        self.context = context
        self.old_context = {}
    
    def __enter__(self):
        # Store old context and set new context
        for key, value in self.context.items():
            if hasattr(self.logger, key):
                self.old_context[key] = getattr(self.logger, key)
            setattr(self.logger, key, value)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore old context
        for key in self.context:
            if key in self.old_context:
                setattr(self.logger, key, self.old_context[key])
            else:
                delattr(self.logger, key)


def setup_request_logging():
    """Setup request-specific logging context."""
    # This can be called from middleware to set request-specific context
    pass