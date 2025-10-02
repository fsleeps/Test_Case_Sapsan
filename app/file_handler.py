"""
File Handler module for managing file uploads and validation.
"""

import uuid
from pathlib import Path
from typing import Optional
from fastapi import UploadFile

from app.config import settings
from app.logging_config import get_logger, log_exception, log_performance
from app.exceptions import (
    InvalidFileFormatError, FileTooLargeError, FileCorruptedError,
    FileNotFoundError, ValidationError
)

logger = get_logger(__name__)


class FileHandler:
    """Handles file upload, validation, and storage operations."""
    
    def __init__(self, upload_dir: Optional[Path] = None):
        """
        Initialize FileHandler.
        
        Args:
            upload_dir: Directory for storing uploaded files. Defaults to settings.upload_path
        """
        self.upload_dir = upload_dir or settings.upload_path
        self._ensure_upload_dir()
    
    def _ensure_upload_dir(self) -> None:
        """Create upload directory if it doesn't exist."""
        try:
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Upload directory ready: {self.upload_dir}")
        except Exception as e:
            log_exception(logger, e, f"creating upload directory {self.upload_dir}")
            raise FileCorruptedError("upload_directory", f"Cannot create upload directory: {e}")
    
    def validate_file(self, file: UploadFile) -> bool:
        """
        Validate that the uploaded file is a valid DOCX file.
        
        Args:
            file: The uploaded file to validate
            
        Returns:
            True if file is valid, False otherwise
            
        Raises:
            ValidationError: If file is missing or has no filename
            InvalidFileFormatError: If file format is invalid
            FileTooLargeError: If file is too large
        """
        logger.debug(f"Starting file validation: {file.filename if file else 'None'}")
        
        # Check if file exists
        if not file:
            raise ValidationError("file", "None", "file is required")
        
        # Check filename
        if not file.filename:
            raise ValidationError("filename", "None", "filename is required")
        
        filename = file.filename
        logger.debug(f"Validating file: {filename}")
        
        # Check file extension
        if not filename.lower().endswith('.docx'):
            raise InvalidFileFormatError(filename, "DOCX")
        
        # Check MIME type
        content_type = file.content_type
        valid_mime_types = [
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'application/octet-stream'  # Some browsers send this for .docx
        ]
        
        logger.debug(f"File MIME type: {content_type}")
        if content_type not in valid_mime_types:
            logger.warning(f"Invalid MIME type for {filename}: {content_type}")
            raise InvalidFileFormatError(filename, f"DOCX (got {content_type})")
        
        # Check file size
        try:
            file.file.seek(0, 2)  # Seek to end
            file_size = file.file.tell()
            file.file.seek(0)  # Reset to beginning
        except Exception as e:
            log_exception(logger, e, f"reading file size for {filename}")
            raise FileCorruptedError(filename, f"Cannot read file: {e}")
        
        logger.debug(f"File size: {file_size} bytes")
        
        if file_size > settings.max_file_size:
            raise FileTooLargeError(filename, file_size, settings.max_file_size)
        
        if file_size == 0:
            raise ValidationError("file_size", "0", "file cannot be empty")
        
        logger.info(f"File validation passed: {filename} ({file_size} bytes)")
        return True
    
    def save_file(self, file: UploadFile, file_id: Optional[str] = None) -> tuple[str, Path]:
        """
        Save uploaded file to disk with a unique filename.
        
        Args:
            file: The uploaded file to save
            file_id: Optional file ID. If not provided, a new UUID will be generated
            
        Returns:
            Tuple of (file_id, file_path)
            
        Raises:
            ValidationError: If file validation fails
            InvalidFileFormatError: If file format is invalid
            FileTooLargeError: If file is too large
            FileCorruptedError: If file cannot be saved
        """
        from datetime import datetime
        start_time = datetime.utcnow()
        
        # Validate file first
        logger.info(f"Starting file save process: {file.filename}")
        self.validate_file(file)
        
        # Generate unique file ID if not provided
        if file_id is None:
            file_id = str(uuid.uuid4())
        
        logger.debug(f"Using file ID: {file_id}")
        
        # Generate unique filename: {file_id}.docx
        filename = f"{file_id}.docx"
        file_path = self.upload_dir / filename
        
        logger.debug(f"Saving file to: {file_path}")
        
        # Save file to disk
        bytes_written = 0
        try:
            with open(file_path, "wb") as f:
                # Read file in chunks to handle large files
                chunk_size = 1024 * 1024  # 1MB chunks
                while True:
                    chunk = file.file.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    bytes_written += len(chunk)
            
            # Verify file was written correctly
            if bytes_written == 0:
                raise FileCorruptedError(file.filename, "No data was written to file")
            
            # Verify file exists and has correct size
            if not file_path.exists():
                raise FileCorruptedError(file.filename, "File was not created on disk")
            
            actual_size = file_path.stat().st_size
            if actual_size != bytes_written:
                raise FileCorruptedError(
                    file.filename, 
                    f"File size mismatch: expected {bytes_written}, got {actual_size}"
                )
            
            # Log successful save
            save_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"File saved successfully: {file_path} ({bytes_written} bytes, {save_time:.3f}s)")
            
            # Log performance metrics
            log_performance(
                "file_save",
                save_time,
                file_size=bytes_written,
                filename=file.filename
            )
            
            return file_id, file_path
            
        except Exception as e:
            # Log save failure
            save_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"saving file {file.filename} (save_time={save_time:.3f}s)")
            
            # Clean up partial file if it exists
            if file_path.exists():
                try:
                    file_path.unlink()
                    logger.debug(f"Cleaned up partial file: {file_path}")
                except Exception as cleanup_error:
                    log_exception(logger, cleanup_error, f"cleaning up partial file {file_path}")
            
            # Convert to appropriate exception type
            if isinstance(e, (ValidationError, InvalidFileFormatError, FileTooLargeError, FileCorruptedError)):
                raise
            else:
                raise FileCorruptedError(file.filename, f"Failed to save file: {e}")
        finally:
            # Reset file pointer
            try:
                file.file.seek(0)
            except Exception as seek_error:
                logger.warning(f"Failed to reset file pointer: {seek_error}")
    
    def get_file_path(self, file_id: str) -> Path:
        """
        Get the file path for a given file ID.
        
        Args:
            file_id: The unique file identifier
            
        Returns:
            Path to the file
            
        Raises:
            FileNotFoundError: If file does not exist
        """
        logger.debug(f"Getting file path for ID: {file_id}")
        
        file_path = self.upload_dir / f"{file_id}.docx"
        
        if not file_path.exists():
            logger.warning(f"File not found on disk: {file_path}")
            raise FileNotFoundError(file_id)
        
        logger.debug(f"File path found: {file_path}")
        return file_path
