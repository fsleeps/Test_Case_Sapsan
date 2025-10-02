"""
Custom exception classes for the Document QA System.

This module defines specific exception types for different error scenarios
in the application, providing better error handling and logging capabilities.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DocumentQAException(Exception):
    """Base exception class for Document QA System."""
    
    def __init__(self, message: str, details: Optional[str] = None):
        self.message = message
        self.details = details
        super().__init__(self.message)
        
    def __str__(self):
        if self.details:
            return f"{self.message}: {self.details}"
        return self.message


class FileHandlingError(DocumentQAException):
    """Base class for file handling errors."""
    pass


class InvalidFileFormatError(FileHandlingError):
    """Raised when uploaded file is not in supported format."""
    
    def __init__(self, filename: str, expected_format: str = "DOCX"):
        message = f"Invalid file format for '{filename}'"
        details = f"Expected {expected_format} format"
        super().__init__(message, details)
        logger.warning(f"Invalid file format: {filename} (expected {expected_format})")


class FileTooLargeError(FileHandlingError):
    """Raised when uploaded file exceeds size limit."""
    
    def __init__(self, filename: str, file_size: int, max_size: int):
        message = f"File '{filename}' is too large"
        details = f"Size: {file_size} bytes, Maximum allowed: {max_size} bytes"
        super().__init__(message, details)
        logger.warning(f"File too large: {filename} ({file_size} > {max_size} bytes)")


class FileCorruptedError(FileHandlingError):
    """Raised when file cannot be read or is corrupted."""
    
    def __init__(self, filename: str, error_details: str):
        message = f"File '{filename}' is corrupted or cannot be read"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Corrupted file: {filename} - {error_details}")


class FileNotFoundError(FileHandlingError):
    """Raised when requested file is not found."""
    
    def __init__(self, file_id: str):
        message = f"File with ID '{file_id}' not found"
        super().__init__(message)
        logger.warning(f"File not found: {file_id}")


class DatabaseError(DocumentQAException):
    """Base class for database-related errors."""
    pass


class DatabaseConnectionError(DatabaseError):
    """Raised when database connection fails."""
    
    def __init__(self, database_url: str, error_details: str):
        message = f"Failed to connect to database: {database_url}"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Database connection failed: {database_url} - {error_details}")


class DatabaseOperationError(DatabaseError):
    """Raised when database operation fails."""
    
    def __init__(self, operation: str, error_details: str):
        message = f"Database operation '{operation}' failed"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Database operation failed: {operation} - {error_details}")


class RecordNotFoundError(DatabaseError):
    """Raised when requested database record is not found."""
    
    def __init__(self, record_type: str, record_id: str):
        message = f"{record_type} with ID '{record_id}' not found"
        super().__init__(message)
        logger.warning(f"Record not found: {record_type} ID {record_id}")


class ModelError(DocumentQAException):
    """Base class for ML model-related errors."""
    pass


class ModelLoadingError(ModelError):
    """Raised when ML model fails to load."""
    
    def __init__(self, model_name: str, error_details: str):
        message = f"Failed to load model '{model_name}'"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Model loading failed: {model_name} - {error_details}")


class ModelNotInitializedError(ModelError):
    """Raised when trying to use uninitialized model."""
    
    def __init__(self, model_type: str):
        message = f"{model_type} model is not initialized"
        super().__init__(message)
        logger.error(f"Model not initialized: {model_type}")


class EmbeddingError(ModelError):
    """Raised when embedding generation fails."""
    
    def __init__(self, text_length: int, error_details: str):
        message = f"Failed to generate embeddings for text (length: {text_length})"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Embedding generation failed: text length {text_length} - {error_details}")


class LLMGenerationError(ModelError):
    """Raised when LLM text generation fails."""
    
    def __init__(self, prompt_length: int, error_details: str):
        message = f"Failed to generate text with LLM (prompt length: {prompt_length})"
        details = error_details
        super().__init__(message, details)
        logger.error(f"LLM generation failed: prompt length {prompt_length} - {error_details}")


class VectorStoreError(DocumentQAException):
    """Base class for vector store-related errors."""
    pass


class IndexNotFoundError(VectorStoreError):
    """Raised when FAISS index is not found."""
    
    def __init__(self, file_id: str):
        message = f"Vector index for file '{file_id}' not found"
        super().__init__(message)
        logger.warning(f"Vector index not found: {file_id}")


class IndexCreationError(VectorStoreError):
    """Raised when FAISS index creation fails."""
    
    def __init__(self, file_id: str, error_details: str):
        message = f"Failed to create vector index for file '{file_id}'"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Index creation failed: {file_id} - {error_details}")


class VectorSearchError(VectorStoreError):
    """Raised when vector search fails."""
    
    def __init__(self, file_id: str, query_length: int, error_details: str):
        message = f"Vector search failed for file '{file_id}'"
        details = f"Query length: {query_length}, Error: {error_details}"
        super().__init__(message, details)
        logger.error(f"Vector search failed: {file_id}, query length {query_length} - {error_details}")


class DocumentProcessingError(DocumentQAException):
    """Base class for document processing errors."""
    pass


class TextExtractionError(DocumentProcessingError):
    """Raised when text extraction from document fails."""
    
    def __init__(self, file_path: str, error_details: str):
        message = f"Failed to extract text from document: {file_path}"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Text extraction failed: {file_path} - {error_details}")


class TextChunkingError(DocumentProcessingError):
    """Raised when text chunking fails."""
    
    def __init__(self, text_length: int, chunk_size: int, error_details: str):
        message = f"Failed to chunk text (length: {text_length}, chunk_size: {chunk_size})"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Text chunking failed: length {text_length}, chunk_size {chunk_size} - {error_details}")


class RAGPipelineError(DocumentQAException):
    """Raised when RAG pipeline operations fail."""
    
    def __init__(self, operation: str, error_details: str):
        message = f"RAG pipeline operation '{operation}' failed"
        details = error_details
        super().__init__(message, details)
        logger.error(f"RAG pipeline error: {operation} - {error_details}")


class ConfigurationError(DocumentQAException):
    """Raised when configuration is invalid or missing."""
    
    def __init__(self, config_key: str, error_details: str):
        message = f"Configuration error for '{config_key}'"
        details = error_details
        super().__init__(message, details)
        logger.error(f"Configuration error: {config_key} - {error_details}")


class SystemResourceError(DocumentQAException):
    """Raised when system resources are insufficient."""
    
    def __init__(self, resource_type: str, required: str, available: str):
        message = f"Insufficient {resource_type}"
        details = f"Required: {required}, Available: {available}"
        super().__init__(message, details)
        logger.error(f"Insufficient {resource_type}: required {required}, available {available}")


class ValidationError(DocumentQAException):
    """Raised when input validation fails."""
    
    def __init__(self, field_name: str, value: str, validation_rule: str):
        message = f"Validation failed for field '{field_name}'"
        details = f"Value: '{value}', Rule: {validation_rule}"
        super().__init__(message, details)
        logger.warning(f"Validation error: {field_name} = '{value}' (rule: {validation_rule})")