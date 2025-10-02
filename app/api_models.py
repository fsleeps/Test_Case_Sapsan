"""
Pydantic models for API request/response validation.
"""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


class FileUploadResponse(BaseModel):
    """Response model for file upload endpoint."""
    file_id: str
    filename: str
    status: str
    created_at: datetime


class QuestionRequest(BaseModel):
    """Request model for asking questions."""
    file_id: str
    question: str = Field(..., min_length=1, description="Question text (cannot be empty)")


class QuestionResponse(BaseModel):
    """Response model for question submission."""
    question_id: str
    file_id: str
    question: str
    status: str
    created_at: datetime


class AnswerResponse(BaseModel):
    """Response model for answer retrieval."""
    question_id: str
    file_id: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    status: str
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: datetime
    version: str
    models_initialized: bool