"""
SQLAlchemy and Pydantic models for the Document QA System.
"""

from sqlalchemy import Column, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional

Base = declarative_base()


class File(Base):
    """Model for storing file metadata."""
    
    __tablename__ = "files"
    
    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    status = Column(String, nullable=False, default="uploaded")
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    indexed_at = Column(DateTime, nullable=True)
    
    # Relationship to questions
    questions = relationship("Question", back_populates="file", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<File(id={self.id}, filename={self.filename}, status={self.status})>"


class Question(Base):
    """Model for storing questions and answers."""
    
    __tablename__ = "questions"
    
    id = Column(String, primary_key=True)
    file_id = Column(String, ForeignKey("files.id"), nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="pending")
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    
    # Relationship to file
    file = relationship("File", back_populates="questions")
    
    def __repr__(self):
        return f"<Question(id={self.id}, file_id={self.file_id}, status={self.status})>"


# Pydantic Models for API

class FileUploadResponse(BaseModel):
    """Response model for file upload endpoint."""
    
    file_id: str
    filename: str
    status: str
    created_at: datetime


class QuestionRequest(BaseModel):
    """Request model for asking questions."""
    
    file_id: str
    question: str = Field(..., min_length=1, description="Question text cannot be empty")


class QuestionResponse(BaseModel):
    """Response model for question submission."""
    
    question_id: str
    file_id: str
    question: str
    status: str
    created_at: datetime


class AnswerResponse(BaseModel):
    """Response model for getting answers."""
    
    question_id: str
    file_id: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    status: str
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class ErrorResponse(BaseModel):
    """Response model for API errors."""
    
    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: datetime
    version: str
    models_initialized: bool