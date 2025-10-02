"""
FastAPI application for Document QA System.
"""

import uuid
import logging
import sys
import platform
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.api_models import (
    FileUploadResponse, QuestionRequest, QuestionResponse, 
    AnswerResponse, ErrorResponse, HealthResponse
)
from app.file_handler import FileHandler
from app.database import DatabaseManager
from app.rag_pipeline import RAGPipeline, RAGPipelineError
from app.startup import verify_system_requirements

# Import logging configuration and exceptions
from app.logging_config import setup_logging, get_logger, log_request, log_performance, log_exception
from app.exceptions import (
    DocumentQAException, FileHandlingError, InvalidFileFormatError, 
    FileTooLargeError, FileCorruptedError, FileNotFoundError,
    DatabaseError, RecordNotFoundError, ModelError, ModelNotInitializedError,
    VectorStoreError, IndexNotFoundError, RAGPipelineError,
    ValidationError, SystemResourceError
)

# Setup comprehensive logging
setup_logging()
logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="RAG-based Document Question Answering System",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request, call_next):
    """Log all HTTP requests and responses with detailed information."""
    start_time = datetime.utcnow()
    
    # Extract request information
    client_ip = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "unknown")
    content_length = request.headers.get("content-length", "0")
    
    # Log request start
    logger.info(f"Request started: {request.method} {request.url.path}")
    logger.debug(f"Request details: IP={client_ip}, User-Agent={user_agent[:50]}..., Content-Length={content_length}")
    
    try:
        # Process request
        response = await call_next(request)
        
        # Calculate processing time
        process_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Log successful response
        log_request(
            method=request.method,
            url=str(request.url.path),
            status_code=response.status_code,
            duration=process_time,
            client_ip=client_ip,
            content_length=content_length
        )
        
        # Log performance metrics
        log_performance(
            f"HTTP_{request.method}_{request.url.path.replace('/', '_')}",
            process_time,
            status_code=response.status_code
        )
        
        return response
        
    except Exception as e:
        # Calculate processing time for failed requests
        process_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Log failed request
        logger.error(f"Request failed: {request.method} {request.url.path} - {e}")
        log_exception(logger, e, f"HTTP request {request.method} {request.url.path}")
        
        # Log failed request metrics
        log_request(
            method=request.method,
            url=str(request.url.path),
            status_code=500,
            duration=process_time,
            client_ip=client_ip,
            error=str(e)
        )
        
        # Re-raise the exception
        raise

# Global components
file_handler: Optional[FileHandler] = None
db_manager: Optional[DatabaseManager] = None
rag_pipeline: Optional[RAGPipeline] = None


# Dependency to get components
def get_file_handler() -> FileHandler:
    """Get FileHandler instance."""
    if file_handler is None:
        raise HTTPException(status_code=503, detail="File handler not initialized")
    return file_handler


def get_db_manager() -> DatabaseManager:
    """Get DatabaseManager instance."""
    if db_manager is None:
        raise HTTPException(status_code=503, detail="Database manager not initialized")
    return db_manager


def get_rag_pipeline() -> RAGPipeline:
    """Get RAGPipeline instance."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    return rag_pipeline


# Background task for document indexing
async def index_document_task(file_id: str, file_path: Path):
    """
    Background task to index uploaded document.
    
    This async function performs the complete document indexing pipeline:
    1. Updates file status to "indexing"
    2. Calls RAG pipeline to index the document
    3. Updates file status to "indexed" on success or "error" on failure
    4. Logs all operations and errors with performance metrics
    
    Args:
        file_id: Unique identifier for the file
        file_path: Path to the uploaded DOCX file
    """
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Starting background indexing: file_id={file_id}, file_path={file_path}")
        
        # Update status to indexing
        try:
            logger.debug(f"Updating file status to 'indexing': {file_id}")
            db_manager.update_file_status(file_id, "indexing")
            logger.info(f"File status updated to 'indexing': {file_id}")
        except Exception as db_error:
            log_exception(logger, db_error, f"updating file status to 'indexing' for {file_id}")
            # Continue with indexing even if status update fails
        
        # Perform document indexing
        logger.info(f"Starting RAG pipeline indexing: {file_id}")
        indexing_start = datetime.utcnow()
        
        rag_pipeline.index_document(file_id, file_path)
        
        indexing_time = (datetime.utcnow() - indexing_start).total_seconds()
        logger.info(f"RAG pipeline indexing completed: file_id={file_id}, indexing_time={indexing_time:.3f}s")
        
        # Update status to indexed
        try:
            logger.debug(f"Updating file status to 'indexed': {file_id}")
            db_manager.update_file_status(file_id, "indexed", indexed_at=datetime.utcnow())
            logger.info(f"File status updated to 'indexed': {file_id}")
        except Exception as db_error:
            log_exception(logger, db_error, f"updating file status to 'indexed' for {file_id}")
            # This is more critical - log as error but don't fail the indexing
            logger.error(f"File was indexed successfully but status update failed: {file_id}")
        
        # Log successful completion
        total_time = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"Background indexing completed successfully: file_id={file_id}, total_time={total_time:.3f}s")
        
        # Log performance metrics
        log_performance(
            "document_indexing",
            total_time,
            file_id=file_id,
            indexing_time=indexing_time,
            file_size=file_path.stat().st_size if file_path.exists() else 0
        )
        
    except Exception as e:
        # Calculate time for failed indexing
        total_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Log indexing failure with full context
        log_exception(logger, e, f"background indexing (file_id={file_id}, total_time={total_time:.3f}s)")
        
        # Update file status to error
        try:
            logger.debug(f"Updating file status to 'error': {file_id}")
            db_manager.update_file_status(file_id, "error")
            logger.info(f"File status updated to 'error' after indexing failure: {file_id}")
        except Exception as db_error:
            log_exception(logger, db_error, f"updating file status to 'error' for {file_id}")
            logger.critical(f"Failed to update file status after indexing failure: {file_id}")
        
        # Log performance metrics for failed indexing
        log_performance(
            "document_indexing_failed",
            total_time,
            file_id=file_id,
            error=str(e)[:100]  # Truncate error message
        )


# Background task for question processing
async def process_question_task(question_id: str, file_id: str, question: str):
    """
    Background task to process question and generate answer.
    
    This async function performs the complete question processing pipeline:
    1. Updates question status from "pending" to "processing"
    2. Calls RAG pipeline to generate answer
    3. Updates question with answer and status "completed" on success
    4. Updates question with error and status "error" on failure
    5. Logs all operations and errors with performance metrics
    
    Args:
        question_id: Unique identifier for the question
        file_id: ID of the file to search for context
        question: The question text to process
    """
    start_time = datetime.utcnow()
    
    try:
        logger.info(f"Starting background question processing: question_id={question_id}, file_id={file_id}")
        logger.debug(f"Question text (first 100 chars): {question[:100]}...")
        
        # Update status to processing
        try:
            logger.debug(f"Updating question status to 'processing': {question_id}")
            success = db_manager.update_question_answer(
                question_id=question_id,
                status="processing"
            )
            if success:
                logger.info(f"Question status updated to 'processing': {question_id}")
            else:
                logger.warning(f"Failed to update question status to 'processing': {question_id}")
        except Exception as db_error:
            log_exception(logger, db_error, f"updating question status to 'processing' for {question_id}")
            # Continue with processing even if status update fails
        
        # Generate answer using RAG pipeline
        logger.info(f"Starting RAG pipeline processing: {question_id}")
        processing_start = datetime.utcnow()
        
        answer = rag_pipeline.process_question(file_id, question)
        
        processing_time = (datetime.utcnow() - processing_start).total_seconds()
        logger.info(f"RAG pipeline processing completed: question_id={question_id}, processing_time={processing_time:.3f}s")
        logger.debug(f"Generated answer length: {len(answer)} characters")
        
        # Update with answer and completed status
        try:
            logger.debug(f"Saving answer and updating status to 'completed': {question_id}")
            success = db_manager.update_question_answer(
                question_id=question_id,
                answer=answer,
                status="completed",
                completed_at=datetime.utcnow()
            )
            if success:
                logger.info(f"Question processing completed successfully: {question_id}")
            else:
                logger.error(f"Failed to save answer for question: {question_id}")
                raise DatabaseError("update_question_answer", "Failed to save completed answer")
        except Exception as db_error:
            log_exception(logger, db_error, f"saving answer for question {question_id}")
            raise  # Re-raise to trigger error handling below
        
        # Log successful completion
        total_time = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"Background question processing completed successfully: question_id={question_id}, total_time={total_time:.3f}s")
        
        # Log performance metrics
        log_performance(
            "question_processing",
            total_time,
            question_id=question_id,
            file_id=file_id,
            processing_time=processing_time,
            question_length=len(question),
            answer_length=len(answer)
        )
        
    except Exception as e:
        # Calculate time for failed processing
        total_time = (datetime.utcnow() - start_time).total_seconds()
        
        # Log processing failure with full context
        log_exception(logger, e, f"background question processing (question_id={question_id}, total_time={total_time:.3f}s)")
        
        # Update status to error with error message
        try:
            logger.debug(f"Updating question status to 'error': {question_id}")
            success = db_manager.update_question_answer(
                question_id=question_id,
                status="error",
                error=str(e)[:500],  # Truncate long error messages
                completed_at=datetime.utcnow()
            )
            if success:
                logger.info(f"Question status updated to 'error' after processing failure: {question_id}")
            else:
                logger.error(f"Failed to update question status to 'error': {question_id}")
        except Exception as db_error:
            log_exception(logger, db_error, f"updating question status to 'error' for {question_id}")
            logger.critical(f"Failed to update question status after processing failure: {question_id}")
        
        # Log performance metrics for failed processing
        log_performance(
            "question_processing_failed",
            total_time,
            question_id=question_id,
            file_id=file_id,
            question_length=len(question),
            error=str(e)[:100]  # Truncate error message
        )


@app.post("/upload", response_model=FileUploadResponse)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    file_handler: FileHandler = Depends(get_file_handler),
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """
    Upload a DOCX file for processing.
    
    - **file**: DOCX file to upload (multipart/form-data)
    
    Returns file_id and metadata. The file will be indexed asynchronously.
    """
    start_time = datetime.utcnow()
    file_id = str(uuid.uuid4())
    
    try:
        # Log upload start
        logger.info(f"Starting file upload: filename='{file.filename}', size={file.size}, file_id={file_id}")
        
        # Validate and save file
        logger.debug(f"Validating and saving file: {file.filename}")
        saved_file_id, file_path = file_handler.save_file(file, file_id)
        
        # Create database record
        logger.debug(f"Creating database record for file: {saved_file_id}")
        file_record = db_manager.create_file_record(
            file_id=saved_file_id,
            filename=file.filename,
            filepath=str(file_path),
            status="uploaded"
        )
        
        # Start background indexing
        logger.info(f"Starting background indexing for file: {saved_file_id}")
        background_tasks.add_task(index_document_task, saved_file_id, file_path)
        
        # Log successful upload
        upload_time = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"File uploaded successfully: file_id={saved_file_id}, upload_time={upload_time:.3f}s")
        
        # Log performance metrics
        log_performance(
            "file_upload",
            upload_time,
            file_size=file.size,
            filename=file.filename
        )
        
        return FileUploadResponse(
            file_id=file_record.id,
            filename=file_record.filename,
            status=file_record.status,
            created_at=file_record.created_at
        )
        
    except (InvalidFileFormatError, FileTooLargeError, FileCorruptedError, ValidationError):
        # Re-raise custom exceptions to be handled by specific handlers
        raise
        
    except ValueError as e:
        # Convert ValueError to appropriate custom exception
        error_msg = str(e).lower()
        if "too large" in error_msg:
            raise FileTooLargeError(file.filename, file.size or 0, settings.max_file_size)
        elif "format" in error_msg or "docx" in error_msg:
            raise InvalidFileFormatError(file.filename)
        else:
            raise ValidationError("file", str(e), "file validation")
    
    except IOError as e:
        # Convert IOError to FileCorruptedError
        raise FileCorruptedError(file.filename, str(e))
    
    except Exception as e:
        # Log unexpected error with context
        upload_time = (datetime.utcnow() - start_time).total_seconds()
        log_exception(logger, e, f"file upload (file_id={file_id}, upload_time={upload_time:.3f}s)")
        raise DocumentQAException("File upload failed", str(e))


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    background_tasks: BackgroundTasks,
    db_manager: DatabaseManager = Depends(get_db_manager),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """
    Submit a question about an uploaded document.
    
    - **file_id**: ID of the uploaded file
    - **question**: Question text (cannot be empty)
    
    Returns question_id and status. The question will be processed asynchronously.
    """
    start_time = datetime.utcnow()
    question_id = str(uuid.uuid4())
    
    try:
        # Validate input data
        file_id = request.file_id
        question = request.question.strip()
        
        # Log question submission
        logger.info(f"Processing question submission: file_id={file_id}, question_id={question_id}")
        logger.debug(f"Question text (first 100 chars): {question[:100]}...")
        
        # Validate question
        if not question:
            raise ValidationError("question", question, "cannot be empty")
        
        if len(question) > 1000:  # Reasonable limit
            raise ValidationError("question", f"length={len(question)}", "maximum 1000 characters")
        
        # Check if file exists and get its status
        logger.debug(f"Checking file status: {file_id}")
        file_record = db_manager.get_file(file_id)
        
        if not file_record:
            raise FileNotFoundError(file_id)
        
        # Check if file is ready for questions
        logger.debug(f"File status: {file_record.status}")
        if file_record.status == "uploaded":
            raise ValidationError(
                "file_status", 
                file_record.status, 
                "File is still being processed. Please wait for indexing to complete."
            )
        elif file_record.status == "error":
            raise ValidationError(
                "file_status",
                file_record.status,
                "File processing failed. Please re-upload the file."
            )
        elif file_record.status != "indexed":
            raise ValidationError(
                "file_status",
                file_record.status,
                "File is not ready for questions. Please try again later."
            )
        
        # Validate that file is properly indexed
        logger.debug(f"Validating file index: {file_id}")
        if not rag_pipeline.validate_file_indexed(file_id):
            logger.warning(f"File {file_id} is marked as indexed but validation failed")
            raise IndexNotFoundError(file_id)
        
        # Create question record in database
        logger.debug(f"Creating question record: {question_id}")
        question_record = db_manager.create_question_record(
            question_id=question_id,
            file_id=file_id,
            question=question,
            status="pending"
        )
        
        # Start background processing
        logger.info(f"Starting background processing for question: {question_id}")
        background_tasks.add_task(process_question_task, question_id, file_id, question)
        
        # Log successful submission
        submission_time = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"Question submitted successfully: question_id={question_id}, submission_time={submission_time:.3f}s")
        
        # Log performance metrics
        log_performance(
            "question_submission",
            submission_time,
            question_length=len(question),
            file_id=file_id
        )
        
        return QuestionResponse(
            question_id=question_record.id,
            file_id=question_record.file_id,
            question=question_record.question,
            status=question_record.status,
            created_at=question_record.created_at
        )
        
    except (ValidationError, FileNotFoundError, IndexNotFoundError, RecordNotFoundError):
        # Re-raise custom exceptions to be handled by specific handlers
        raise
        
    except Exception as e:
        # Log unexpected error with context
        submission_time = (datetime.utcnow() - start_time).total_seconds()
        log_exception(logger, e, f"question submission (question_id={question_id}, submission_time={submission_time:.3f}s)")
        raise DocumentQAException("Question submission failed", str(e))


@app.get("/answer/{question_id}", response_model=AnswerResponse)
async def get_answer(
    question_id: str,
    db_manager: DatabaseManager = Depends(get_db_manager)
):
    """
    Get the answer for a submitted question.
    
    - **question_id**: ID of the submitted question
    
    Returns the answer if processing is complete, or current status if still processing.
    """
    start_time = datetime.utcnow()
    
    try:
        # Log answer retrieval request
        logger.info(f"Retrieving answer for question: {question_id}")
        
        # Get question record from database
        logger.debug(f"Querying database for question: {question_id}")
        question_record = db_manager.get_question(question_id)
        
        if not question_record:
            raise RecordNotFoundError("Question", question_id)
        
        # Log question status
        logger.debug(f"Question status: {question_record.status}")
        
        # Build response based on status
        response_data = {
            "question_id": question_record.id,
            "status": question_record.status,
            "created_at": question_record.created_at
        }
        
        if question_record.status == "completed":
            # Question processing completed successfully
            response_data.update({
                "file_id": question_record.file_id,
                "question": question_record.question,
                "answer": question_record.answer,
                "completed_at": question_record.completed_at
            })
            logger.info(f"Returning completed answer for question: {question_id}")
            
        elif question_record.status == "error":
            # Question processing failed
            response_data.update({
                "error": question_record.error,
                "completed_at": question_record.completed_at
            })
            logger.info(f"Returning error status for question: {question_id}")
            
        elif question_record.status in ["processing", "pending"]:
            # Question is being processed or waiting
            logger.info(f"Question still {question_record.status}: {question_id}")
            
        else:
            # Unknown status
            logger.warning(f"Unknown question status: {question_record.status} for question {question_id}")
            response_data["error"] = f"Unknown status: {question_record.status}"
        
        # Log successful retrieval
        retrieval_time = (datetime.utcnow() - start_time).total_seconds()
        logger.debug(f"Answer retrieval completed: question_id={question_id}, retrieval_time={retrieval_time:.3f}s")
        
        # Log performance metrics
        log_performance(
            "answer_retrieval",
            retrieval_time,
            question_status=question_record.status
        )
        
        return AnswerResponse(**response_data)
        
    except RecordNotFoundError:
        # Re-raise custom exceptions to be handled by specific handlers
        raise
        
    except Exception as e:
        # Log unexpected error with context
        retrieval_time = (datetime.utcnow() - start_time).total_seconds()
        log_exception(logger, e, f"answer retrieval (question_id={question_id}, retrieval_time={retrieval_time:.3f}s)")
        raise DocumentQAException("Answer retrieval failed", str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    models_initialized = False
    if rag_pipeline:
        status_info = rag_pipeline.get_pipeline_status()
        models_initialized = status_info.get("models_initialized", False)
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version=settings.api_version,
        models_initialized=models_initialized
    )


# Custom exception handlers
@app.exception_handler(ValidationError)
async def validation_error_handler(request, exc: ValidationError):
    """Handle validation errors."""
    logger.warning(f"Validation error: {exc}")
    return JSONResponse(
        status_code=400,
        content={"error": "Validation failed", "detail": str(exc)}
    )

@app.exception_handler(InvalidFileFormatError)
async def invalid_file_format_handler(request, exc: InvalidFileFormatError):
    """Handle invalid file format errors."""
    logger.warning(f"Invalid file format: {exc}")
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid file format", "detail": str(exc)}
    )

@app.exception_handler(FileTooLargeError)
async def file_too_large_handler(request, exc: FileTooLargeError):
    """Handle file too large errors."""
    logger.warning(f"File too large: {exc}")
    return JSONResponse(
        status_code=413,
        content={"error": "File too large", "detail": str(exc)}
    )

@app.exception_handler(FileCorruptedError)
async def file_corrupted_handler(request, exc: FileCorruptedError):
    """Handle corrupted file errors."""
    logger.error(f"Corrupted file: {exc}")
    return JSONResponse(
        status_code=422,
        content={"error": "Cannot process file", "detail": str(exc)}
    )

@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(request, exc: FileNotFoundError):
    """Handle file not found errors."""
    logger.warning(f"File not found: {exc}")
    return JSONResponse(
        status_code=404,
        content={"error": "File not found", "detail": str(exc)}
    )

@app.exception_handler(RecordNotFoundError)
async def record_not_found_handler(request, exc: RecordNotFoundError):
    """Handle database record not found errors."""
    logger.warning(f"Record not found: {exc}")
    return JSONResponse(
        status_code=404,
        content={"error": "Record not found", "detail": str(exc)}
    )

@app.exception_handler(DatabaseError)
async def database_error_handler(request, exc: DatabaseError):
    """Handle database errors."""
    logger.error(f"Database error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Database error", "detail": "A database error occurred"}
    )

@app.exception_handler(ModelNotInitializedError)
async def model_not_initialized_handler(request, exc: ModelNotInitializedError):
    """Handle model not initialized errors."""
    logger.error(f"Model not initialized: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "Service unavailable", "detail": str(exc)}
    )

@app.exception_handler(ModelError)
async def model_error_handler(request, exc: ModelError):
    """Handle ML model errors."""
    logger.error(f"Model error: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "Model error", "detail": "A model processing error occurred"}
    )

@app.exception_handler(VectorStoreError)
async def vector_store_error_handler(request, exc: VectorStoreError):
    """Handle vector store errors."""
    logger.error(f"Vector store error: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "Vector store error", "detail": "A vector search error occurred"}
    )

@app.exception_handler(RAGPipelineError)
async def rag_pipeline_error_handler(request, exc: RAGPipelineError):
    """Handle RAG pipeline errors."""
    logger.error(f"RAG pipeline error: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "Service temporarily unavailable", "detail": str(exc)}
    )

@app.exception_handler(SystemResourceError)
async def system_resource_error_handler(request, exc: SystemResourceError):
    """Handle system resource errors."""
    logger.error(f"System resource error: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "Insufficient system resources", "detail": str(exc)}
    )

@app.exception_handler(DocumentQAException)
async def document_qa_error_handler(request, exc: DocumentQAException):
    """Handle general Document QA system errors."""
    logger.error(f"Document QA error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "System error", "detail": str(exc)}
    )

# Standard exception handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    logger.warning(f"ValueError: {exc}")
    return JSONResponse(
        status_code=400,
        content={"error": "Invalid input", "detail": str(exc)}
    )

# Global exception handler (catch-all)
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    log_exception(logger, exc, f"Unhandled exception in {request.method} {request.url.path}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": "An unexpected error occurred"}
    )


# Startup event
@app.on_event("startup")
async def startup_event():
    """
    Initialize application components on startup.
    
    This function performs the complete system initialization:
    1. Logs system and configuration information
    2. Creates necessary data directories
    3. Initializes database and creates tables
    4. Initializes file handler
    5. Initializes RAG pipeline
    6. Loads ML models (Embedding and LLM)
    7. Logs startup completion status
    
    Requirements: 5.1, 6.3, 9.5, 10.5
    """
    global file_handler, db_manager, rag_pipeline
    
    try:
        # Log startup banner and system information
        logger.info("=" * 70)
        logger.info("🚀 STARTING DOCUMENT QA SYSTEM")
        logger.info("=" * 70)
        
        # Log version and dependency information
        await log_system_information()
        
        # Log configuration
        await log_configuration_information()
        
        # Verify system requirements
        logger.info("🔍 Verifying system requirements...")
        if not verify_system_requirements():
            logger.warning("⚠️  System may not meet recommended requirements")
        
        # Create necessary directories
        logger.info("📁 Creating data directories...")
        await create_data_directories()
        logger.info("✓ Data directories created successfully")
        
        # Initialize database
        logger.info("🗄️  Initializing database...")
        db_manager = DatabaseManager()
        db_manager.initialize_db()
        logger.info("✓ Database initialized successfully")
        
        # Initialize file handler
        logger.info("📄 Initializing file handler...")
        file_handler = FileHandler()
        logger.info("✓ File handler initialized successfully")
        
        # Initialize RAG pipeline
        logger.info("🔧 Initializing RAG pipeline...")
        rag_pipeline = RAGPipeline(database_manager=db_manager)
        logger.info("✓ RAG pipeline initialized successfully")
        
        # Initialize models (this may take some time)
        logger.info("🤖 Loading ML models (this may take several minutes)...")
        logger.info(f"   - Embedding model: {settings.embedding_model}")
        logger.info(f"   - LLM model: {settings.model_name}")
        
        await initialize_models_with_progress()
        logger.info("✓ ML models loaded successfully")
        
        # Log successful startup
        logger.info("=" * 70)
        logger.info("🎉 DOCUMENT QA SYSTEM STARTED SUCCESSFULLY!")
        logger.info(f"📚 API documentation: http://{settings.api_host}:{settings.api_port}/docs")
        logger.info(f"🔍 Health check: http://{settings.api_host}:{settings.api_port}/health")
        logger.info("=" * 70)
        
    except Exception as e:
        logger.error("=" * 70)
        logger.error("❌ STARTUP FAILED!")
        logger.error(f"Error: {e}")
        logger.error("=" * 70)
        logger.error("Startup error details:", exc_info=True)
        raise


async def log_system_information():
    """Log system and dependency version information."""
    try:
        from app.startup import log_system_information as _log_system_info
        _log_system_info()
    except Exception as e:
        log_exception(logger, e, "logging system information")


async def log_configuration_information():
    """Log current application configuration."""
    try:
        from app.startup import log_configuration_information as _log_config_info
        _log_config_info(settings)
    except Exception as e:
        log_exception(logger, e, "logging configuration information")


async def create_data_directories():
    """
    Create all necessary data directories.
    
    Creates the following directories:
    - data/files: For uploaded DOCX files
    - data/faiss: For FAISS vector indices
    - data/db: For SQLite database
    - logs: For application logs
    """
    try:
        from app.startup import create_data_directories as _create_dirs
        
        if not _create_dirs(settings):
            raise SystemResourceError("directory_creation", "required", "failed")
    except Exception as e:
        log_exception(logger, e, "creating data directories")
        raise


async def initialize_models_with_progress():
    """Initialize ML models with progress logging."""
    try:
        # Initialize models through RAG pipeline
        # This will load both embedding model and LLM
        rag_pipeline.initialize_models()
        
        # Verify models are loaded
        status = rag_pipeline.get_pipeline_status()
        
        if status.get("embedding_model_loaded", False):
            logger.info("   ✓ Embedding model loaded and ready")
        else:
            logger.warning("   ⚠️  Embedding model may not be fully loaded")
            
        if status.get("llm_model_loaded", False):
            logger.info("   ✓ LLM model loaded and ready")
        else:
            logger.warning("   ⚠️  LLM model may not be fully loaded")
            
        if status.get("models_initialized", False):
            logger.info("   ✓ All models initialized successfully")
        else:
            raise RuntimeError("Model initialization failed")
            
    except Exception as e:
        logger.error(f"   ❌ Model initialization failed: {e}")
        raise


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown."""
    logger.info("=" * 50)
    logger.info("Shutting down Document QA System...")
    logger.info("=" * 50)