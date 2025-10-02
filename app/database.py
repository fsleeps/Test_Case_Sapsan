"""
Database manager for handling SQLite operations.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import SQLAlchemyError
from typing import Optional
from datetime import datetime

from app.models import Base, File, Question
from app.config import settings
from app.logging_config import get_logger, log_exception, log_performance
from app.exceptions import (
    DatabaseError, DatabaseConnectionError, DatabaseOperationError,
    RecordNotFoundError
)

logger = get_logger(__name__)


class DatabaseManager:
    """Manager class for database operations."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize the database manager.
        
        Args:
            database_url: SQLite database URL. If None, uses settings.database_url
        """
        self.database_url = database_url or settings.database_url
        logger.info(f"Initializing database manager: {self.database_url}")
        
        try:
            self.engine = create_engine(
                self.database_url,
                connect_args={"check_same_thread": False}  # Needed for SQLite
            )
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            logger.info("Database engine created successfully")
        except Exception as e:
            log_exception(logger, e, f"creating database engine for {self.database_url}")
            raise DatabaseConnectionError(self.database_url, str(e))
    
    def initialize_db(self) -> None:
        """Create all database tables."""
        start_time = datetime.utcnow()
        
        try:
            logger.info("Initializing database tables...")
            Base.metadata.create_all(bind=self.engine)
            
            init_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Database tables created successfully ({init_time:.3f}s)")
            
            # Log performance metrics
            log_performance("database_initialization", init_time)
            
        except Exception as e:
            init_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"database initialization ({init_time:.3f}s)")
            raise DatabaseOperationError("initialize_db", str(e))
    
    def get_session(self) -> Session:
        """Get a new database session."""
        try:
            session = self.SessionLocal()
            logger.debug("Database session created")
            return session
        except Exception as e:
            log_exception(logger, e, "creating database session")
            raise DatabaseConnectionError(self.database_url, f"Failed to create session: {e}")
    
    def create_file_record(
        self,
        file_id: str,
        filename: str,
        filepath: str,
        status: str = "uploaded"
    ) -> File:
        """
        Create a new file record in the database.
        
        Args:
            file_id: Unique identifier for the file
            filename: Original filename
            filepath: Path where the file is stored
            status: File status (default: "uploaded")
            
        Returns:
            Created File object
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Creating file record: file_id={file_id}, filename={filename}")
            
            file_record = File(
                id=file_id,
                filename=filename,
                filepath=filepath,
                status=status
            )
            session.add(file_record)
            session.commit()
            session.refresh(file_record)
            
            create_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Created file record: {file_id} ({create_time:.3f}s)")
            
            # Log performance metrics
            log_performance("db_create_file", create_time, file_id=file_id)
            
            return file_record
            
        except SQLAlchemyError as e:
            session.rollback()
            create_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"creating file record {file_id} ({create_time:.3f}s)")
            raise DatabaseOperationError("create_file_record", str(e))
        except Exception as e:
            session.rollback()
            create_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"creating file record {file_id} ({create_time:.3f}s)")
            raise DatabaseError("create_file_record", str(e))
        finally:
            session.close()
    
    def get_file(self, file_id: str) -> Optional[File]:
        """
        Get file information by ID.
        
        Args:
            file_id: File identifier
            
        Returns:
            File object if found, None otherwise
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Querying file record: {file_id}")
            
            file_record = session.query(File).filter(File.id == file_id).first()
            
            query_time = (datetime.utcnow() - start_time).total_seconds()
            
            if file_record:
                # Detach from session to avoid lazy loading issues
                session.expunge(file_record)
                logger.debug(f"File record found: {file_id} ({query_time:.3f}s)")
            else:
                logger.debug(f"File record not found: {file_id} ({query_time:.3f}s)")
            
            # Log performance metrics
            log_performance("db_get_file", query_time, file_id=file_id, found=file_record is not None)
            
            return file_record
            
        except SQLAlchemyError as e:
            query_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"querying file record {file_id} ({query_time:.3f}s)")
            raise DatabaseOperationError("get_file", str(e))
        except Exception as e:
            query_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"querying file record {file_id} ({query_time:.3f}s)")
            raise DatabaseError("get_file", str(e))
        finally:
            session.close()
    
    def update_file_status(
        self,
        file_id: str,
        status: str,
        indexed_at: Optional[datetime] = None
    ) -> bool:
        """
        Update file status.
        
        Args:
            file_id: File identifier
            status: New status
            indexed_at: Timestamp when indexing completed (optional)
            
        Returns:
            True if updated successfully, False if file not found
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Updating file status: {file_id} -> {status}")
            
            file_record = session.query(File).filter(File.id == file_id).first()
            if not file_record:
                logger.warning(f"File not found for status update: {file_id}")
                return False
            
            old_status = file_record.status
            file_record.status = status
            if indexed_at:
                file_record.indexed_at = indexed_at
            
            session.commit()
            
            update_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Updated file status: {file_id} ({old_status} -> {status}) ({update_time:.3f}s)")
            
            # Log performance metrics
            log_performance("db_update_file_status", update_time, file_id=file_id, status=status)
            
            return True
            
        except SQLAlchemyError as e:
            session.rollback()
            update_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"updating file status {file_id} ({update_time:.3f}s)")
            raise DatabaseOperationError("update_file_status", str(e))
        except Exception as e:
            session.rollback()
            update_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"updating file status {file_id} ({update_time:.3f}s)")
            raise DatabaseError("update_file_status", str(e))
        finally:
            session.close()
    
    def create_question_record(
        self,
        question_id: str,
        file_id: str,
        question: str,
        status: str = "pending"
    ) -> Question:
        """
        Create a new question record in the database.
        
        Args:
            question_id: Unique identifier for the question
            file_id: ID of the associated file
            question: Question text
            status: Question status (default: "pending")
            
        Returns:
            Created Question object
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Creating question record: question_id={question_id}, file_id={file_id}")
            
            question_record = Question(
                id=question_id,
                file_id=file_id,
                question=question,
                status=status
            )
            session.add(question_record)
            session.commit()
            session.refresh(question_record)
            
            create_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Created question record: {question_id} ({create_time:.3f}s)")
            
            # Log performance metrics
            log_performance("db_create_question", create_time, question_id=question_id, file_id=file_id)
            
            return question_record
            
        except SQLAlchemyError as e:
            session.rollback()
            create_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"creating question record {question_id} ({create_time:.3f}s)")
            raise DatabaseOperationError("create_question_record", str(e))
        except Exception as e:
            session.rollback()
            create_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"creating question record {question_id} ({create_time:.3f}s)")
            raise DatabaseError("create_question_record", str(e))
        finally:
            session.close()
    
    def get_question(self, question_id: str) -> Optional[Question]:
        """
        Get question information by ID.
        
        Args:
            question_id: Question identifier
            
        Returns:
            Question object if found, None otherwise
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Querying question record: {question_id}")
            
            question_record = session.query(Question).filter(Question.id == question_id).first()
            
            query_time = (datetime.utcnow() - start_time).total_seconds()
            
            if question_record:
                # Detach from session to avoid lazy loading issues
                session.expunge(question_record)
                logger.debug(f"Question record found: {question_id} ({query_time:.3f}s)")
            else:
                logger.debug(f"Question record not found: {question_id} ({query_time:.3f}s)")
            
            # Log performance metrics
            log_performance("db_get_question", query_time, question_id=question_id, found=question_record is not None)
            
            return question_record
            
        except SQLAlchemyError as e:
            query_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"querying question record {question_id} ({query_time:.3f}s)")
            raise DatabaseOperationError("get_question", str(e))
        except Exception as e:
            query_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"querying question record {question_id} ({query_time:.3f}s)")
            raise DatabaseError("get_question", str(e))
        finally:
            session.close()
    
    def update_question_answer(
        self,
        question_id: str,
        answer: Optional[str] = None,
        status: str = "completed",
        error: Optional[str] = None,
        completed_at: Optional[datetime] = None
    ) -> bool:
        """
        Update question answer and status.
        
        Args:
            question_id: Question identifier
            answer: Generated answer text (optional)
            status: New status (default: "completed")
            error: Error message if processing failed (optional)
            completed_at: Timestamp when processing completed (optional)
            
        Returns:
            True if updated successfully, False if question not found
        """
        start_time = datetime.utcnow()
        session = self.get_session()
        
        try:
            logger.debug(f"Updating question: {question_id} -> {status}")
            
            question_record = session.query(Question).filter(Question.id == question_id).first()
            if not question_record:
                logger.warning(f"Question not found for update: {question_id}")
                return False
            
            old_status = question_record.status
            question_record.status = status
            
            if answer is not None:
                question_record.answer = answer
                logger.debug(f"Setting answer for question {question_id} (length: {len(answer)})")
            
            if error is not None:
                question_record.error = error
                logger.debug(f"Setting error for question {question_id}: {error[:100]}...")
            
            if completed_at:
                question_record.completed_at = completed_at
            elif status in ["completed", "error"]:
                question_record.completed_at = datetime.utcnow()
            
            session.commit()
            
            update_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Updated question: {question_id} ({old_status} -> {status}) ({update_time:.3f}s)")
            
            # Log performance metrics
            log_performance(
                "db_update_question", 
                update_time, 
                question_id=question_id, 
                status=status,
                has_answer=answer is not None,
                has_error=error is not None
            )
            
            return True
            
        except SQLAlchemyError as e:
            session.rollback()
            update_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"updating question {question_id} ({update_time:.3f}s)")
            raise DatabaseOperationError("update_question_answer", str(e))
        except Exception as e:
            session.rollback()
            update_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"updating question {question_id} ({update_time:.3f}s)")
            raise DatabaseError("update_question_answer", str(e))
        finally:
            session.close()
