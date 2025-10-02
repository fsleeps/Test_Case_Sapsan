"""
RAG Pipeline implementation for document question-answering system.

This module integrates all components to provide a complete RAG (Retrieval-Augmented Generation)
pipeline for processing documents and answering questions.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime

from app.document_processor import DocumentProcessor, TextChunker
from app.embedding_model import EmbeddingModel
from app.vector_store import VectorStore
from app.llm_manager import LLMManager
from app.database import DatabaseManager
from app.config import settings
from app.logging_config import get_logger, log_exception, log_performance
from app.exceptions import (
    RAGPipelineError, ModelNotInitializedError, TextExtractionError,
    TextChunkingError, EmbeddingError, VectorStoreError, LLMGenerationError
)

logger = get_logger(__name__)


class RAGPipeline:
    """
    Complete RAG pipeline for document processing and question answering.
    
    This class orchestrates the entire workflow:
    1. Document indexing: text extraction → chunking → embeddings → FAISS storage
    2. Question processing: query embedding → context search → answer generation
    
    Integrates: DocumentProcessor, TextChunker, EmbeddingModel, VectorStore, LLMManager
    """
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None):
        """
        Initialize RAG Pipeline with all required components.
        
        Args:
            database_manager: Optional database manager instance. If None, creates new one.
        """
        logger.info("Initializing RAG Pipeline components...")
        
        try:
            # Initialize components
            logger.debug("Creating DocumentProcessor...")
            self.document_processor = DocumentProcessor()
            
            logger.debug(f"Creating TextChunker (chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})...")
            self.text_chunker = TextChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap
            )
            
            logger.debug("Creating EmbeddingModel...")
            self.embedding_model = EmbeddingModel()
            
            logger.debug("Creating VectorStore...")
            self.vector_store = VectorStore()
            
            logger.debug("Creating LLMManager...")
            self.llm_manager = LLMManager()
            
            logger.debug("Setting up DatabaseManager...")
            self.db_manager = database_manager or DatabaseManager()
            
            # Track initialization status
            self._models_initialized = False
            
            logger.info("RAG Pipeline initialized with all components successfully")
            
        except Exception as e:
            log_exception(logger, e, "initializing RAG Pipeline components")
            raise RAGPipelineError("Component initialization failed", str(e))
    
    def initialize_models(self) -> None:
        """
        Initialize ML models (embedding model and LLM).
        
        This is separated from __init__ to allow for lazy loading
        and better error handling during model initialization.
        
        Raises:
            RAGPipelineError: If model initialization fails
        """
        start_time = datetime.utcnow()
        
        try:
            logger.info("Initializing RAG Pipeline models...")
            
            # Initialize embedding model
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            embedding_start = datetime.utcnow()
            self.embedding_model.initialize_model()
            embedding_time = (datetime.utcnow() - embedding_start).total_seconds()
            logger.info(f"Embedding model loaded successfully ({embedding_time:.3f}s)")
            
            # Initialize LLM
            logger.info(f"Loading LLM model: {settings.model_name}")
            llm_start = datetime.utcnow()
            self.llm_manager.initialize_model()
            llm_time = (datetime.utcnow() - llm_start).total_seconds()
            logger.info(f"LLM model loaded successfully ({llm_time:.3f}s)")
            
            self._models_initialized = True
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"All RAG Pipeline models initialized successfully ({total_time:.3f}s)")
            
            # Log performance metrics
            log_performance(
                "rag_model_initialization",
                total_time,
                embedding_time=embedding_time,
                llm_time=llm_time
            )
            
        except Exception as e:
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"RAG Pipeline model initialization ({total_time:.3f}s)")
            self._models_initialized = False
            raise RAGPipelineError("Model initialization failed", str(e))
    
    def index_document(self, file_id: str, file_path: Path) -> None:
        """
        Complete document indexing pipeline: extract text → chunk → embed → store in FAISS.
        
        This method performs the full indexing workflow:
        1. Extract text from DOCX file
        2. Split text into chunks
        3. Create embeddings for chunks
        4. Store embeddings and metadata in FAISS
        5. Update file status in database
        
        Args:
            file_id: Unique identifier for the file
            file_path: Path to the DOCX file to index
            
        Raises:
            RAGPipelineError: If any step of indexing fails
        """
        if not self._models_initialized:
            raise ModelNotInitializedError("RAG Pipeline models")
        
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Starting document indexing: file_id={file_id}, file_path={file_path}")
            
            # Step 1: Extract text from DOCX file
            logger.info(f"Step 1: Extracting text from {file_path}")
            extraction_start = datetime.utcnow()
            
            try:
                text = self.document_processor.extract_text(file_path)
            except Exception as e:
                raise TextExtractionError(str(file_path), str(e))
            
            extraction_time = (datetime.utcnow() - extraction_start).total_seconds()
            
            if not text.strip():
                raise TextExtractionError(str(file_path), "No text content found in document")
            
            logger.info(f"Text extraction completed: {len(text)} characters ({extraction_time:.3f}s)")
            
            # Step 2: Split text into chunks
            logger.info(f"Step 2: Chunking text (chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})")
            chunking_start = datetime.utcnow()
            
            try:
                chunks_data = self.text_chunker.chunk_text(text)
            except Exception as e:
                raise TextChunkingError(len(text), settings.chunk_size, str(e))
            
            chunking_time = (datetime.utcnow() - chunking_start).total_seconds()
            
            if not chunks_data:
                raise TextChunkingError(len(text), settings.chunk_size, "No chunks created from text")
            
            chunk_texts = [chunk['text'] for chunk in chunks_data]
            logger.info(f"Text chunking completed: {len(chunk_texts)} chunks ({chunking_time:.3f}s)")
            
            # Step 3: Create embeddings for chunks
            logger.info("Step 3: Creating embeddings for chunks")
            embedding_start = datetime.utcnow()
            
            try:
                embeddings = self.embedding_model.encode(chunk_texts)
            except Exception as e:
                raise EmbeddingError(len(chunk_texts), str(e))
            
            embedding_time = (datetime.utcnow() - embedding_start).total_seconds()
            logger.info(f"Embedding creation completed: shape={embeddings.shape} ({embedding_time:.3f}s)")
            
            # Step 4: Store in FAISS vector store
            logger.info("Step 4: Storing embeddings in FAISS")
            storage_start = datetime.utcnow()
            
            try:
                self.vector_store.create_index(file_id, embeddings, chunk_texts)
            except Exception as e:
                raise VectorStoreError("create_index", str(e))
            
            storage_time = (datetime.utcnow() - storage_start).total_seconds()
            logger.info(f"FAISS storage completed ({storage_time:.3f}s)")
            
            # Step 5: Update file status in database
            logger.info("Step 5: Updating file status in database")
            db_start = datetime.utcnow()
            
            success = self.db_manager.update_file_status(
                file_id=file_id,
                status="indexed",
                indexed_at=datetime.utcnow()
            )
            
            db_time = (datetime.utcnow() - db_start).total_seconds()
            
            if not success:
                logger.warning(f"Failed to update file status for {file_id}")
            else:
                logger.info(f"Database status update completed ({db_time:.3f}s)")
            
            # Log successful completion
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Document indexing completed successfully: file_id={file_id}, total_time={total_time:.3f}s")
            
            # Log performance metrics
            log_performance(
                "document_indexing",
                total_time,
                file_id=file_id,
                text_length=len(text),
                chunk_count=len(chunk_texts),
                extraction_time=extraction_time,
                chunking_time=chunking_time,
                embedding_time=embedding_time,
                storage_time=storage_time,
                db_time=db_time
            )
            
        except (TextExtractionError, TextChunkingError, EmbeddingError, VectorStoreError) as e:
            # Re-raise custom exceptions
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"document indexing {file_id} ({total_time:.3f}s)")
            
            # Update file status to error
            try:
                self.db_manager.update_file_status(file_id, "error")
                logger.info(f"File status updated to 'error' after indexing failure: {file_id}")
            except Exception as db_error:
                log_exception(logger, db_error, f"updating file status to 'error' for {file_id}")
            
            raise RAGPipelineError("document_indexing", str(e))
            
        except Exception as e:
            # Handle unexpected errors
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"document indexing {file_id} ({total_time:.3f}s)")
            
            # Update file status to error
            try:
                self.db_manager.update_file_status(file_id, "error")
                logger.info(f"File status updated to 'error' after indexing failure: {file_id}")
            except Exception as db_error:
                log_exception(logger, db_error, f"updating file status to 'error' for {file_id}")
            
            raise RAGPipelineError("document_indexing", str(e))
    
    def search_context(self, file_id: str, query: str, top_k: Optional[int] = None) -> List[str]:
        """
        Search for relevant chunks in the document using semantic similarity.
        
        Args:
            file_id: File identifier to search within
            query: User's question/query
            top_k: Number of top chunks to return (default: settings.top_k)
            
        Returns:
            List of relevant text chunks ordered by similarity
            
        Raises:
            RAGPipelineError: If search fails
        """
        if not self._models_initialized:
            raise ModelNotInitializedError("RAG Pipeline models")
        
        if top_k is None:
            top_k = settings.top_k
        
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Searching context: file_id={file_id}, query_length={len(query)}, top_k={top_k}")
            logger.debug(f"Query text: '{query[:100]}...'")
            
            # Check if index exists
            if not self.vector_store.index_exists(file_id):
                raise VectorStoreError("search", f"No index found for file {file_id}")
            
            # Create embedding for query
            logger.debug("Creating query embedding")
            embedding_start = datetime.utcnow()
            
            try:
                query_embedding = self.embedding_model.encode(query)
            except Exception as e:
                raise EmbeddingError(len(query), str(e))
            
            embedding_time = (datetime.utcnow() - embedding_start).total_seconds()
            logger.debug(f"Query embedding created ({embedding_time:.3f}s)")
            
            # Search for similar chunks
            logger.debug(f"Searching for top {top_k} similar chunks")
            search_start = datetime.utcnow()
            
            try:
                search_results = self.vector_store.search(file_id, query_embedding, top_k)
            except Exception as e:
                raise VectorStoreError("search", str(e))
            
            search_time = (datetime.utcnow() - search_start).total_seconds()
            
            # Extract chunk texts and log similarity scores
            context_chunks = []
            for i, (chunk_text, score) in enumerate(search_results):
                context_chunks.append(chunk_text)
                logger.debug(f"Chunk {i+1} (score: {score:.3f}): {chunk_text[:100]}...")
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Context search completed: {len(context_chunks)} chunks found ({total_time:.3f}s)")
            
            # Log performance metrics
            log_performance(
                "context_search",
                total_time,
                file_id=file_id,
                query_length=len(query),
                top_k=top_k,
                chunks_found=len(context_chunks),
                embedding_time=embedding_time,
                search_time=search_time
            )
            
            return context_chunks
            
        except (EmbeddingError, VectorStoreError) as e:
            # Re-raise custom exceptions
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"context search for {file_id} ({total_time:.3f}s)")
            raise RAGPipelineError("context_search", str(e))
            
        except Exception as e:
            # Handle unexpected errors
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"context search for {file_id} ({total_time:.3f}s)")
            raise RAGPipelineError("context_search", str(e))
    
    def generate_answer(self, question: str, context: List[str]) -> str:
        """
        Generate answer using LLM with provided context.
        
        Args:
            question: User's question
            context: List of relevant text chunks from document
            
        Returns:
            Generated answer text
            
        Raises:
            RAGPipelineError: If answer generation fails
        """
        if not self._models_initialized:
            raise ModelNotInitializedError("RAG Pipeline models")
        
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Generating answer: question_length={len(question)}, context_chunks={len(context)}")
            logger.debug(f"Question: '{question[:100]}...'")
            
            # Create prompt with context
            logger.debug("Creating prompt with context")
            prompt_start = datetime.utcnow()
            
            try:
                prompt = self.llm_manager.create_prompt(question, context)
            except Exception as e:
                raise LLMGenerationError(len(question), f"Prompt creation failed: {e}")
            
            prompt_time = (datetime.utcnow() - prompt_start).total_seconds()
            logger.debug(f"Prompt created: length={len(prompt)} characters ({prompt_time:.3f}s)")
            
            # Generate answer
            logger.debug("Generating answer with LLM")
            generation_start = datetime.utcnow()
            
            try:
                answer = self.llm_manager.generate(prompt)
            except Exception as e:
                raise LLMGenerationError(len(prompt), str(e))
            
            generation_time = (datetime.utcnow() - generation_start).total_seconds()
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Answer generation completed: length={len(answer)} characters ({total_time:.3f}s)")
            logger.debug(f"Answer preview: {answer[:200]}...")
            
            # Log performance metrics
            log_performance(
                "answer_generation",
                total_time,
                question_length=len(question),
                context_chunks=len(context),
                prompt_length=len(prompt),
                answer_length=len(answer),
                prompt_time=prompt_time,
                generation_time=generation_time
            )
            
            return answer
            
        except LLMGenerationError as e:
            # Re-raise custom exceptions
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"answer generation ({total_time:.3f}s)")
            raise RAGPipelineError("answer_generation", str(e))
            
        except Exception as e:
            # Handle unexpected errors
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"answer generation ({total_time:.3f}s)")
            raise RAGPipelineError("answer_generation", str(e))
    
    def process_question(self, file_id: str, question: str) -> str:
        """
        Complete question processing pipeline: search context → generate answer.
        
        This is a convenience method that combines context search and answer generation.
        
        Args:
            file_id: File identifier to search within
            question: User's question
            
        Returns:
            Generated answer text
            
        Raises:
            RAGPipelineError: If processing fails
        """
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Processing question: file_id={file_id}, question_length={len(question)}")
            
            # Search for relevant context
            logger.debug("Step 1: Searching for relevant context")
            context_start = datetime.utcnow()
            context = self.search_context(file_id, question)
            context_time = (datetime.utcnow() - context_start).total_seconds()
            
            if not context:
                logger.warning(f"No relevant context found for question in file {file_id}")
                return "Извините, я не смог найти релевантную информацию в документе для ответа на ваш вопрос."
            
            logger.debug(f"Context search completed: {len(context)} chunks ({context_time:.3f}s)")
            
            # Generate answer with context
            logger.debug("Step 2: Generating answer with context")
            answer_start = datetime.utcnow()
            answer = self.generate_answer(question, context)
            answer_time = (datetime.utcnow() - answer_start).total_seconds()
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Question processing completed: file_id={file_id}, total_time={total_time:.3f}s")
            
            # Log performance metrics
            log_performance(
                "question_processing_pipeline",
                total_time,
                file_id=file_id,
                question_length=len(question),
                context_chunks=len(context),
                answer_length=len(answer),
                context_time=context_time,
                answer_time=answer_time
            )
            
            return answer
            
        except Exception as e:
            total_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"question processing for {file_id} ({total_time:.3f}s)")
            raise RAGPipelineError("question_processing", str(e))
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """
        Get status information about the RAG pipeline.
        
        Returns:
            Dictionary with pipeline status information
        """
        try:
            # Get embedding model status
            embedding_status = {
                "initialized": getattr(self.embedding_model, 'is_initialized', False),
                "model_name": settings.embedding_model
            }
            
            # Get LLM status
            try:
                llm_status = self.llm_manager.get_model_info()
            except Exception as e:
                logger.debug(f"Error getting LLM status: {e}")
                llm_status = {
                    "initialized": False,
                    "model_name": settings.model_name,
                    "error": str(e)
                }
            
            status = {
                "models_initialized": self._models_initialized,
                "embedding_model_loaded": embedding_status.get("initialized", False),
                "llm_model_loaded": llm_status.get("initialized", False),
                "embedding_model": embedding_status,
                "llm_model": llm_status,
                "settings": {
                    "chunk_size": settings.chunk_size,
                    "chunk_overlap": settings.chunk_overlap,
                    "top_k": settings.top_k,
                    "max_file_size": settings.max_file_size,
                    "embedding_model": settings.embedding_model,
                    "llm_model": settings.model_name
                }
            }
            
            logger.debug(f"Pipeline status: models_initialized={self._models_initialized}")
            return status
            
        except Exception as e:
            log_exception(logger, e, "getting pipeline status")
            return {
                "models_initialized": False,
                "embedding_model_loaded": False,
                "llm_model_loaded": False,
                "error": str(e)
            }
    
    def validate_file_indexed(self, file_id: str) -> bool:
        """
        Check if file is properly indexed and ready for questions.
        
        Args:
            file_id: File identifier to check
            
        Returns:
            True if file is indexed and ready, False otherwise
        """
        start_time = datetime.utcnow()
        
        try:
            logger.debug(f"Validating file indexing: {file_id}")
            
            # Check database status
            file_record = self.db_manager.get_file(file_id)
            if not file_record:
                logger.warning(f"File record not found in database: {file_id}")
                return False
            
            if file_record.status != "indexed":
                logger.warning(f"File not indexed in database: {file_id} (status: {file_record.status})")
                return False
            
            logger.debug(f"Database status OK for file: {file_id}")
            
            # Check FAISS index exists
            if not self.vector_store.index_exists(file_id):
                logger.warning(f"FAISS index not found for file: {file_id}")
                return False
            
            logger.debug(f"FAISS index exists for file: {file_id}")
            
            # Check chunk count
            try:
                chunk_count = self.vector_store.get_chunk_count(file_id)
                if chunk_count == 0:
                    logger.warning(f"No chunks found in index for file: {file_id}")
                    return False
                
                validation_time = (datetime.utcnow() - start_time).total_seconds()
                logger.debug(f"File validation successful: {file_id} ({chunk_count} chunks, {validation_time:.3f}s)")
                
                # Log performance metrics
                log_performance(
                    "file_validation",
                    validation_time,
                    file_id=file_id,
                    chunk_count=chunk_count,
                    valid=True
                )
                
                return True
                
            except Exception as e:
                log_exception(logger, e, f"checking chunk count for file {file_id}")
                return False
            
        except Exception as e:
            validation_time = (datetime.utcnow() - start_time).total_seconds()
            log_exception(logger, e, f"validating file indexing for {file_id} ({validation_time:.3f}s)")
            
            # Log performance metrics for failed validation
            log_performance(
                "file_validation",
                validation_time,
                file_id=file_id,
                valid=False,
                error=str(e)[:100]
            )
            
            return False