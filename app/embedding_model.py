"""
Embedding Model module for creating text embeddings using sentence-transformers.
"""
import logging
import numpy as np
import torch
from typing import List
from sentence_transformers import SentenceTransformer
from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Handles text embedding creation using sentence-transformers models.
    
    This class provides functionality to:
    - Initialize and load sentence-transformers models
    - Create embeddings for single texts or batches
    - Support efficient batch processing
    """
    
    def __init__(self):
        self.model = None
        self.model_name = settings.embedding_model
        self.is_initialized = False
    
    def initialize_model(self) -> None:
        """
        Load the sentence-transformers model.
        
        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Initializing embedding model: {self.model_name}")
            
            # Determine device for embeddings
            if torch.cuda.is_available():
                device = "cuda"
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"🚀 Using GPU for embeddings: {gpu_name}")
            else:
                device = "cpu"
                logger.warning("⚠️  Using CPU for embeddings (slower)")
            
            # Load the sentence-transformers model with device specification
            self.model = SentenceTransformer(self.model_name, device=device)
            
            # Log model information
            logger.info(f"✓ Successfully loaded embedding model: {self.model_name}")
            logger.info(f"   Device: {device}")
            logger.info(f"   Max sequence length: {self.model.max_seq_length}")
            logger.info(f"   Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
            
            self.is_initialized = True
            
        except Exception as e:
            logger.error(f"Failed to initialize embedding model {self.model_name}: {str(e)}")
            raise Exception(f"Failed to load embedding model: {str(e)}")
    
    def encode(self, texts: str | List[str], batch_size: int = 32) -> np.ndarray:
        """
        Create embeddings for text(s).
        
        Args:
            texts: Single text string or list of text strings
            batch_size: Batch size for processing multiple texts (default: 32)
            
        Returns:
            numpy.ndarray: Embeddings array. Shape (embedding_dim,) for single text,
                          or (num_texts, embedding_dim) for multiple texts
                          
        Raises:
            RuntimeError: If model is not initialized
            Exception: If encoding fails
        """
        if not self.is_initialized or self.model is None:
            raise RuntimeError("Model not initialized. Call initialize_model() first.")
        
        try:
            # Handle single text input
            if isinstance(texts, str):
                logger.debug(f"Creating embedding for single text (length: {len(texts)} chars)")
                embeddings = self.model.encode([texts], batch_size=1)
                return embeddings[0]  # Return single embedding vector
            
            # Handle batch input
            elif isinstance(texts, list):
                if not texts:
                    raise ValueError("Empty text list provided")
                
                logger.debug(f"Creating embeddings for {len(texts)} texts with batch_size={batch_size}")
                embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 10)
                return embeddings
            
            else:
                raise ValueError(f"Invalid input type: {type(texts)}. Expected str or List[str]")
                
        except ValueError as e:
            logger.error(f"Failed to create embeddings: {str(e)}")
            raise e
        except Exception as e:
            logger.error(f"Failed to create embeddings: {str(e)}")
            raise Exception(f"Embedding creation failed: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            int: Embedding dimension
            
        Raises:
            RuntimeError: If model is not initialized
        """
        if not self.is_initialized or self.model is None:
            raise RuntimeError("Model not initialized. Call initialize_model() first.")
        
        return self.model.get_sentence_embedding_dimension()