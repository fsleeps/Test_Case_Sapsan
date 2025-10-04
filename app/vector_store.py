"""
Vector Store implementation using FAISS for efficient similarity search.
Manages document embeddings and metadata for RAG pipeline.
"""
import json
import logging
from typing import Dict, List, Tuple
import faiss
import numpy as np
from app.config import settings

logger = logging.getLogger(__name__)


class DocumentChunk:
    """Represents a document chunk with its metadata."""
    
    def __init__(self, text: str, file_id: str, chunk_index: int):
        self.text = text
        self.file_id = file_id
        self.chunk_index = chunk_index
    
    def to_dict(self) -> Dict:
        """Convert chunk to dictionary for serialization."""
        return {
            "text": self.text,
            "file_id": self.file_id,
            "chunk_index": self.chunk_index
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "DocumentChunk":
        """Create chunk from dictionary."""
        return cls(
            text=data["text"],
            file_id=data["file_id"],
            chunk_index=data["chunk_index"]
        )


class VectorStore:
    """
    FAISS-based vector store for document chunks.
    
    Manages embeddings and metadata for efficient similarity search.
    Each file has its own FAISS index for isolation and performance.
    """
    
    def __init__(self):
        """Initialize VectorStore with configuration from settings."""
        self.faiss_dir = settings.faiss_path
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        
        # Cache for loaded indexes and metadata
        self._indexes: Dict[str, faiss.Index] = {}
        self._metadata: Dict[str, List[DocumentChunk]] = {}
        
        # Check GPU availability for FAISS
        self.use_gpu = False
        self.gpu_resource = None
        
        try:
            import torch
            # Only try GPU if we have CUDA and the GPU version of FAISS
            if torch.cuda.is_available():
                try:
                    # Try to import GPU-specific FAISS functions
                    from faiss import StandardGpuResources, index_cpu_to_gpu
                    self.gpu_resource = StandardGpuResources()
                    self.use_gpu = True
                except (ImportError, AttributeError):
                    pass
                except Exception as e:
                    logger.warning(f"Failed to initialize FAISS GPU: {e}")
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Error checking GPU availability: {e}")
    
    def create_index(self, file_id: str, embeddings: np.ndarray, chunks: List[str]) -> None:
        """
        Create FAISS index for a document with embeddings and chunk metadata.
        
        Args:
            file_id: Unique identifier for the file
            embeddings: Array of embeddings with shape (n_chunks, embedding_dim)
            chunks: List of text chunks corresponding to embeddings
            
        Raises:
            ValueError: If embeddings and chunks have different lengths
            RuntimeError: If FAISS index creation fails
        """
        if len(embeddings) != len(chunks):
            raise ValueError(f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) must have same length")
        
        if len(embeddings) == 0:
            raise ValueError("Cannot create index with empty embeddings")
        
        try:
            # Ensure embeddings are float32 and contiguous (required by FAISS)
            embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
            
            # Create FAISS index (using IndexFlatIP for cosine similarity)
            dimension = embeddings.shape[1]
            
            if self.use_gpu and self.gpu_resource:
                try:
                    # Create GPU index
                    from faiss import index_cpu_to_gpu
                    cpu_index = faiss.IndexFlatIP(dimension)
                    index = index_cpu_to_gpu(self.gpu_resource, 0, cpu_index)
                except Exception as e:
                    logger.warning(f"Failed to create GPU index, falling back to CPU: {e}")
                    index = faiss.IndexFlatIP(dimension)
                    self.use_gpu = False
            else:
                # Create CPU index
                index = faiss.IndexFlatIP(dimension)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add embeddings to index
            index.add(embeddings)
            
            # Create metadata for chunks
            chunk_metadata = [
                DocumentChunk(text=chunk, file_id=file_id, chunk_index=i)
                for i, chunk in enumerate(chunks)
            ]
            
            # Cache the index and metadata
            self._indexes[file_id] = index
            self._metadata[file_id] = chunk_metadata
            
            # Save to disk
            self.save_index(file_id)
            
        except Exception as e:
            logger.error(f"Failed to create FAISS index for file {file_id}: {e}")
            raise RuntimeError(f"FAISS index creation failed: {e}") from e
    
    def search(self, file_id: str, query_embedding: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Search for most similar chunks to query embedding.
        
        Args:
            file_id: File identifier to search within
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            
        Returns:
            List of tuples (chunk_text, similarity_score)
            
        Raises:
            FileNotFoundError: If index for file_id doesn't exist
            ValueError: If query_embedding has wrong dimensions
        """
        try:
            # Load index if not in cache
            if file_id not in self._indexes:
                self.load_index(file_id)
            
            index = self._indexes[file_id]
            metadata = self._metadata[file_id]
            
            # Prepare query embedding
            query_embedding = np.ascontiguousarray(query_embedding.astype(np.float32))
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)
            
            # Normalize query for cosine similarity
            faiss.normalize_L2(query_embedding)
            
            # Perform search
            scores, indices = index.search(query_embedding, min(top_k, index.ntotal))
            
            # Extract results
            results = [
                (metadata[idx].text, float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx != -1  # Valid result
            ]
            
            return results
            
        except FileNotFoundError:
            logger.error(f"Index not found for file {file_id}")
            raise
        except Exception as e:
            logger.error(f"Search failed for file {file_id}: {e}")
            raise RuntimeError(f"Vector search failed: {e}") from e
    
    def save_index(self, file_id: str) -> None:
        """
        Save FAISS index and metadata to disk.
        
        Args:
            file_id: File identifier
            
        Raises:
            RuntimeError: If saving fails
        """
        if file_id not in self._indexes:
            raise ValueError(f"No index found for file {file_id}")
        
        try:
            index_path = self.faiss_dir / f"{file_id}.index"
            metadata_path = self.faiss_dir / f"{file_id}.metadata"
            
            # Convert GPU index to CPU for saving if necessary
            index_to_save = self._indexes[file_id]
            if self.use_gpu and hasattr(index_to_save, 'index'):
                # This is a GPU index, convert to CPU for saving
                index_to_save = faiss.index_gpu_to_cpu(index_to_save)
            
            # Save FAISS index
            faiss.write_index(index_to_save, str(index_path))
            
            # Save metadata as JSON
            metadata_dict = [chunk.to_dict() for chunk in self._metadata[file_id]]
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata_dict, f, ensure_ascii=False, indent=2)
            
        except Exception as e:
            logger.error(f"Failed to save index for file {file_id}: {e}")
            raise RuntimeError(f"Index saving failed: {e}") from e
    
    def load_index(self, file_id: str) -> None:
        """
        Load FAISS index and metadata from disk.
        
        Args:
            file_id: File identifier
            
        Raises:
            FileNotFoundError: If index files don't exist
            RuntimeError: If loading fails
        """
        index_path = self.faiss_dir / f"{file_id}.index"
        metadata_path = self.faiss_dir / f"{file_id}.metadata"
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        try:
            # Load FAISS index
            cpu_index = faiss.read_index(str(index_path))
            
            # Convert to GPU if available
            if self.use_gpu and self.gpu_resource:
                index = faiss.index_cpu_to_gpu(self.gpu_resource, 0, cpu_index)
            else:
                index = cpu_index
            
            # Load metadata
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata_dict = json.load(f)
            
            metadata = [DocumentChunk.from_dict(chunk_data) for chunk_data in metadata_dict]
            
            # Cache loaded data
            self._indexes[file_id] = index
            self._metadata[file_id] = metadata
            
        except Exception as e:
            logger.error(f"Failed to load index for file {file_id}: {e}")
            raise RuntimeError(f"Index loading failed: {e}") from e
    
    def index_exists(self, file_id: str) -> bool:
        """
        Check if index exists for given file_id.
        
        Args:
            file_id: File identifier
            
        Returns:
            True if index exists, False otherwise
        """
        index_path = self.faiss_dir / f"{file_id}.index"
        metadata_path = self.faiss_dir / f"{file_id}.metadata"
        return index_path.exists() and metadata_path.exists()
    
    
    def get_chunk_count(self, file_id: str) -> int:
        """
        Get number of chunks in index for given file_id.
        
        Args:
            file_id: File identifier
            
        Returns:
            Number of chunks in index
            
        Raises:
            FileNotFoundError: If index doesn't exist
        """
        if file_id not in self._indexes:
            if not self.index_exists(file_id):
                raise FileNotFoundError(f"Index not found for file {file_id}")
            self.load_index(file_id)
        
        return len(self._metadata[file_id])