"""
Configuration module using pydantic-settings for environment variable management.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Model settings
    model_name: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    
    # RAG settings
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    
    # File settings
    max_file_size: int = 10 * 1024 * 1024  # 10 MB
    upload_dir: str = "data/files"
    
    # Database settings
    database_url: str = "sqlite:///data/db/app.db"
    
    # FAISS settings
    faiss_index_dir: str = "data/faiss"
    
    # API settings
    api_title: str = "Document QA System"
    api_version: str = "1.0.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Logging
    log_level: str = "INFO"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        protected_namespaces=('settings_',)
    )
    
    @property
    def upload_path(self) -> Path:
        """Get upload directory as Path object."""
        return Path(self.upload_dir)
    
    @property
    def faiss_path(self) -> Path:
        """Get FAISS index directory as Path object."""
        return Path(self.faiss_index_dir)
    
    @property
    def db_path(self) -> Path:
        """Get database path as Path object."""
        # Extract path from SQLite URL
        if self.database_url.startswith("sqlite:///"):
            return Path(self.database_url.replace("sqlite:///", ""))
        return Path("data/db/app.db")


# Global settings instance
settings = Settings()
