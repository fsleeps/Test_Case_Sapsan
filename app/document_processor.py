"""
Document processor for extracting text from DOCX files.
"""
import logging
from pathlib import Path
from typing import List
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    Handles extraction of text from DOCX files.
    """
    
    def extract_text(self, file_path: Path) -> str:

        try:
            if not file_path.exists():
                raise DocumentProcessingError(f"File not found: {file_path}")
            try:
                document = Document(file_path)
            except Exception as e:
                raise DocumentProcessingError(f"Cannot open DOCX file: {e}")
            
            paragraph_texts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            table_texts = []
            for table in document.tables:
                try:
                    table_rows = [
                        " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                        for row in table.rows
                        if any(cell.text.strip() for cell in row.cells)
                    ]
                    if table_rows:
                        table_texts.append("\n".join(table_rows))
                except Exception as e:
                    logger.warning(f"Error extracting table text: {e}")
            
            
            all_texts = paragraph_texts + table_texts
            full_text = "\n\n".join(all_texts)
            
            if not full_text.strip():
                logger.warning(f"No text extracted from file: {file_path}")
                return ""
            
            return full_text
            
        except Exception as e:
            logger.error(f"Unexpected error processing file {file_path}: {e}")
            raise DocumentProcessingError(f"Failed to process document: {e}")
    

class TextChunker:
    """
    Handles text chunking for RAG processing using LangChain's RecursiveCharacterTextSplitter.
    
    Splits text into overlapping chunks.
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        
        # Initialize LangChain's text splitter with Russian-friendly separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
            # Separators optimized for Russian text and general document structure
            separators=[
                "\n\n",  # Double newlines (paragraphs)
                "\n",    # Single newlines
                ". ",    # Sentence endings with space
                "! ",    # Exclamation with space
                "? ",    # Question with space
                "; ",    # Semicolon with space
                ", ",    # Comma with space
                " ",     # Spaces
                "",      # Character level (fallback)
            ]
        )
        

    
    def chunk_text(self, text: str, preserve_paragraphs: bool = True) -> List[dict]:
        if not text or not text.strip():
            return []
        
        try:
            chunk_texts = self.text_splitter.split_text(text)
            
            # Convert to the expected format with metadata using list comprehension
            current_pos = 0
            chunks = []
            
            for chunk_index, chunk_text in enumerate(chunk_texts):
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue
                
                # Find approximate position in original text
                start_pos = text.find(chunk_text, current_pos)
                if start_pos == -1:
                    start_pos = current_pos
                
                end_pos = start_pos + len(chunk_text)
                current_pos = max(current_pos, end_pos - self.chunk_overlap)
                
                chunks.append({
                    'text': chunk_text,
                    'start_pos': start_pos,
                    'end_pos': end_pos,
                    'chunk_index': chunk_index
                })
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking text with LangChain: {e}")
            raise
    
