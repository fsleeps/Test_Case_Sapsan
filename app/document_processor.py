"""
Document processor for extracting text from DOCX files.
"""

import logging
from pathlib import Path
from typing import List, Optional
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """Exception raised when document processing fails."""
    pass


class DocumentProcessor:
    """
    Handles extraction of text from DOCX files.
    
    Supports:
    - Paragraph text extraction
    - Header text extraction  
    - Table text extraction
    - Error handling for corrupted files
    """
    
    def extract_text(self, file_path: Path) -> str:
        """
        Извлекает текст из DOCX файла с использованием python-docx.
        
        Args:
            file_path: Путь к DOCX файлу
            
        Returns:
            str: Извлеченный текст из документа
            
        Raises:
            DocumentProcessingError: Если файл поврежден или не может быть прочитан
        """
        try:
            logger.info(f"Extracting text from DOCX file: {file_path}")
            
            # Проверяем существование файла
            if not file_path.exists():
                raise DocumentProcessingError(f"File not found: {file_path}")
            
            # Открываем документ
            try:
                document = Document(file_path)
            except Exception as e:
                raise DocumentProcessingError(f"Cannot open DOCX file: {e}")
            
            extracted_text = []
            
            # Извлекаем текст из параграфов и заголовков
            for paragraph in document.paragraphs:
                text = paragraph.text.strip()
                if text:  # Пропускаем пустые параграфы
                    extracted_text.append(text)
            
            # Извлекаем текст из таблиц
            for table in document.tables:
                table_text = self._extract_table_text(table)
                if table_text:
                    extracted_text.append(table_text)
            
            # Объединяем весь текст
            full_text = "\n\n".join(extracted_text)
            
            if not full_text.strip():
                logger.warning(f"No text extracted from file: {file_path}")
                return ""
            
            logger.info(f"Successfully extracted {len(full_text)} characters from {file_path}")
            return full_text
            
        except DocumentProcessingError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error processing file {file_path}: {e}")
            raise DocumentProcessingError(f"Failed to process document: {e}")
    
    def _extract_table_text(self, table: Table) -> str:
        """
        Извлекает текст из таблицы.
        
        Args:
            table: Объект таблицы из python-docx
            
        Returns:
            str: Текст из таблицы, отформатированный построчно
        """
        table_rows = []
        
        try:
            for row in table.rows:
                row_cells = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_cells.append(cell_text)
                
                if row_cells:  # Добавляем только непустые строки
                    table_rows.append(" | ".join(row_cells))
            
            return "\n".join(table_rows) if table_rows else ""
            
        except Exception as e:
            logger.warning(f"Error extracting table text: {e}")
            return ""


class TextChunker:
    """
    Handles text chunking for RAG processing.
    
    Splits text into overlapping chunks for better context preservation.
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize TextChunker.
        
        Args:
            chunk_size: Target size for each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
    
    def chunk_text(self, text: str, preserve_paragraphs: bool = True) -> List[dict]:
        """
        Разбивает текст на чанки размером ~500 символов с перекрытием.
        
        Args:
            text: Исходный текст для разбивки
            preserve_paragraphs: Если True, старается не разрывать параграфы
            
        Returns:
            List[dict]: Список словарей с информацией о чанках:
                - text: текст чанка
                - start_pos: начальная позиция в исходном тексте
                - end_pos: конечная позиция в исходном тексте
                - chunk_index: индекс чанка
        """
        if not text or not text.strip():
            return []
        
        logger.info(f"Chunking text of {len(text)} characters into chunks of ~{self.chunk_size} chars")
        
        chunks = []
        
        if preserve_paragraphs:
            chunks = self._chunk_by_paragraphs(text)
        else:
            chunks = self._chunk_by_characters(text)
        
        logger.info(f"Created {len(chunks)} chunks from text")
        return chunks
    
    def _chunk_by_paragraphs(self, text: str) -> List[dict]:
        """
        Разбивает текст на чанки, стараясь сохранить целостность параграфов.
        """
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Если добавление параграфа не превысит размер чанка
            if len(current_chunk) + len(paragraph) + 2 <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
            else:
                # Сохраняем текущий чанк, если он не пустой
                if current_chunk:
                    chunk_end = current_start + len(current_chunk)
                    chunks.append({
                        'text': current_chunk,
                        'start_pos': current_start,
                        'end_pos': chunk_end,
                        'chunk_index': chunk_index
                    })
                    chunk_index += 1
                    
                    # Начинаем новый чанк с перекрытием
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_start = chunk_end - len(overlap_text)
                    current_chunk = overlap_text + "\n\n" + paragraph if overlap_text else paragraph
                else:
                    current_chunk = paragraph
        
        # Добавляем последний чанк
        if current_chunk:
            chunks.append({
                'text': current_chunk,
                'start_pos': current_start,
                'end_pos': current_start + len(current_chunk),
                'chunk_index': chunk_index
            })
        
        return chunks
    
    def _chunk_by_characters(self, text: str) -> List[dict]:
        """
        Разбивает текст на чанки по количеству символов.
        """
        chunks = []
        chunk_index = 0
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Если это не последний чанк, пытаемся найти хорошее место для разрыва
            if end < len(text):
                # Ищем ближайший пробел или перенос строки
                for i in range(end, max(start + self.chunk_size // 2, end - 100), -1):
                    if text[i] in [' ', '\n', '.', '!', '?']:
                        end = i + 1
                        break
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    'text': chunk_text,
                    'start_pos': start,
                    'end_pos': end,
                    'chunk_index': chunk_index
                })
                chunk_index += 1
            
            # Следующий чанк начинается с перекрытием
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        
        return chunks
    
    def _get_overlap_text(self, text: str) -> str:
        """
        Получает текст для перекрытия из конца предыдущего чанка.
        """
        if len(text) <= self.chunk_overlap:
            return text
        
        overlap_start = len(text) - self.chunk_overlap
        
        # Пытаемся найти хорошее место для начала перекрытия
        for i in range(overlap_start, len(text)):
            if text[i] in [' ', '\n']:
                return text[i:].strip()
        
        return text[overlap_start:]