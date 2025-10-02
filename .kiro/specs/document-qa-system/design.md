# Design Document

## Overview

Система представляет собой RAG (Retrieval-Augmented Generation) сервис для ответов на вопросы по документам. Архитектура построена на FastAPI для REST API, FAISS для векторного поиска, SQLite для хранения метаданных, и локальной LLM модели Qwen/Qwen2.5-7B-Instruct-AWQ через LangChain. Система полностью контейнеризирована с помощью Docker и запускается через docker-compose.

### Основной поток работы

1. **Загрузка документа**: Пользователь загружает DOCX файл → FastAPI сохраняет файл на диск (data/files/) → метаданные сохраняются в SQLite → возвращается file_id
2. **Индексация**: RAG-пайплайн извлекает текст из файла → разбивает на чанки (~500 символов) → создает эмбеддинги → сохраняет в FAISS
3. **Отправка вопроса**: Пользователь отправляет вопрос с file_id → система создает запись в SQLite → запускает асинхронную обработку → возвращает question_id
4. **Обработка вопроса**: Создается эмбеддинг вопроса → поиск релевантных чанков в FAISS → формирование промпта с контекстом → генерация ответа через LLM → сохранение результата в SQLite
5. **Получение ответа**: Пользователь запрашивает статус по question_id → система возвращает ответ или статус обработки

## Architecture

### Компонентная диаграмма

```mermaid
graph TB
    Client[HTTP Client]
    API[FastAPI Application]
    FileHandler[File Handler]
    RAGPipeline[RAG Pipeline]
    VectorStore[FAISS Vector Store]
    LLM[Qwen LLM via LangChain]
    DB[(SQLite Database)]
    FileSystem[(File System: data/files/)]
    
    Client -->|HTTP Requests| API
    API --> FileHandler
    API --> RAGPipeline
    API --> DB
    FileHandler --> FileSystem
    FileHandler --> DB
    RAGPipeline --> FileSystem
    RAGPipeline --> VectorStore
    RAGPipeline --> LLM
    RAGPipeline --> DB
```

### Слои архитектуры

1. **API Layer** (FastAPI)
   - Обработка HTTP запросов
   - Валидация входных данных
   - Управление эндпоинтами
   - Обработка ошибок

2. **Service Layer**
   - FileService: управление загрузкой и хранением файлов
   - QuestionService: управление вопросами и ответами
   - RAGService: координация RAG пайплайна

3. **Data Layer**
   - SQLite: метаданные файлов и вопросов
   - FAISS: векторные индексы документов
   - File System: хранение DOCX файлов

4. **ML Layer**
   - Document Processor: извлечение текста из DOCX
   - Text Chunker: разбивка текста на чанки
   - Embedding Model: создание векторных представлений
   - LLM: генерация ответов

## Components and Interfaces

### 1. API Endpoints

#### POST /upload
Загрузка DOCX файла в систему.

**Request:**
```
Content-Type: multipart/form-data
file: <binary DOCX file>
```

**Response (200 OK):**
```json
{
  "file_id": "uuid-string",
  "filename": "document.docx",
  "status": "uploaded",
  "created_at": "2025-10-02T10:30:00Z"
}
```

**Error Responses:**
- 400: Invalid file format
- 413: File too large
- 422: Cannot process file

#### POST /ask
Отправка вопроса по загруженному документу.

**Request:**
```json
{
  "file_id": "uuid-string",
  "question": "Какая основная тема документа?"
}
```

**Response (200 OK):**
```json
{
  "question_id": "uuid-string",
  "file_id": "uuid-string",
  "question": "Какая основная тема документа?",
  "status": "pending",
  "created_at": "2025-10-02T10:31:00Z"
}
```

**Error Responses:**
- 400: Invalid request (empty question)
- 404: File not found
- 503: Service unavailable

#### GET /answer/{question_id}
Получение ответа на вопрос.

**Response (200 OK) - Completed:**
```json
{
  "question_id": "uuid-string",
  "file_id": "uuid-string",
  "question": "Какая основная тема документа?",
  "answer": "Основная тема документа - ...",
  "status": "completed",
  "created_at": "2025-10-02T10:31:00Z",
  "completed_at": "2025-10-02T10:31:15Z"
}
```

**Response (200 OK) - Processing:**
```json
{
  "question_id": "uuid-string",
  "status": "processing",
  "message": "Your question is being processed"
}
```

**Response (200 OK) - Error:**
```json
{
  "question_id": "uuid-string",
  "status": "error",
  "error": "Failed to generate answer: ..."
}
```

**Error Responses:**
- 404: Question not found

### 2. File Handler Component

**Responsibilities:**
- Сохранение загруженных файлов на диск
- Генерация уникальных имен файлов
- Валидация формата файлов
- Управление файловой системой

**Interface:**
```python
class FileHandler:
    def save_file(self, file: UploadFile) -> FileMetadata:
        """Сохраняет файл на диск и возвращает метаданные"""
        pass
    
    def get_file_path(self, file_id: str) -> Path:
        """Возвращает путь к файлу по ID"""
        pass
    
    def validate_file(self, file: UploadFile) -> bool:
        """Проверяет, что файл является валидным DOCX"""
        pass
```

### 3. RAG Pipeline Component

**Responsibilities:**
- Извлечение текста из DOCX файлов
- Разбивка текста на чанки
- Создание эмбеддингов
- Индексация в FAISS
- Поиск релевантного контекста
- Генерация ответов через LLM

**Interface:**
```python
class RAGPipeline:
    def index_document(self, file_id: str, file_path: Path) -> None:
        """Индексирует документ в FAISS"""
        pass
    
    def extract_text(self, file_path: Path) -> str:
        """Извлекает текст из DOCX файла"""
        pass
    
    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Разбивает текст на чанки"""
        pass
    
    def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Создает эмбеддинги для чанков"""
        pass
    
    def search_context(self, file_id: str, query: str, top_k: int = 3) -> List[str]:
        """Ищет релевантные чанки в FAISS"""
        pass
    
    def generate_answer(self, question: str, context: List[str]) -> str:
        """Генерирует ответ через LLM"""
        pass
```

### 4. Database Manager Component

**Responsibilities:**
- Управление SQLite базой данных
- CRUD операции для файлов и вопросов
- Управление статусами обработки

**Schema:**

**Table: files**
```sql
CREATE TABLE files (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    indexed_at TIMESTAMP
);
```

**Table: questions**
```sql
CREATE TABLE questions (
    id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    status TEXT NOT NULL,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    FOREIGN KEY (file_id) REFERENCES files(id)
);
```

**Interface:**
```python
class DatabaseManager:
    def create_file_record(self, file_id: str, filename: str, filepath: str) -> None:
        """Создает запись о файле"""
        pass
    
    def get_file(self, file_id: str) -> Optional[FileRecord]:
        """Получает информацию о файле"""
        pass
    
    def update_file_status(self, file_id: str, status: str) -> None:
        """Обновляет статус файла"""
        pass
    
    def create_question_record(self, question_id: str, file_id: str, question: str) -> None:
        """Создает запись о вопросе"""
        pass
    
    def get_question(self, question_id: str) -> Optional[QuestionRecord]:
        """Получает информацию о вопросе"""
        pass
    
    def update_question_answer(self, question_id: str, answer: str, status: str) -> None:
        """Обновляет ответ и статус вопроса"""
        pass
```

### 5. Vector Store Component

**Responsibilities:**
- Управление FAISS индексами
- Сохранение и загрузка индексов
- Поиск по векторам
- Управление метаданными чанков

**Interface:**
```python
class VectorStore:
    def create_index(self, file_id: str, embeddings: np.ndarray, chunks: List[str]) -> None:
        """Создает FAISS индекс для документа"""
        pass
    
    def search(self, file_id: str, query_embedding: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """Ищет наиболее похожие чанки"""
        pass
    
    def save_index(self, file_id: str) -> None:
        """Сохраняет индекс на диск"""
        pass
    
    def load_index(self, file_id: str) -> None:
        """Загружает индекс с диска"""
        pass
```

### 6. LLM Manager Component

**Responsibilities:**
- Инициализация и управление LLM моделью
- Создание промптов
- Генерация ответов
- Управление контекстом

**Interface:**
```python
class LLMManager:
    def initialize_model(self) -> None:
        """Загружает модель Qwen через Hugging Face"""
        pass
    
    def create_prompt(self, question: str, context: List[str]) -> str:
        """Создает промпт с контекстом"""
        pass
    
    def generate(self, prompt: str) -> str:
        """Генерирует ответ"""
        pass
```

### 7. Embedding Model Component

**Responsibilities:**
- Создание векторных представлений текста
- Управление моделью эмбеддингов

**Interface:**
```python
class EmbeddingModel:
    def initialize_model(self) -> None:
        """Загружает модель эмбеддингов (например, sentence-transformers)"""
        pass
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Создает эмбеддинги для текста или списка текстов"""
        pass
```

## Data Models

### Pydantic Models для API

```python
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional

class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    status: str
    created_at: datetime

class QuestionRequest(BaseModel):
    file_id: str
    question: str = Field(..., min_length=1)

class QuestionResponse(BaseModel):
    question_id: str
    file_id: str
    question: str
    status: str
    created_at: datetime

class AnswerResponse(BaseModel):
    question_id: str
    file_id: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    status: str
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
```

### Internal Data Models

```python
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Optional

@dataclass
class FileRecord:
    id: str
    filename: str
    filepath: Path
    status: str
    created_at: datetime
    indexed_at: Optional[datetime] = None

@dataclass
class QuestionRecord:
    id: str
    file_id: str
    question: str
    answer: Optional[str]
    status: str
    error: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime] = None

@dataclass
class DocumentChunk:
    text: str
    embedding: np.ndarray
    file_id: str
    chunk_index: int
```

## Error Handling

### Error Types

1. **Validation Errors (400)**
   - Invalid file format
   - Empty question
   - Missing required fields

2. **Not Found Errors (404)**
   - File ID not found
   - Question ID not found

3. **Processing Errors (422)**
   - Cannot read DOCX file
   - Cannot extract text
   - Corrupted file

4. **Server Errors (500)**
   - Database errors
   - Model loading errors
   - Unexpected exceptions

5. **Service Unavailable (503)**
   - Model not loaded
   - System overloaded

### Error Handling Strategy

```python
from fastapi import HTTPException
from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )

# Специфичные обработчики для каждого типа ошибок
class FileNotFoundError(Exception):
    pass

class InvalidFileFormatError(Exception):
    pass

# И т.д.
```

## Validation Strategy

### Manual Testing

1. **File Upload Validation**
   - Проверка загрузки различных DOCX файлов
   - Валидация обработки ошибок формата
   - Проверка генерации уникальных имен

2. **RAG Pipeline Validation**
   - Проверка извлечения текста из DOCX
   - Валидация разбивки на чанки
   - Проверка создания эмбеддингов
   - Валидация работы с LLM

3. **Database Operations**
   - Проверка CRUD операций
   - Валидация обновления статусов
   - Проверка связей между таблицами

4. **Vector Store Operations**
   - Проверка создания индекса
   - Валидация поиска
   - Проверка сохранения/загрузки

### Integration Validation

1. **API Endpoint Validation**
   - Проверка полного flow: upload → ask → answer
   - Валидация обработки ошибок
   - Проверка асинхронной обработки

2. **RAG Pipeline Integration**
   - Валидация полного пайплайна от файла до ответа
   - Проверка с реальными DOCX файлами

### Test Data

- Подготовить набор тестовых DOCX файлов
- Создать примеры данных для базы данных
- Подготовить примеры ответов LLM

## Docker Configuration

### Dockerfile Structure

```dockerfile
FROM python:3.11-slim

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Копирование requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование кода приложения
COPY . .

# Создание директорий для данных
RUN mkdir -p data/files data/faiss data/db

# Экспозиция порта
EXPOSE 8000

# Команда запуска
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    environment:
      - MODEL_NAME=Qwen/Qwen2.5-7B-Instruct-AWQ
      - CHUNK_SIZE=500
      - TOP_K=3
      - EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-mpnet-base-v2
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Volume Management

- `./data/files`: Хранение загруженных DOCX файлов
- `./data/faiss`: Хранение FAISS индексов
- `./data/db`: SQLite база данных
- `./models`: Кеш для Hugging Face моделей

## Configuration Management

### Environment Variables

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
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
    
    class Config:
        env_file = ".env"
```

## Deployment Considerations

### Resource Requirements

- **CPU**: Минимум 4 cores (рекомендуется 8+)
- **RAM**: Минимум 16 GB (рекомендуется 32 GB для модели)
- **GPU**: NVIDIA GPU с минимум 8 GB VRAM (для AWQ модели)
- **Disk**: Минимум 20 GB для моделей и данных

### Scaling Considerations

1. **Horizontal Scaling**: Использование очереди задач (Celery/RQ) для обработки вопросов
2. **Caching**: Кеширование эмбеддингов и частых запросов
3. **Load Balancing**: Nginx для распределения нагрузки между инстансами API

### Monitoring

- Логирование всех операций
- Метрики производительности (время обработки, использование памяти)
- Health check эндпоинт для мониторинга состояния системы

## Security Considerations

1. **File Upload Security**
   - Валидация MIME типов
   - Ограничение размера файлов
   - Сканирование на вредоносный контент

2. **API Security**
   - Rate limiting
   - CORS настройки
   - Опциональная аутентификация (JWT)

3. **Data Privacy**
   - Изоляция данных пользователей
   - Опция удаления файлов и вопросов
   - Шифрование чувствительных данных

## Performance Optimization

### Embedding Optimization

- Батчинг при создании эмбеддингов
- Использование GPU для ускорения
- Кеширование эмбеддингов документов

### FAISS Optimization

- Использование GPU FAISS для больших индексов
- Оптимизация параметров индекса (IVF, PQ)
- Периодическая оптимизация индексов

### LLM Optimization

- Использование AWQ квантизации для уменьшения памяти
- Оптимизация параметров генерации (temperature, top_p)
- Кеширование промптов

### Async Processing

- Использование FastAPI async/await
- Background tasks для индексации
- Асинхронная обработка вопросов
