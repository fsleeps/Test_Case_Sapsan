# Document QA System

Система для ответов на вопросы по документам на основе RAG (Retrieval-Augmented Generation) архитектуры. Позволяет загружать DOCX файлы и задавать вопросы по их содержимому с использованием локальной LLM модели Qwen/Qwen2.5-7B-Instruct-AWQ.

## Особенности

- 🚀 **REST API** на базе FastAPI с автоматической документацией
- 📄 **Поддержка DOCX** файлов с извлечением текста из параграфов и таблиц
- 🔍 **Векторный поиск** с использованием FAISS для быстрого семантического поиска
- 🤖 **Локальная LLM** модель Qwen/Qwen2.5-7B-Instruct-AWQ через Transformers
- ✂️ **Умное разбиение текста** с использованием LangChain RecursiveCharacterTextSplitter
- 🗄️ **SQLite база данных** для хранения метаданных файлов и вопросов
- ⚡ **Асинхронная обработка** документов и вопросов
- 🐳 **Docker контейнеризация** с поддержкой GPU
- 📊 **Подробное логирование** и мониторинг производительности
- 🌐 **CORS поддержка** для веб-клиентов
- ⚡ **uv** для быстрого управления зависимостями Python

## Ключевые технологии

### Управление зависимостями
- **uv** - Сверхбыстрый менеджер пакетов Python (10-100x быстрее pip)
- **pyproject.toml** - Современный стандарт конфигурации Python проектов
- **uv.lock** - Детерминистические сборки с заблокированными версиями

### Обработка текста
- **LangChain RecursiveCharacterTextSplitter** - Интеллектуальное разбиение текста на чанки
- **sentence-transformers** - Создание семантических эмбеддингов
- **python-docx** - Извлечение текста из DOCX файлов

### Машинное обучение
- **Transformers** - Прямая работа с моделями Hugging Face
- **Qwen/Qwen2.5-7B-Instruct-AWQ** - Квантизованная LLM модель для эффективного inference
- **FAISS** - Быстрый векторный поиск с поддержкой GPU

### Инфраструктура
- **FastAPI** - Современный веб-фреймворк с автоматической документацией
- **SQLAlchemy** - ORM для работы с базой данных
- **Docker** - Контейнеризация с оптимизированными образами

## Архитектура

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   HTTP Client   │───▶│   FastAPI API   │───▶│  File Handler   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   RAG Pipeline  │    │  File System    │
                       └─────────────────┘    └─────────────────┘
                                │
                    ┌───────────┼───────────┐
                    ▼           ▼           ▼
            ┌─────────────┐ ┌─────────┐ ┌─────────────┐
            │ FAISS Store │ │ Qwen LLM│ │SQLite Database│
            └─────────────┘ └─────────┘ └─────────────┘
```

## Системные требования

### Минимальные требования
- **CPU**: 4 ядра (Intel/AMD x64)
- **RAM**: 16 GB
- **Диск**: 20 GB свободного места
- **GPU**: NVIDIA GPU с 8 GB VRAM (для AWQ модели)
- **ОС**: Linux, Windows, macOS с поддержкой Docker

### Рекомендуемые требования
- **CPU**: 8+ ядер
- **RAM**: 32 GB
- **GPU**: NVIDIA GPU с 12+ GB VRAM
- **Диск**: SSD с 50+ GB свободного места

### Программное обеспечение
- Docker 20.10+
- Docker Compose 2.0+
- NVIDIA Docker Runtime (для GPU поддержки)
- uv (для управления зависимостями Python)

## Быстрый старт

### 1. Клонирование репозитория

```bash
git clone <repository-url>
cd document-qa-system
```

### 1.1. Установка uv (если не установлен)

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Или через pip
pip install uv
```

### 2. Настройка окружения

Скопируйте файл с примером переменных окружения:

```bash
cp .env.example .env
```

При необходимости отредактируйте `.env` файл для изменения настроек.

### 3. Запуск через Docker Compose

```bash
# Сборка образа с uv (первый запуск)
docker-compose build

# Запуск в фоновом режиме
docker-compose up -d

# Просмотр логов
docker-compose logs -f

# Остановка
docker-compose down
```

### 4. Проверка работоспособности

```bash
# Проверка health check
curl http://localhost:8000/health

# Открытие документации API
open http://localhost:8000/docs
```

## API Документация

### Эндпоинты

#### 1. Загрузка документа

**POST** `/upload`

Загружает DOCX файл в систему для последующей индексации.

**Запрос:**
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.docx"
```

**Ответ (200 OK):**
```json
{
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "document.docx",
  "status": "uploaded",
  "created_at": "2025-10-02T10:30:00Z"
}
```

**Возможные ошибки:**
- `400` - Неверный формат файла
- `413` - Файл слишком большой (>10MB)
- `422` - Не удается обработать файл

#### 2. Отправка вопроса

**POST** `/ask`

Отправляет вопрос по загруженному документу.

**Запрос:**
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "550e8400-e29b-41d4-a716-446655440000",
    "question": "Какая основная тема документа?"
  }'
```

**Ответ (200 OK):**
```json
{
  "question_id": "660e8400-e29b-41d4-a716-446655440001",
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "question": "Какая основная тема документа?",
  "status": "pending",
  "created_at": "2025-10-02T10:31:00Z"
}
```

**Возможные ошибки:**
- `400` - Пустой вопрос или неверные данные
- `404` - Файл не найден
- `503` - Сервис недоступен

#### 3. Получение ответа

**GET** `/answer/{question_id}`

Получает ответ на заданный вопрос.

**Запрос:**
```bash
curl -X GET "http://localhost:8000/answer/660e8400-e29b-41d4-a716-446655440001"
```

**Ответ при завершенной обработке (200 OK):**
```json
{
  "question_id": "660e8400-e29b-41d4-a716-446655440001",
  "file_id": "550e8400-e29b-41d4-a716-446655440000",
  "question": "Какая основная тема документа?",
  "answer": "Основная тема документа касается...",
  "status": "completed",
  "created_at": "2025-10-02T10:31:00Z",
  "completed_at": "2025-10-02T10:31:15Z"
}
```

**Ответ при обработке (200 OK):**
```json
{
  "question_id": "660e8400-e29b-41d4-a716-446655440001",
  "status": "processing",
  "created_at": "2025-10-02T10:31:00Z"
}
```

**Ответ при ошибке (200 OK):**
```json
{
  "question_id": "660e8400-e29b-41d4-a716-446655440001",
  "status": "error",
  "error": "Описание ошибки",
  "created_at": "2025-10-02T10:31:00Z",
  "completed_at": "2025-10-02T10:31:10Z"
}
```

**Возможные ошибки:**
- `404` - Вопрос не найден

#### 4. Проверка состояния

**GET** `/health`

Проверяет состояние системы и готовность моделей.

**Запрос:**
```bash
curl -X GET "http://localhost:8000/health"
```

**Ответ (200 OK):**
```json
{
  "status": "healthy",
  "timestamp": "2025-10-02T10:30:00Z",
  "version": "1.0.0",
  "models_initialized": true
}
```

## Примеры использования

### Полный workflow

```bash
# 1. Загрузка документа
UPLOAD_RESPONSE=$(curl -s -X POST "http://localhost:8000/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@example.docx")

FILE_ID=$(echo $UPLOAD_RESPONSE | jq -r '.file_id')
echo "Файл загружен с ID: $FILE_ID"

# 2. Ожидание индексации (проверяем статус файла через базу данных)
# В реальном приложении можно добавить эндпоинт для проверки статуса файла

# 3. Отправка вопроса
ASK_RESPONSE=$(curl -s -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d "{\"file_id\": \"$FILE_ID\", \"question\": \"О чем этот документ?\"}")

QUESTION_ID=$(echo $ASK_RESPONSE | jq -r '.question_id')
echo "Вопрос отправлен с ID: $QUESTION_ID"

# 4. Получение ответа (может потребоваться несколько попыток)
while true; do
  ANSWER_RESPONSE=$(curl -s -X GET "http://localhost:8000/answer/$QUESTION_ID")
  STATUS=$(echo $ANSWER_RESPONSE | jq -r '.status')
  
  if [ "$STATUS" = "completed" ]; then
    echo "Ответ получен:"
    echo $ANSWER_RESPONSE | jq -r '.answer'
    break
  elif [ "$STATUS" = "error" ]; then
    echo "Ошибка при обработке:"
    echo $ANSWER_RESPONSE | jq -r '.error'
    break
  else
    echo "Статус: $STATUS, ожидание..."
    sleep 5
  fi
done
```

### Пакетная обработка

```bash
#!/bin/bash

# Обработка нескольких файлов
for file in documents/*.docx; do
  echo "Обработка файла: $file"
  
  # Загрузка
  RESPONSE=$(curl -s -X POST "http://localhost:8000/upload" \
    -F "file=@$file")
  
  FILE_ID=$(echo $RESPONSE | jq -r '.file_id')
  echo "Файл $file загружен с ID: $FILE_ID"
  
  # Сохранение ID для дальнейшей обработки
  echo "$FILE_ID:$file" >> uploaded_files.txt
done
```

## Конфигурация

### Переменные окружения

| Переменная | Описание | Значение по умолчанию |
|------------|----------|----------------------|
| `MODEL_NAME` | Название LLM модели | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| `EMBEDDING_MODEL` | Модель для эмбеддингов | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| `CHUNK_SIZE` | Размер чанков текста | `500` |
| `CHUNK_OVERLAP` | Перекрытие чанков | `50` |
| `TOP_K` | Количество релевантных чанков | `3` |
| `MAX_FILE_SIZE` | Максимальный размер файла (байты) | `10485760` (10MB) |
| `UPLOAD_DIR` | Директория для файлов | `data/files` |
| `DATABASE_URL` | URL базы данных | `sqlite:///data/db/app.db` |
| `FAISS_INDEX_DIR` | Директория FAISS индексов | `data/faiss` |
| `LOG_LEVEL` | Уровень логирования | `INFO` |

### Настройка GPU

Для использования GPU убедитесь, что установлен NVIDIA Docker Runtime:

```bash
# Проверка поддержки GPU
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi

# Если GPU не обнаружен, установите nvidia-docker2
sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

## Структура проекта

```
document-qa-system/
├── app/                          # Основной код приложения
│   ├── main.py                   # FastAPI приложение
│   ├── config.py                 # Конфигурация
│   ├── models.py                 # SQLAlchemy и Pydantic модели
│   ├── database.py               # Управление SQLite
│   ├── file_handler.py           # Обработка файлов
│   ├── document_processor.py     # Извлечение текста из DOCX
│   ├── embedding_model.py        # Модель эмбеддингов
│   ├── vector_store.py           # FAISS векторное хранилище
│   ├── llm_manager.py            # Управление LLM моделью
│   ├── rag_pipeline.py           # RAG пайплайн
│   ├── startup.py                # Инициализация системы
│   ├── logging_config.py         # Настройка логирования
│   └── exceptions.py             # Пользовательские исключения
├── data/                         # Данные приложения
│   ├── files/                    # Загруженные DOCX файлы
│   ├── faiss/                    # FAISS индексы
│   └── db/                       # SQLite база данных
├── logs/                         # Логи приложения
├── tests/                        # Тесты
├── docker-compose.yml            # Docker Compose конфигурация
├── Dockerfile                    # Docker образ
├── pyproject.toml                # Python зависимости и конфигурация проекта
├── uv.lock                       # Заблокированные версии зависимостей
├── .env.example                  # Пример переменных окружения
└── README.md                     # Документация
```

## Мониторинг и логирование

### Логи

Система ведет подробные логи всех операций:

```bash
# Просмотр логов в реальном времени
docker-compose logs -f api

# Просмотр логов конкретного контейнера
docker logs document-qa-api

# Логи сохраняются в директории logs/
tail -f logs/app.log
```

### Уровни логирования

- **DEBUG**: Детальная информация для отладки
- **INFO**: Общая информация о работе системы
- **WARNING**: Предупреждения о потенциальных проблемах
- **ERROR**: Ошибки, требующие внимания
- **CRITICAL**: Критические ошибки, влияющие на работу системы

### Метрики производительности

Система автоматически логирует метрики производительности:

- Время загрузки файлов
- Время индексации документов
- Время обработки вопросов
- Время генерации ответов
- Использование памяти и GPU

## Troubleshooting

### Частые проблемы

#### 1. Контейнер не запускается

**Проблема**: `docker-compose up` завершается с ошибкой

**Решения**:
```bash
# Проверьте логи
docker-compose logs

# Проверьте доступность портов
netstat -tulpn | grep 8000

# Пересоберите образ
docker-compose build --no-cache
docker-compose up
```

#### 2. GPU не обнаружен

**Проблема**: Модель загружается на CPU вместо GPU

**Решения**:
```bash
# Проверьте поддержку GPU в Docker
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi

# Установите nvidia-docker2
sudo apt-get install nvidia-docker2
sudo systemctl restart docker

# Проверьте конфигурацию docker-compose.yml
# Убедитесь, что секция deploy.resources.reservations.devices настроена
```

#### 3. Модель не загружается

**Проблема**: Ошибки при загрузке LLM модели

**Решения**:
```bash
# Проверьте доступное место на диске
df -h

# Проверьте доступную память
free -h

# Очистите кеш Docker
docker system prune -a

# Проверьте логи загрузки модели
docker-compose logs api | grep -i "model"
```

#### 4. Медленная обработка

**Проблема**: Долгое время ответа на вопросы

**Возможные причины и решения**:

- **Недостаток GPU памяти**: Уменьшите `CHUNK_SIZE` или `TOP_K`
- **Большие документы**: Оптимизируйте размер чанков
- **Недостаток RAM**: Увеличьте память или используйте swap

```bash
# Мониторинг ресурсов
docker stats document-qa-api

# Проверка использования GPU
nvidia-smi

# Настройка параметров в .env
CHUNK_SIZE=300
TOP_K=2
```

#### 5. Ошибки при загрузке файлов

**Проблема**: Файлы не загружаются или обрабатываются с ошибками

**Решения**:
```bash
# Проверьте формат файла
file document.docx

# Проверьте размер файла
ls -lh document.docx

# Проверьте права доступа к директории data/
ls -la data/

# Создайте директории вручную, если нужно
mkdir -p data/files data/faiss data/db
chmod 755 data/
```

#### 6. База данных заблокирована

**Проблема**: SQLite database is locked

**Решения**:
```bash
# Остановите все контейнеры
docker-compose down

# Проверьте процессы, использующие файл БД
lsof data/db/app.db

# Удалите lock файлы
rm -f data/db/app.db-*

# Перезапустите систему
docker-compose up
```

### Диагностика

#### Проверка состояния системы

```bash
# Health check
curl http://localhost:8000/health

# Проверка API документации
curl http://localhost:8000/docs

# Проверка OpenAPI схемы
curl http://localhost:8000/openapi.json
```

#### Тестирование компонентов

```bash
# Тест загрузки файла
curl -X POST "http://localhost:8000/upload" \
  -F "file=@test.docx" \
  -v

# Тест с некорректным файлом
curl -X POST "http://localhost:8000/upload" \
  -F "file=@test.txt" \
  -v
```

#### Анализ логов

```bash
# Поиск ошибок в логах
docker-compose logs api | grep -i error

# Поиск предупреждений
docker-compose logs api | grep -i warning

# Фильтрация по времени (последние 10 минут)
docker-compose logs --since 10m api
```

### Оптимизация производительности

### Улучшения в v1.1.0

| Компонент | Старая версия | Новая версия | Улучшение |
|-----------|---------------|--------------|-----------|
| Установка зависимостей | pip (5-10 мин) | uv (30-60 сек) | **10-20x быстрее** |
| Разбиение текста | Кастомный алгоритм | LangChain RecursiveCharacterTextSplitter | **Лучшее качество** |
| Размер Docker образа | ~8GB | ~6GB | **25% меньше** |
| Время сборки образа | 15-20 мин | 5-8 мин | **3x быстрее** |

#### Настройка параметров

```env
# Для быстрой обработки (меньше точности)
CHUNK_SIZE=300
TOP_K=2

# Для высокой точности (медленнее)
CHUNK_SIZE=700
TOP_K=5
CHUNK_OVERLAP=100
```

#### Мониторинг ресурсов

```bash
# Мониторинг Docker контейнера
docker stats --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.NetIO}}\t{{.BlockIO}}"

# Мониторинг GPU
watch -n 1 nvidia-smi

# Мониторинг дискового пространства
watch -n 5 'df -h | grep -E "(data|tmp)"'
```

## Разработка

### Локальная разработка

```bash
# Установка зависимостей с помощью uv
uv sync

# Запуск в режиме разработки
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Альтернативно: активация виртуального окружения
source .venv/bin/activate  # Linux/Mac
# или
.venv\Scripts\activate     # Windows

# Затем запуск
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Тестирование

```bash
# Запуск тестов с uv
uv run pytest tests/ -v

# Тестирование API
uv run python test_api.py

# Тестирование startup
uv run python test_startup.py

# Запуск тестов в активированном окружении
source .venv/bin/activate
python -m pytest tests/ -v
```

### Добавление новых функций

1. Создайте новый модуль в директории `app/`
2. Добавьте соответствующие тесты в `tests/`
3. Обновите документацию в README.md
4. Добавьте новые зависимости в `pyproject.toml`:
   ```bash
   # Добавление новой зависимости
   uv add package-name
   
   # Добавление dev зависимости
   uv add --dev package-name
   
   # Обновление зависимостей
   uv sync
   ```

## Лицензия

[Укажите лицензию проекта]

## Поддержка

Для получения поддержки:

1. Проверьте раздел [Troubleshooting](#troubleshooting)
2. Изучите логи системы
3. Создайте issue в репозитории с подробным описанием проблемы

## Changelog

### v1.1.0
- **Переход на uv** - Ускорение установки зависимостей в 10-100 раз
- **LangChain text splitting** - Улучшенное разбиение текста с учетом структуры документа
- **Оптимизированный Dockerfile** - Использование uv для быстрой сборки образов
- **Удаление неиспользуемых зависимостей** - Уменьшение размера образа и времени установки
- **Улучшенная документация** - Обновленные инструкции для новых инструментов

### v1.0.0
- Первый релиз системы
- Поддержка DOCX файлов
- RAG пайплайн с FAISS и Qwen модель
- REST API с асинхронной обработкой
- Docker контейнеризация
- Подробное логирование и мониторинг