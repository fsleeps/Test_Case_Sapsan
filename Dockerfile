# Use a more basic approach - try python:3.11 instead of slim
FROM python:3.11

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Set working directory
WORKDIR /app

# Install uv using pip instead of curl
RUN pip install uv

# Copy pyproject.toml, README.md and uv.lock (if exists)
COPY pyproject.toml ./
COPY README.md ./
COPY uv.lock* ./

# Install Python dependencies using uv
RUN uv sync --frozen --no-dev

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/files data/faiss data/db

# Expose API port
EXPOSE 8000

# Run the application
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
