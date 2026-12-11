FROM python:3.12-slim

LABEL maintainer="Saif Alam <https://github.com/Saif7033>"
LABEL description="YouTube Comment Sentiment Analysis FastAPI Backend"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

# Install runtime dependencies (libgomp1 for LightGBM)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY fast_api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Pre-download NLTK corpora to a shared location accessible by non-root users
RUN mkdir -p "${NLTK_DATA}" \
    && python -m nltk.downloader -d "${NLTK_DATA}" stopwords wordnet omw-1.4

# Copy application code and optional local model/vectorizer artifacts if present
COPY fast_api/ /app/
COPY fast_api/requirements.txt *.pkl /app/

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5000"]
