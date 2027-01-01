# Backend image for RAG from Scratch (FastAPI + uvicorn).
# Build/run (from the repository root):
#   docker build -t rag-from-scratch-backend ./backend
#   docker run --rm -p 8000:8000 rag-from-scratch-backend
# Then: curl http://localhost:8000/health
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first so this layer is cached unless requirements change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

# Shell form so hosts that inject $PORT (e.g. Render) work; defaults to 8000.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
