FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "from pathlib import Path; from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2; ef = ONNXMiniLM_L6_V2(); ef._download_model_if_not_exists(); (Path(ef.DOWNLOAD_PATH) / ef.ARCHIVE_FILENAME).unlink(missing_ok=True)"

COPY backend ./backend
COPY frontend ./frontend
COPY sample_data ./sample_data
COPY pytest.ini .
COPY .env.example .

RUN mkdir -p /app/data/uploads /app/data/chroma

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 25"]
