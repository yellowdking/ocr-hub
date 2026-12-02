FROM python:3.12-slim-bookworm

COPY --from=docker.io/astral/uv:latest /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libglib2.0-0 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin ocrhub \
    && install -d -o ocrhub -g ocrhub /app /opt/ocr-hub/models /opt/ocr-hub/builtin_models /data/models

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=0 \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    OCR_HOST=0.0.0.0 \
    OCR_PORT=18620 \
    OCR_MODEL_DIR=/opt/ocr-hub/models \
    OCR_BUILTIN_MODEL_DIR=/opt/ocr-hub/builtin_models

COPY --chown=ocrhub:ocrhub pyproject.toml README.md LICENSE ./
COPY --chown=ocrhub:ocrhub src ./src

USER ocrhub

RUN uv venv --python /usr/local/bin/python3 /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache . \
    && OCR_MODEL_DIR=/opt/ocr-hub/builtin_models ocr-hub preload --model all \
    && rm -rf /home/ocrhub/.cache

EXPOSE 18620

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('OCR_PORT', '18620'); urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/health', timeout=3).read()"]

CMD ["ocr-hub", "serve", "--host", "0.0.0.0", "--port", "18620"]
