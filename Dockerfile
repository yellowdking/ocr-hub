FROM python:3.12-slim-bookworm

COPY --from=docker.io/astral/uv:0.13.12 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libglib2.0-0 \
    libxcb1 \
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && chmod 1777 /tmp \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin ocrhub \
    && install -d -o ocrhub -g ocrhub /app /opt/ocr-hub/models /opt/ocr-hub/builtin_models

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    OMP_NUM_THREADS=1 \
    OMP_WAIT_POLICY=PASSIVE \
    OPENBLAS_NUM_THREADS=1 \
    OPENCV_FOR_THREADS_NUM=1 \
    OCR_INTRA_THREADS=2 \
    TMPDIR=/tmp \
    OCR_HOST=0.0.0.0 \
    OCR_PORT=18620 \
    OCR_MODEL_DIR=/opt/ocr-hub/models \
    OCR_BUILTIN_MODEL_DIR=/opt/ocr-hub/builtin_models

COPY --chown=ocrhub:ocrhub pyproject.toml uv.lock ./

USER ocrhub

RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=ocrhub:ocrhub README.md LICENSE ./
COPY --chown=ocrhub:ocrhub src ./src

RUN uv sync --frozen --no-dev --no-editable \
    && OCR_MODEL_DIR=/opt/ocr-hub/builtin_models ocr-hub preload --model all \
    && rm -rf /home/ocrhub/.cache /tmp/.ses /tmp/*

EXPOSE 18620

HEALTHCHECK --interval=60s --timeout=8s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('OCR_PORT', '18620'); urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/health', timeout=5).read()"]

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["ocr-hub", "serve"]
