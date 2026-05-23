# syntax=docker/dockerfile:1

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
ENV PYTHONPATH=/app:/app/backend

# Runtime libs only — wheels are prebuilt; skip build-essential (~400MB) unless a pip build fails.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-docker.txt /app/backend/requirements-docker.txt

# 1) CPU-only PyTorch from PyTorch index: much smaller/faster than default PyPI CUDA-ish wheels.
# 2) BuildKit cache: rebuilds reuse ~/.cache/pip instead of re-downloading everything.
# 3) ultralytics pulls opencv-python (GUI); replace with headless. Avoid
#    `&& ... || true && pip install` — in /bin/sh the final pip install can be skipped.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eux; \
    pip install -r /app/backend/requirements-docker.txt; \
    pip uninstall -y opencv-python opencv-python-headless || true; \
    pip install "opencv-python-headless==4.10.0.84"; \
    python -c "import cv2; print('cv2', cv2.__version__)"

COPY backend /app/backend
COPY cv_processing /app/cv_processing

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
