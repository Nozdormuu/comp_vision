FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    MPLBACKEND=Agg \
    PYTHONPATH=/app/work/src:/app/starter

# System libraries: OpenCV (cv2) needs libgl/libglib, torch needs libgomp,
# matplotlib needs a font, and the dataset download uses SSL certificates.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        ca-certificates \
        fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only torch/torchvision from the official CPU index first, so that
# transformers/torchvision see a consistent, mutually compatible pair.
COPY requirements-docker.txt ./requirements-docker.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch \
        torchvision \
    && pip install -r requirements-docker.txt

# Verify that the heavy imports actually resolve before copying the rest, so a
# broken image fails fast at build time instead of at run time.
RUN python -c "import numpy, PIL, sklearn, cv2, torch, torchvision, transformers, matplotlib; print('imports OK')"

# Project sources and small artifacts needed to reproduce the results.
COPY reproduce.py ./
COPY starter ./starter
COPY work/src ./work/src
COPY work/tests ./work/tests
COPY work/configs ./work/configs
COPY work/manifests ./work/manifests
COPY work/reports ./work/reports
COPY work/results ./work/results

# Directories that are written at run time (dataset, weights cache, outputs).
RUN mkdir -p work/data work/checkpoints work/results/figures \
    .cache/huggingface .cache/torch

CMD ["python", "reproduce.py"]
