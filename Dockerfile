FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt ./requirements-docker.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision \
    && pip install --no-cache-dir -r requirements-docker.txt

COPY reproduce.py ./
COPY starter ./starter
COPY work/src ./work/src
COPY work/tests ./work/tests
COPY work/configs ./work/configs
COPY work/manifests ./work/manifests
COPY work/reports ./work/reports
COPY work/results ./work/results

RUN mkdir -p work/data work/checkpoints work/results/figures \
    .cache/huggingface .cache/torch

CMD ["python", "reproduce.py"]
