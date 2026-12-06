# Audiblez web UI with CUDA support.
#   docker compose up -d --build      (see docker-compose.yml)
# CPU-only build: docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t audiblez-web .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    AUDIBLEZ_DATA_DIR=/data \
    AUDIBLEZ_HOST=0.0.0.0 \
    AUDIBLEZ_PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg espeak-ng \
 && rm -rf /var/lib/apt/lists/*

# PyTorch wheels bundle the CUDA runtime; the host only needs the NVIDIA driver + container toolkit.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.9.1
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"

WORKDIR /app

# Install dependencies first with a stub package so code edits don't invalidate this layer.
COPY pyproject.toml README.md ./
RUN mkdir audiblez && touch audiblez/__init__.py \
 && pip install ".[web]" \
 && rm -rf audiblez

# spaCy models: the multilingual sentencizer audiblez uses, and the English model misaki needs.
RUN python -m spacy download xx_ent_wiki_sm \
 && python -m spacy download en_core_web_sm

# Bake the Kokoro weights and voices into the image so the container works offline.
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('hexgrad/Kokoro-82M', allow_patterns=['config.json', 'kokoro-v1_0.pth', 'voices/*'])" \
 && chmod -R a+rwX /opt/hf

COPY audiblez ./audiblez
RUN pip install --no-deps . \
 && python -c "import audiblez.web.app, pathlib; assert (pathlib.Path(audiblez.web.app.STATIC_DIR) / 'index.html').exists()"

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/info', timeout=4)"
CMD ["audiblez-web"]
