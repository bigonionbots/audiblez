# VibeTome web UI with CUDA support.
#   docker compose up -d --build      (see docker-compose.yml)
# CPU-only build: docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t vibetome .
# Without the Qwen3-TTS engine (saves ~10 GB): --build-arg QWEN=0
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    TORCH_HOME=/opt/torch \
    VIBETOME_DATA_DIR=/data \
    VIBETOME_HOST=0.0.0.0 \
    VIBETOME_PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg espeak-ng sox \
 && rm -rf /var/lib/apt/lists/*

# PyTorch wheels bundle the CUDA runtime; the host only needs the NVIDIA driver + container toolkit.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.9.1
ARG QWEN=1
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}" \
 && if [ "$QWEN" = "1" ]; then pip install "torchaudio==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"; fi

WORKDIR /app

# Install dependencies first with a stub package (and a stub README, which pyproject references)
# so code and doc edits don't invalidate this layer or the model downloads below.
# qwen-tts pins transformers 4.57.x, which Kokoro also works with.
COPY pyproject.toml ./
RUN mkdir vibetome && touch vibetome/__init__.py README.md \
 && if [ "$QWEN" = "1" ]; then pip install ".[web,qwen]"; else pip install ".[web]"; fi \
 && rm -rf vibetome

# spaCy models: the multilingual sentencizer VibeTome uses, and the English model misaki needs.
RUN python -m spacy download xx_ent_wiki_sm \
 && python -m spacy download en_core_web_sm

# Bake the Kokoro weights and voices into the image so the container works offline.
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('hexgrad/Kokoro-82M', allow_patterns=['config.json', 'kokoro-v1_0.pth', 'voices/*'])" \
 && chmod -R a+rwX /opt/hf

# Qwen3-TTS Base (cloning) and VoiceDesign (voices from descriptions), ~4.3 GB each, and the MMS
# word aligner for read-along timings (~1.2 GB).
ARG QWEN_BASE_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base
ARG QWEN_DESIGN_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
ENV VIBETOME_QWEN_BASE_MODEL=${QWEN_BASE_MODEL} \
    VIBETOME_QWEN_DESIGN_MODEL=${QWEN_DESIGN_MODEL}
RUN if [ "$QWEN" = "1" ]; then \
      python -c "from huggingface_hub import snapshot_download as d; d('${QWEN_BASE_MODEL}'); d('${QWEN_DESIGN_MODEL}')" \
   && python -c "import torchaudio; torchaudio.pipelines.MMS_FA.get_model(with_star=False)" \
   && chmod -R a+rwX /opt/hf /opt/torch; fi

COPY README.md ./
COPY vibetome ./vibetome
RUN pip install --no-deps . \
 && python -c "import vibetome.web.app, pathlib; assert (pathlib.Path(vibetome.web.app.STATIC_DIR) / 'index.html').exists()"

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/info', timeout=4)"
CMD ["vibetome-web"]
