FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

ARG SILERO_TAG=v5.1.2
RUN mkdir -p /app/models && curl -fsSL -o /app/models/silero_vad.onnx \
      https://raw.githubusercontent.com/snakers4/silero-vad/${SILERO_TAG}/src/silero_vad/data/silero_vad.onnx

COPY orchestrator /app/orchestrator
WORKDIR /app
EXPOSE 8765
CMD ["python3", "-m", "orchestrator.main"]
