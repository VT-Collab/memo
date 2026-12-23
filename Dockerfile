# MEMO (IROS 2026): headless PyBullet replication.
#
# Build the default image (no language model) and run the offline checks:
#   docker build --target demo -t osrr/vt-collab__memo:demo .
#   docker run --rm --network none osrr/vt-collab__memo:demo
#
# Optional: closed loop with a local open-weight model that stands in for the
# paid Gemini API (see docker/run_llm.sh for the three steps):
#   docker build --target llm -t osrr/vt-collab__memo:llm .
FROM python:3.10-slim-bookworm AS demo

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential tk libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --retries 10 --timeout 60 \
      torch==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.txt /tmp/requirements.txt
RUN MAKEFLAGS=-j2 pip install --no-cache-dir --retries 10 --timeout 60 -r /tmp/requirements.txt

WORKDIR /memo
# Meshes used by the scenes but not shipped in this repository.
COPY config/scene config/scene
COPY docker/fetch_ycb.py /tmp/fetch_ycb.py
RUN python /tmp/fetch_ycb.py config/scene/user_study src/objects/ycb_objects/ycb_assets

# Sentence encoder named in src/llm/rag.py, baked in so that runs need no network.
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('all-MiniLM-L6-v2')"

COPY . /memo
RUN useradd -m memo && mkdir -p /memo/logs /memo/videos /memo/data /out \
 && chown -R memo /memo/logs /memo/videos /memo/data /out /opt/hf
ENV HF_HUB_OFFLINE=1 PYNPUT_BACKEND=dummy PYTHONUNBUFFERED=1 \
    PYTHONPATH=/memo:/memo/docker MEMO_OUT=/out OMP_NUM_THREADS=2
USER memo
CMD ["python", "docker/check_offline.py"]

FROM ollama/ollama:0.13.5 AS ollama

FROM demo AS llm
USER root
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
USER memo
CMD ["bash", "docker/run_llm.sh"]
