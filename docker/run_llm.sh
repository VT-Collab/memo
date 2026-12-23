#!/usr/bin/env bash
# Closed loop with a local model as a stand-in for Gemini. Steps:
#  1. docker build --target llm -t osrr/vt-collab__memo:llm .
#  2. mkdir -p models out && chmod 777 out
#     docker run --rm -d --name memo_pull -v "$PWD/models:/root/.ollama" ollama/ollama:0.13.5
#     docker exec memo_pull ollama pull qwen3:8b   # 5.2 GB, Apache 2.0
#     docker stop memo_pull
#  3. docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
#       -v "$PWD/models:/models:ro" -v "$PWD/out:/out" osrr/vt-collab__memo:llm
# The generated programs run inside this container, which has no network.
set -u
export OLLAMA_MODELS="${OLLAMA_MODELS:-/models/models}" OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-16384}"
export OLLAMA_KEEP_ALIVE=-1 OLLAMA_NOPRUNE=1
cd /memo || exit 1
ollama serve > "$MEMO_OUT/ollama.log" 2>&1 &
server=$!
trap 'kill $server' EXIT
for _ in $(seq 60); do
  ollama list > /dev/null 2>&1 && break
  sleep 1
done
for step in ${MEMO_STEPS:-collect prune evaluate}; do
  python docker/closed_loop.py "$step" 2>&1 | tee "$MEMO_OUT/step_$step.log"
done
