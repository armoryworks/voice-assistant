#!/usr/bin/env bash
# Flip the GPU host between the voice stack and a larger batch model.
#   mode.sh voice   -> Ollama NUM_PARALLEL=2, load the voice LLM, start kokoro + orchestrator
#   mode.sh batch   -> stop kokoro + orchestrator, Ollama NUM_PARALLEL=4, load the batch model
#   mode.sh status  -> what is loaded and what is running
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
DROPIN=/etc/systemd/system/ollama.service.d/override.conf
OLLAMA=http://127.0.0.1:11434
BATCH_MODEL="${BATCH_MODEL:-qwen2.5:14b-instruct}"
VOICE_MODEL="$(grep -E '^LLM_MODEL=' "$REPO/.env" 2>/dev/null | cut -d= -f2 || true)"
VOICE_MODEL="${VOICE_MODEL:-qwen3:8b}"

apply_ollama() {
  if ! sudo cmp -s "$1" "$DROPIN"; then
    sudo install -m 0644 "$1" "$DROPIN"
    sudo systemctl daemon-reload
    sudo systemctl restart ollama
    until curl -fs "$OLLAMA/api/version" >/dev/null; do sleep 0.5; done
  fi
}

unload_all() {
  curl -s "$OLLAMA/api/ps" | python3 -c '
import json,sys,urllib.request
for m in json.load(sys.stdin).get("models", []):
    body=json.dumps({"model": m["model"], "keep_alive": 0}).encode()
    urllib.request.urlopen(urllib.request.Request("'"$OLLAMA"'/api/generate", body, {"Content-Type": "application/json"})).read()
    print("unloaded", m["model"])'
}

load() {
  curl -s "$OLLAMA/api/generate" -d "{\"model\":\"$1\",\"keep_alive\":\"24h\",\"prompt\":\"\"}" >/dev/null
  echo "loaded $1"
}

case "${1:-status}" in
  voice)
    apply_ollama "$HERE/ollama/voice.conf"
    unload_all
    load "$VOICE_MODEL"
    (cd "$REPO" && docker compose up -d)
    echo "voice mode: $VOICE_MODEL + kokoro + orchestrator"
    ;;
  batch)
    (cd "$REPO" && docker compose stop orchestrator kokoro)
    apply_ollama "$HERE/ollama/batch.conf"
    unload_all
    load "$BATCH_MODEL"
    echo "batch mode: $BATCH_MODEL, voice stack stopped"
    ;;
  status)
    echo "--- ollama"; curl -s "$OLLAMA/api/ps" | python3 -c 'import json,sys; [print(" ", m["model"], round(m["size_vram"]/2**30,1), "GiB") for m in json.load(sys.stdin).get("models", [])] or print("  (nothing loaded)")'
    echo "--- containers"; docker ps --filter name=voice- --format '  {{.Names}}\t{{.Status}}'
    echo "--- gpu"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    ;;
  *) echo "usage: $0 voice|batch|status" >&2; exit 2 ;;
esac
