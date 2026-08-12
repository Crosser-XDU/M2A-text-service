#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

stop_if_ours() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if [[ -n "$pid" ]] && ps -p "$pid" >/dev/null 2>&1; then
      kill "$pid" 2>/dev/null || true
      for _ in {1..20}; do
        ps -p "$pid" >/dev/null 2>&1 || break
        sleep 0.2
      done
    fi
  fi
}

stop_if_ours text_embedding_server.pid
stop_if_ours memory_api_server.pid

source .venv/bin/activate
export M2A_TEXT_EMBEDDING_CUDA_VISIBLE_DEVICES="${M2A_TEXT_EMBEDDING_CUDA_VISIBLE_DEVICES:-4}"
export M2A_TEXT_EMBEDDING_DEVICE="${M2A_TEXT_EMBEDDING_DEVICE:-cuda}"
export M2A_TEXT_EMBEDDING_BATCH_SIZE="${M2A_TEXT_EMBEDDING_BATCH_SIZE:-128}"
CUDA_VISIBLE_DEVICES="$M2A_TEXT_EMBEDDING_CUDA_VISIBLE_DEVICES" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 setsid python text_embedding_server.py \
  --model models/all-MiniLM-L6-v2 \
  --device "$M2A_TEXT_EMBEDDING_DEVICE" \
  --batch-size "$M2A_TEXT_EMBEDDING_BATCH_SIZE" \
  --host 127.0.0.1 \
  --port 8010 \
  > text_embedding_server.log 2>&1 < /dev/null & echo $! > text_embedding_server.pid

for _ in {1..30}; do
  curl -sS --max-time 2 http://127.0.0.1:8010/health >/dev/null 2>&1 && break
  sleep 1
done
curl -sS --max-time 5 http://127.0.0.1:8010/health
printf "\n"

setsid python memory_api_server.py \
  --backend m2a-text \
  --config config.text_only.toml \
  --m2a-update-mode agent \
  --host 0.0.0.0 \
  --port "${M2A_PORT:-8766}" \
  > memory_api_server.log 2>&1 < /dev/null & echo $! > memory_api_server.pid

for _ in {1..30}; do
  curl -sS --max-time 2 "http://127.0.0.1:${M2A_PORT:-8766}/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -sS --max-time 5 "http://127.0.0.1:${M2A_PORT:-8766}/health"
printf "\n"
