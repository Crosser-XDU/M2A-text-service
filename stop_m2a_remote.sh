#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for pid_file in memory_api_server.pid text_embedding_server.pid; do
  if [[ -f "$pid_file" ]]; then
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if [[ -n "$pid" ]] && ps -p "$pid" >/dev/null 2>&1; then
      kill "$pid" 2>/dev/null || true
      echo "stopped $pid_file pid=$pid"
    fi
  fi
done
