#!/usr/bin/env bash
# Локальный llama-server (та же версия b13075, что в базовом образе) для тестов на Spark.
# Использование: scripts/serve_llama.sh MODEL.gguf [PORT] [THREADS] [CPUSET]
set -euo pipefail
MODEL="$1"; PORT="${2:-8081}"; THREADS="${3:-4}"; CPUSET="${4:-0-3}"
LLAMA_BIN="${LLAMA_BIN:-/home/alabala/hackathons/llama.cpp-b13075/build/bin/llama-server}"
exec taskset -c "$CPUSET" "$LLAMA_BIN" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
  -t "$THREADS" -c "${CTX:-4096}" ${LLAMA_EXTRA:-} --log-disable
