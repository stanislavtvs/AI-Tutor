#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
# Работает с --read-only (пишется только /tmp), без сети, в 4 CPU / 8 ГБ.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi
echo "Модель: ${MODEL_PATH}" >&2

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# -np 1: один слот, весь контекст одному запросу; -c 2048 хватает с запасом (промпт ~400 токенов,
# ответ ≤ MAX_NEW_TOKENS); -t/-tb: потоки генерации и обработки промпта = выделенные ядра.
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -tb "${LLAMA_THREADS}" -c "${LLAMA_CTX:-2048}" -np 1 \
  ${LLAMA_EXTRA_ARGS:-} --log-disable &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 0.5
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000 --log-level warning
