#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
# Работает с --read-only (пишется только /tmp), без сети, в 4 CPU / 8 ГБ.
#
# Готовность (AT-07): сервис стартует только после того, как llama-server загрузил именно
# MODEL_PATH; иначе контейнер завершается с ошибкой, а не отвечает шаблоном.
set -euo pipefail

BASE_FALLBACK=0
if [ ! -f "${MODEL_PATH}" ]; then
  # переход на базовую модель шаблона — только по явному разрешению (для отладки каркаса)
  if [ "${ALLOW_BASE_FALLBACK:-0}" = "1" ] && [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — ALLOW_BASE_FALLBACK=1, запускаю базовую модель (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
    BASE_FALLBACK=1
  else
    echo "ОШИБКА: нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

# контрольная сумма дообученной модели из model.gguf.sha256 (≈1–2 с на 630 МБ). Нет файла — ошибка, а не
# пропуск проверки; отключить можно только явно: VERIFY_MODEL_SHA=0.
if [ "${VERIFY_MODEL_SHA:-1}" = "1" ] && [ "${BASE_FALLBACK}" = "0" ]; then
  if [ ! -f "${MODEL_PATH}.sha256" ]; then
    echo "ОШИБКА: нет ${MODEL_PATH}.sha256 — нечем проверить модель (VERIFY_MODEL_SHA=0 отключает проверку)" >&2
    exit 1
  fi
  expected="$(cut -d' ' -f1 "${MODEL_PATH}.sha256")"
  actual="$(sha256sum "${MODEL_PATH}" | cut -d' ' -f1)"
  if [ "${expected}" != "${actual}" ]; then
    echo "ОШИБКА: SHA-256 ${MODEL_PATH} = ${actual}, ожидалось ${expected}" >&2
    exit 1
  fi
  echo "SHA-256 модели подтверждён: ${actual}" >&2
fi
echo "Модель: ${MODEL_PATH}" >&2
export MODEL_PATH

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# -np 1: один слот, весь контекст одному запросу; -c 2048 хватает с запасом (промпт ~400 токенов,
# ответ ≤ MAX_NEW_TOKENS); -t/-tb: потоки генерации и обработки промпта = выделенные ядра.
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -tb "${LLAMA_THREADS}" -c "${LLAMA_CTX:-2048}" -np 1 \
  ${LLAMA_EXTRA_ARGS:-} --log-disable &
LLAMA_PID=$!

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд): срок по часам, каждый curl — не дольше 2 с
ready=0
deadline=55  # SECONDS считается от старта контейнера, включая проверку SHA
while [ "${SECONDS}" -lt "${deadline}" ]; do
  if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
    echo "ОШИБКА: llama-server завершился при загрузке ${MODEL_PATH}" >&2
    exit 1
  fi
  if curl -sf --max-time 2 http://127.0.0.1:8081/health >/dev/null; then ready=1; break; fi
  sleep 0.5
done
if [ "${ready}" != "1" ]; then
  echo "ОШИБКА: llama-server не загрузил модель за 55 с от старта контейнера" >&2
  kill "${LLAMA_PID}" 2>/dev/null || true
  exit 1
fi
loaded="$(curl -sf --max-time 5 http://127.0.0.1:8081/props | python3 -c 'import json,sys; print(json.load(sys.stdin).get("model_path",""))')"
if [ "${loaded}" != "${MODEL_PATH}" ]; then
  echo "ОШИБКА: llama-server загрузил «${loaded}», ожидалась ${MODEL_PATH}" >&2
  exit 1
fi

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000 --log-level warning
