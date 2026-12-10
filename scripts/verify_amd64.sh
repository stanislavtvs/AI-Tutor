#!/usr/bin/env bash
# Проверка ОФИЦИАЛЬНОГО amd64-образа на отдельном x86-64 компьютере (AT-02). Инструкция — docs/AMD64_VERIFICATION.md.
#
#   scripts/verify_amd64.sh [MODEL_URL]
#
# 1) проверяет, что models/model.gguf — дообученная модель (SHA-256 из models/model.gguf.sha256);
#    если файла нет и задан MODEL_URL (ссылка на ассет релиза), скачивает его;
# 2) собирает образ FROM официального ghcr.io/pavlentiyys/ai-hackathon-base:latest (linux/amd64);
# 3) проверяет размер образа (≤ 10 ГБ) и архитектуру;
# 4) запускает официальную команду жюри во внутренней сети без выхода в интернет (как evalnet) и
#    обращается к сервису из второго контейнера той же сети;
# 5) запускает scripts/verify_offline.sh: --network none, SHA модели в контейнере, /props, полный бенч.
# Результаты: experiments/amd64_check/. BENCH_REPORT.md в корне не меняется.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=experiments/amd64_check
mkdir -p "$OUT"
LOG="$OUT/amd64.log"; : > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }
fail() { say "FAIL: $*"; docker rm -f tutor-amd64-eval tutor-amd64-client >/dev/null 2>&1 || true
         docker network rm tutor-evalnet >/dev/null 2>&1 || true; exit 1; }

say "# amd64-проверка $(date '+%Y-%m-%d %H:%M:%S %z'), коммит $(git rev-parse HEAD)"
[ "$(uname -m)" = x86_64 ] || fail "нужен x86-64 компьютер, а это $(uname -m)"
say "host: $(uname -srm); CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs); docker $(docker version -f '{{.Server.Version}}')"

EXPECTED="$(cut -d' ' -f1 models/model.gguf.sha256)"
if [ ! -f models/model.gguf ] && [ -n "${1:-}" ]; then
  say "скачиваю модель: $1"
  curl -fL --retry 3 -o models/model.gguf "$1"
fi
[ -f models/model.gguf ] || fail "нет models/model.gguf (передайте ссылку на ассет релиза первым аргументом)"
ACTUAL="$(sha256sum models/model.gguf | cut -d' ' -f1)"
say "models/model.gguf sha256: $ACTUAL (ожидается $EXPECTED)"
[ "$ACTUAL" = "$EXPECTED" ] || fail "SHA-256 модели не совпадает с models/model.gguf.sha256"

IMAGE=ai-tutor:amd64-verify
docker pull --platform linux/amd64 ghcr.io/pavlentiyys/ai-hackathon-base:latest | tail -1 | tee -a "$LOG"
say "base digest: $(docker image inspect -f '{{index .RepoDigests 0}}' ghcr.io/pavlentiyys/ai-hackathon-base:latest)"
docker build --platform linux/amd64 -t "$IMAGE" . > "$OUT/build.log" 2>&1 || fail "сборка не удалась, см. $OUT/build.log"
arch=$(docker image inspect -f '{{.Architecture}}' "$IMAGE")
size=$(docker image inspect -f '{{.Size}}' "$IMAGE")
say "image $IMAGE: $(docker image inspect -f '{{.Id}}' "$IMAGE"), arch $arch, size $((size / 1000000)) MB"
[ "$arch" = amd64 ] || fail "архитектура образа $arch"
[ "$size" -le 10000000000 ] || fail "образ больше 10 ГБ"

# Официальная команда жюри (docs/TZ.md): внутренняя сеть без выхода наружу + лимиты 4 CPU / 8 ГБ / read-only
docker network rm tutor-evalnet >/dev/null 2>&1 || true
docker network create --internal tutor-evalnet >/dev/null
docker rm -f tutor-amd64-eval >/dev/null 2>&1 || true
t0=$(date +%s.%N)
docker run -d --rm --name tutor-amd64-eval --network=tutor-evalnet \
  --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g \
  --read-only --tmpfs /tmp:size=512m "$IMAGE" >/dev/null
# срок по часам от запуска контейнера, а не по числу попыток; каждый curl ограничен 2 с
ready=0
while [ "$(echo "$(date +%s.%N) - $t0 < 60" | bc)" = 1 ]; do
  if docker run --rm --network=tutor-evalnet --entrypoint curl "$IMAGE" -sf --max-time 2 \
      http://tutor-amd64-eval:8000/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 0.5
done
[ "$ready" = 1 ] || { docker logs tutor-amd64-eval >> "$LOG" 2>&1; fail "сервис не готов за 60 с"; }
say "ready in $(echo "$(date +%s.%N) - $t0" | bc) s (лимит 60 с)"
say "entrypoint: $(docker logs tutor-amd64-eval 2>&1 | tr '\n' ' ')"
resp=$(docker run --rm --network=tutor-evalnet --entrypoint curl "$IMAGE" -s -m 30 \
  -H 'Content-Type: application/json' http://tutor-amd64-eval:8000/tutor \
  -d '{"id":"x","subject":"math","language":"ru","task":"Найдите 15% от 80.","correct_answer":"12","student_answer":"5,33"}')
say "POST /tutor из второго контейнера сети: $resp"
echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert set(d)=={"diagnosis","hint_steps","check_question"}' \
  || fail "ответ /tutor не в формате"
docker rm -f tutor-amd64-eval >/dev/null 2>&1 || true
docker network rm tutor-evalnet >/dev/null

# Полная офлайн-проверка с бенчем на data/check.csv
OUT="$OUT" NAME=tutor-amd64-offline scripts/verify_offline.sh "$IMAGE" "$EXPECTED" | tee -a "$LOG"
say "OK: официальный amd64-образ собран и проверен; см. $OUT/"
