#!/usr/bin/env bash
# Проверка финального образа БЕЗ СЕТИ (--network none) и того, что в нём работает дообученная модель.
#
#   scripts/verify_offline.sh [IMAGE] [EXPECTED_SHA256]
#
# По умолчанию: IMAGE=ai-tutor:final-arm64, EXPECTED_SHA256 — из runs/ai-tutor-final/model.gguf.sha256
# (Output Kaggle-ноутбука ai-tutor-final). Результаты: experiments/offline_check/ (BENCH_REPORT.md здесь не
# трогается). Официальный бенч запускается ИЗНУТРИ контейнера: у контейнера нет ни одного сетевого
# интерфейса, кроме loopback, поэтому к нему нельзя обратиться и снаружи.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE="${1:-ai-tutor:final-arm64}"
if [ -n "${2:-}" ]; then EXPECTED="$2"
elif [ -f runs/ai-tutor-final/model.gguf.sha256 ]; then EXPECTED="$(cut -d' ' -f1 runs/ai-tutor-final/model.gguf.sha256)"
else EXPECTED="$(cut -d' ' -f1 models/model.gguf.sha256)"; fi
NAME="${NAME:-tutor-offline-check}"
OUT="${OUT:-experiments/offline_check}"
mkdir -p "$OUT"
LOG="$OUT/checks.log"
: > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }
fail() { say "FAIL: $*"; docker rm -f "$NAME" >/dev/null 2>&1 || true; exit 1; }

say "# Офлайн-проверка $(date '+%Y-%m-%d %H:%M:%S %z')"
say "image: $IMAGE ($(docker image inspect -f '{{.Id}}' "$IMAGE"))"
say "expected model sha256 (Kaggle ai-tutor-final): $EXPECTED"

docker rm -f "$NAME" >/dev/null 2>&1 || true
# Те же лимиты, что у жюри: 4 CPU, 8 ГБ, read-only, без сети. Репозиторий монтируется только для чтения —
# из него внутрь копируются код бенча и data/check.csv (в образе их нет).
docker run -d --name "$NAME" --network none --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g \
  --read-only --tmpfs /tmp:size=512m -v "$PWD:/audit-src:ro" "$IMAGE" >/dev/null
t0=$(date +%s.%N)
for _ in $(seq 1 240); do
  docker exec "$NAME" curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  sleep 0.5
done
docker exec "$NAME" curl -sf http://127.0.0.1:8000/health >/dev/null || fail "service not ready"
say "service ready in $(echo "$(date +%s.%N) - $t0" | bc) s"

# 1. Сеть отключена
mode=$(docker inspect -f '{{.HostConfig.NetworkMode}}' "$NAME")
[ "$mode" = none ] || fail "network mode $mode"
ifaces=$(docker exec "$NAME" ls /sys/class/net | tr '\n' ' ')
say "network mode: $mode; interfaces in container: $ifaces"
[ "$(echo $ifaces)" = lo ] || fail "unexpected interfaces: $ifaces"
docker exec -i "$NAME" python3 - <<'EOF' 2>&1 | tee -a "$LOG"
import socket
ok = True
for host, port in [("1.1.1.1", 443), ("8.8.8.8", 53)]:
    try:
        socket.create_connection((host, port), timeout=3).close()
        print(f"FAIL: outbound connection to {host}:{port} succeeded"); ok = False
    except OSError as e:
        print(f"outbound {host}:{port} blocked: {e.__class__.__name__}: {e}")
for name in ["huggingface.co", "api.openai.com", "github.com"]:
    try:
        socket.getaddrinfo(name, 443)
        print(f"FAIL: DNS resolved {name}"); ok = False
    except OSError as e:
        print(f"DNS {name} blocked: {e}")
print("network checks:", "OK" if ok else "FAILED")
EOF
true
grep -q "^network checks: OK" "$LOG" || fail "network checks did not run or failed"

# 2. Работает именно дообученная модель
say "entrypoint log: $(docker logs "$NAME" 2>&1 | grep -E 'Модель|базов' | tr '\n' ' ')"
docker logs "$NAME" 2>&1 | grep -q "Модель: /srv/tutor/models/model.gguf" || fail "model path in log"
if docker logs "$NAME" 2>&1 | grep -q "базовую модель"; then fail "fell back to base model"; fi
inside=$(docker exec "$NAME" sha256sum /srv/tutor/models/model.gguf | cut -d' ' -f1)
base=$(docker exec "$NAME" sh -c 'sha256sum /opt/models/base.gguf 2>/dev/null | cut -d" " -f1')
say "sha256 /srv/tutor/models/model.gguf in container: $inside"
say "sha256 /opt/models/base.gguf (base model of base image): ${base:-absent}"
[ "$inside" = "$EXPECTED" ] || fail "model sha256 differs from Kaggle output"
[ "$inside" != "$base" ] || fail "model equals the base model"
served=$(docker exec "$NAME" python3 -c "import json,urllib.request;print(json.load(urllib.request.urlopen('http://127.0.0.1:8081/props'))['model_path'])")
say "llama-server /props model_path: $served"
[ "$served" = /srv/tutor/models/model.gguf ] || fail "llama-server serves $served"
say "llama-server processes: $(docker exec "$NAME" sh -c 'ps -eo args 2>/dev/null | grep -c "[l]lama-server"' || echo '?')"

# 3. Официальный бенч на полном check.csv изнутри контейнера
docker exec "$NAME" sh -c '
  set -e; rm -rf /tmp/audit; mkdir -p /tmp/audit/data /tmp/audit/models
  cp -r /audit-src/app /audit-src/bench /audit-src/prompts /tmp/audit/
  cp /audit-src/data/check.csv /tmp/audit/data/
  ln -s /srv/tutor/models/model.gguf /tmp/audit/models/model.gguf
  cd /tmp/audit && python3 -m bench.run_bench --url http://127.0.0.1:8000 --csv data/check.csv \
    --examples 0 --out /tmp/audit/offline_bench.json' > "$OUT/bench_stdout.log" 2>&1 || fail "bench failed, see $OUT/bench_stdout.log"
tail -8 "$OUT/bench_stdout.log" | tee -a "$LOG"
docker exec "$NAME" cat /tmp/audit/BENCH_REPORT.md > "$OUT/BENCH_REPORT_offline.md"   # docker cp не видит tmpfs
docker exec "$NAME" cat /tmp/audit/offline_bench.json > "$OUT/offline_bench.json"
say "container memory: $(docker stats --no-stream "$NAME" --format '{{.MemUsage}}')"
docker rm -f "$NAME" >/dev/null
say "OK: сеть отключена, работает дообученная модель $EXPECTED; отчёт — $OUT/BENCH_REPORT_offline.md"
