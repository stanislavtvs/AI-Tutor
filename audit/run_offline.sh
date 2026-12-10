#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name="ai-tutor-independent-audit-$$"
start=$SECONDS
docker run -d --name "$name" --network none --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:size=512m -v "$PWD:/audit-src:ro" ai-tutor:final-arm64
trap 'docker stop "$name" >/dev/null' EXIT
for ((i=0;i<120;i++)); do
  if docker exec "$name" curl -fsS http://127.0.0.1:8000/health 2>/dev/null; then break; fi
  sleep .5
done
echo "ready_seconds=$((SECONDS-start))"
docker inspect -f '{{.HostConfig.NetworkMode}} {{.HostConfig.CpusetCpus}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}} {{.HostConfig.ReadonlyRootfs}}' "$name"
docker logs "$name"
docker exec "$name" sha256sum /srv/tutor/models/model.gguf /opt/models/base.gguf
docker exec "$name" sha256sum app/server.py app/tutor.py app/guard.py app/leak.py prompts/system.txt
sha256sum app/server.py app/tutor.py app/guard.py app/leak.py prompts/system.txt
docker exec "$name" find /opt /srv -iname '*.gguf'
docker exec "$name" curl -fsS http://127.0.0.1:8081/props > audit/llama-props.json
docker exec "$name" python3 /audit-src/audit/probe.py > audit/independent-results.jsonl
docker exec "$name" sh -ec '
  mkdir -p /tmp/audit/data /tmp/audit/models
  cp -r /audit-src/app /audit-src/bench /audit-src/prompts /tmp/audit/
  cp /audit-src/data/check.csv /tmp/audit/data/
  ln -s /srv/tutor/models/model.gguf /tmp/audit/models/model.gguf
  cd /tmp/audit
  python3 -m bench.run_bench --url http://127.0.0.1:8000 --csv data/check.csv --examples 0 --out offline.json
' > audit/bench_stdout.log 2>&1
docker exec "$name" cat /tmp/audit/offline.json > audit/offline-bench.json
docker exec "$name" cat /tmp/audit/BENCH_REPORT.md > audit/BENCH_REPORT_replay.md
docker stats --no-stream "$name"
docker exec "$name" sh -c 'cat /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.events'
