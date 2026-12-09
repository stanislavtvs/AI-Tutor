"""Скачивает результат запуска Kaggle и оценивает все GGUF локально (параллельно, по 4 ядра на сервер).

python scripts/eval_kaggle_run.py --kernel ai-tutor-exp13 [--splits val_iid val_topic val_synth check] [--quants Q8_0 Q4_K_M]

Результаты: experiments/<run>/<quant>/<split>.json + experiments/summary.json (накопительно) + EXPERIMENTS_TABLE.md.
Повторный запуск пропускает готовые оценки.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
RUNS = ROOT / "runs"
EXP = ROOT / "experiments"
SPLIT_FILES = {"val_iid": "data/sft/val_iid.jsonl", "val_topic": "data/sft/val_topic.jsonl",
               "val_synth": "data/sft/val_synth.jsonl", "check": "data/check.csv"}
CPUSETS = ["0-3", "4-7", "8-11", "12-15"]


def download(kernel: str) -> Path:
    dst = RUNS / kernel
    if not (dst / "results.json").exists():
        dst.mkdir(parents=True, exist_ok=True)
        for attempt in range(12):   # Kaggle API отвечает 429 при частых запросах
            r = subprocess.run([KAGGLE, "kernels", "output", f"kirichenkostanislav/{kernel}", "-p", str(dst), "-o", "-q"],
                               capture_output=True, text=True)
            if (dst / "results.json").exists():
                break
            print(f"download attempt {attempt}: {(r.stdout + r.stderr)[-300:]}", flush=True)
            time.sleep(300)
        else:
            raise RuntimeError(f"cannot download output of {kernel}")
    return dst


def wait_health(port: int, timeout: float = 120) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise RuntimeError(f"llama-server on {port} did not start")


def eval_gguf(job) -> dict:
    gguf, run, quant, splits, slot = job
    port = int(os.environ.get("EVAL_PORT_BASE", "8100")) + slot
    outdir = EXP / run / quant
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in splits if not (outdir / f"{s}.json").exists()]
    if not todo:
        return {"run": run, "quant": quant, "skipped": True}
    log = (ROOT / "logs" / f"llama_{run}_{quant}.log").open("a")
    srv = subprocess.Popen([str(ROOT / "scripts" / "serve_llama.sh"), str(gguf), str(port), "4", CPUSETS[slot]],
                           stdout=log, stderr=subprocess.STDOUT, env={"CTX": "2048", "LLAMA_EXTRA": "-np 1",
                                                                       "PATH": "/usr/bin:/bin"})
    try:
        load_s = wait_health(port)
        props = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=5).read())
        served = props.get("model_path", "")
        if Path(served).resolve() != Path(gguf).resolve():   # порт занят чужим сервером — оценка была бы не той модели
            raise RuntimeError(f"port {port} serves {served}, expected {gguf}")
        (outdir / "load_s.txt").write_text(f"{load_s:.2f}\n")
        for s in todo:
            subprocess.run([PY, str(ROOT / "scripts" / "eval_local.py"), "--data", str(ROOT / SPLIT_FILES[s]),
                            "--url", f"http://127.0.0.1:{port}", "--out", str(outdir / f"{s}.json")],
                           check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    finally:
        srv.terminate()
        srv.wait()
    return {"run": run, "quant": quant, "done": todo}


def table() -> None:
    rows = []
    for f in sorted(EXP.glob("*/*/*.json")):
        try:
            s = json.loads(f.read_text())["summary"]
        except Exception:  # noqa: BLE001
            continue
        run, quant, split = f.parts[-3], f.parts[-2], f.stem
        size = ""
        g = next((RUNS.glob(f"*/runs/{run}/gguf/model-{quant.lower()}.gguf")), None)
        if g:
            size = f"{g.stat().st_size / 2**20:.0f}"
        rows.append((run, quant, split, s, size))
    lines = ["| run | quant | split | n | JSON | raw JSON | leak (off.) | strict leak raw | lang | chrF diag | chrF hints | chrF check | lat avg | p95 | tok/s med | MB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run, quant, split, s, size in rows:
        lines.append(f"| {run} | {quant} | {split} | {s['n']} | {s['json_ok']:.3f} | {s['raw_json_ok']:.3f} | {s['leak']:.3f} | "
                     f"{s['strict_leak_raw']:.3f} | {s['lang_ok']:.3f} | {s['chrf_diag'] or 0:.1f} | {s['chrf_hints'] or 0:.1f} | "
                     f"{s['chrf_check'] or 0:.1f} | {s['latency_avg']:.2f} | {s['latency_p95']:.2f} | {s['tok_per_s_median']:.1f} | {size} |")
    (ROOT / "EXPERIMENTS_TABLE.md").write_text(
        "# Локальная оценка GGUF (Spark, ARM64, 4 потока на модель; скорость НЕ равна amd64 жюри)\n\n"
        "Сгенерировано `scripts/eval_kaggle_run.py`. chrF — сходство с эталоном (прокси качества).\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--splits", nargs="+", default=["val_iid", "val_topic", "val_synth", "check"])
    ap.add_argument("--quants", nargs="+", default=None)
    args = ap.parse_args()
    subprocess.run([PY, "-m", "training.prepare_data"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    out = download(args.kernel)
    jobs = []
    for g in sorted(out.glob("runs/*/gguf/model-*.gguf")):
        quant = g.stem.split("-", 1)[1].upper()
        if args.quants and quant not in args.quants:
            continue
        if quant == "F16":
            continue
        run = g.parent.parent.name
        jobs.append((g, run, quant, args.splits, len(jobs) % len(CPUSETS)))
    # не больше 4 серверов одновременно, слоты ядер не пересекаются
    by_slot: dict[int, list] = {}
    for j in jobs:
        by_slot.setdefault(j[4], []).append(j)

    def worker(slot_jobs):
        return [eval_gguf(j) for j in slot_jobs]

    with ThreadPoolExecutor(len(by_slot) or 1) as ex:
        for res in ex.map(worker, by_slot.values()):
            print(res, flush=True)
    table()
    print((ROOT / "EXPERIMENTS_TABLE.md").read_text())


if __name__ == "__main__":
    sys.exit(main())
