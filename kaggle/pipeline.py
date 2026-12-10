"""Полный пайплайн в Kaggle (GPU T4 x2, Internet On): данные → дообучение → merge → GGUF → квантование → замеры.

Вызывается из ноутбука kaggle/ai-tutor-train.ipynb. Каждый шаг пишет лог в /kaggle/working/logs,
состояние — в /kaggle/working/state.json (повторный запуск пропускает готовые шаги).

  python kaggle/pipeline.py --configs configs/final.json --final
  python kaggle/pipeline.py --configs configs/exp1_lora_r16.json configs/exp2_lora_r64.json

Итог в /kaggle/working:
  model.gguf                      — модель финального конфига (квантование из конфига, по умолчанию Q8_0)
  runs/<name>/gguf/*.gguf         — все варианты квантования
  runs/<name>/train_summary.json  — гиперпараметры и метрики обучения
  results.json                    — SHA-256, размеры, метрики, CPU-замер llama.cpp на x86-64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.getenv("WORK_DIR", "/kaggle/working"))
LLAMA_TAG = "b13075"                      # та же версия, что в базовом образе организатора
MODEL_ID = "Qwen/Qwen3.5-0.8B"
# Ревизия весов на Hugging Face (AT-09). Последний коммит репозитория модели — 2026-03-02, задолго до
# обучения финальной модели 2026-12-10, поэтому финальный запуск (без явной ревизии) использовал именно её.
MODEL_REVISION = os.getenv("MODEL_REVISION", "2fc06364715b967f1860aea9cf38778875588b17")
LOGS = WORK / "logs"
# тяжёлые служебные файлы — вне /kaggle/working, чтобы не попадать в Output даже при сбое
SCRATCH = Path(os.getenv("SCRATCH_DIR", "/tmp/aitutor"))
STATE = WORK / "state.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: str, logfile: Path | None = None, env: dict | None = None, check: bool = True) -> int:
    log(f"$ {cmd}")
    if logfile:
        with logfile.open("a") as f:
            rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env)
    else:
        rc = subprocess.call(cmd, shell=True, env=env)
    if check and rc != 0:
        if logfile:
            print(logfile.read_text()[-4000:])
        raise RuntimeError(f"command failed ({rc}): {cmd}")
    return rc


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def mark(key: str, value=True) -> None:
    s = state()
    s[key] = value
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(STATE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_info() -> dict:
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    for pkg in ("transformers", "peft", "accelerate"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:  # noqa: BLE001
            info[pkg] = None
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:  # noqa: BLE001
        info["git_commit"] = (REPO / "COMMIT").read_text().strip() if (REPO / "COMMIT").exists() else None
    return info


def setup_llama() -> Path:
    src = SCRATCH / "llama-src"
    binroot = SCRATCH / "llama-bin"
    if not (src / "convert_hf_to_gguf.py").exists():
        sh(f"git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {src}")
        sh(f"{sys.executable} -m pip install -q --no-deps {src}/gguf-py")
    if not any(binroot.rglob("llama-quantize")):
        binroot.mkdir(exist_ok=True)
        sh(f"curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
           f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz | tar xz -C {binroot}")
    bindir = next(binroot.rglob("llama-quantize")).parent
    sh(f"chmod +x {bindir}/*")
    return bindir


def data_dir_for(cfg: dict) -> Path:
    return WORK / ("sft_synth" if cfg.get("synth", True) else "sft_official")


def train(cfgs: list[dict], model_dir: str) -> None:
    """Конфиги обучаются параллельно, по одному на GPU (T4 x2)."""
    import torch
    n_gpu = max(1, torch.cuda.device_count())
    pending = [c for c in cfgs if not state().get(f"trained:{c['name']}")]
    while pending:
        batch, pending = pending[:n_gpu], pending[n_gpu:]
        procs = []
        for gpu, cfg in enumerate(batch):
            out = WORK / "runs" / cfg["name"]
            out.mkdir(parents=True, exist_ok=True)
            args = " ".join(f"--{k.replace('_', '-')} {v}" if v is not True else f"--{k.replace('_', '-')}"
                            for k, v in cfg.get("train", {}).items() if v is not False)
            cmd = (f"{sys.executable} -m training.train_sft --model {model_dir} --data-dir {data_dir_for(cfg)} "
                   f"--out {out} --ckpt-dir {SCRATCH}/ckpt/{cfg['name']} {args} --resume")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO),
                       TOKENIZERS_PARALLELISM="false")
            logf = LOGS / f"train_{cfg['name']}.log"
            log(f"train {cfg['name']} on GPU{gpu}: {cmd}")
            procs.append((cfg, logf, subprocess.Popen(cmd, shell=True, cwd=REPO, env=env,
                                                      stdout=logf.open("a"), stderr=subprocess.STDOUT)))
        for cfg, logf, p in procs:
            while p.poll() is None:
                time.sleep(60)
                tail = logf.read_text()[-300:].replace("\n", " ⏎ ")
                log(f"[{cfg['name']}] ... {tail[-200:]}")
            if p.returncode != 0:
                print(logf.read_text()[-6000:])
                log(f"!!! training {cfg['name']} FAILED — продолжаю с остальными конфигами")
                mark(f"failed:{cfg['name']}")
                continue
            mark(f"trained:{cfg['name']}")
            log(f"trained {cfg['name']}")


def export(cfg: dict, bindir: Path) -> dict:
    name = cfg["name"]
    run = WORK / "runs" / name
    gdir = run / "gguf"
    gdir.mkdir(exist_ok=True)
    f16 = gdir / "model-f16.gguf"
    logf = LOGS / f"export_{name}.log"
    if not f16.exists():
        sh(f"{sys.executable} {SCRATCH}/llama-src/convert_hf_to_gguf.py {run}/merged --outtype f16 --outfile {f16}", logf)
    out = {}
    for q in cfg.get("quants", ["Q8_0"]):
        dst = gdir / f"model-{q.lower()}.gguf"
        if not dst.exists():
            sh(f"{bindir}/llama-quantize {f16} {dst} {q} 4", logf)
        out[q] = {"path": str(dst), "size_mb": round(dst.stat().st_size / 2**20, 1), "sha256": sha256(dst)}
    if not cfg.get("keep_f16", False):
        f16.unlink(missing_ok=True)
    shutil.rmtree(run / "checkpoints", ignore_errors=True)   # промежуточные чекпойнты не нужны в Output
    if not cfg.get("keep_merged", False):
        shutil.rmtree(run / "merged", ignore_errors=True)    # HF-веса (1,6 ГБ) — GGUF их полностью заменяет
    return out


def pick_fastest(run: dict, quants: list[str], margin: float = 1.05) -> str:
    """Квантование для model.gguf: самое быстрое на amd64 (медиана ток/с), но Q8_0 (лучшее качество) уступает
    только кандидату, который быстрее хотя бы на 5%. Кандидаты уже прошли порог качества на валидации."""
    speed = {}
    for q in quants:
        vals = [v["tok_per_s_median"] for k, v in run.items()
                if k.startswith("cpu_") and k.endswith(f"_{q}") and isinstance(v, dict) and v.get("tok_per_s_median")]
        if vals and q in run.get("gguf", {}):
            speed[q] = sum(vals) / len(vals)
    log(f"amd64 tok/s by quant: {speed}")
    if not speed:
        return "Q8_0"
    best = max(speed, key=speed.get)
    if "Q8_0" in speed and speed[best] < speed["Q8_0"] * margin:
        return "Q8_0"
    return best


def cpu_bench(gguf: Path, bindir: Path, data: Path, n: int, tag: str) -> dict:
    """amd64 CPU-замер: llama-server (4 потока, как в контейнере жюри) + сервис репетитора."""
    port = 8090
    logf = LOGS / f"cpubench_{tag}.log"
    env = dict(os.environ, LD_LIBRARY_PATH=str(bindir))
    t0 = time.time()
    # без shell: terminate() должен попадать в сам llama-server, иначе следующий замер пойдёт в старую модель
    srv = subprocess.Popen(["taskset", "-c", "0-3", f"{bindir}/llama-server", "-m", str(gguf), "--host", "127.0.0.1",
                            "--port", str(port), "-t", "4", "-c", "4096", "--log-disable"], env=env,
                           stdout=logf.open("a"), stderr=subprocess.STDOUT)
    import urllib.request
    load_s = None
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            load_s = round(time.time() - t0, 1)
            break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    out_json = WORK / "eval" / f"{tag}.json"
    try:
        sh(f"{sys.executable} scripts/eval_local.py --data {data} --url http://127.0.0.1:{port} --limit {n} "
           f"--out {out_json} --tokenizer {SCRATCH}/base-model", logf, env=dict(os.environ, PYTHONPATH=str(REPO)))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
    res = json.loads(out_json.read_text())["summary"]
    res["load_s"] = load_s
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--final", action="store_true", help="обучение на всём train.csv (+синтетика)")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--bench-n", type=int, default=40)
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)

    cfgs = [json.loads((REPO / c).read_text()) for c in args.configs]
    results = {"env": {**env_info(), "model_id": MODEL_ID, "model_revision": MODEL_REVISION}, "configs": cfgs, "final": args.final, "runs": {}}
    log(json.dumps(results["env"]))

    SCRATCH.mkdir(parents=True, exist_ok=True)
    model_dir = SCRATCH / "base-model"
    if not (model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=str(model_dir))
    results["data_stats"] = {}
    for cfg in cfgs:
        if args.no_synth:
            cfg["synth"] = False
        d = data_dir_for(cfg)
        if d.name not in results["data_stats"]:
            flags = ("--final " if args.final else "") + ("" if cfg.get("synth", True) else "--no-synth")
            sh(f"{sys.executable} -m training.prepare_data --out {d} {flags}", LOGS / "prepare_data.log")
            results["data_stats"][d.name] = json.loads((d / "stats.json").read_text())

    bindir = setup_llama()
    train(cfgs, str(model_dir))

    for cfg in cfgs:
        name = cfg["name"]
        run = WORK / "runs" / name
        if not (run / "train_summary.json").exists():
            results["runs"][name] = {"failed": True}
            continue
        r = {"train_summary": json.loads((run / "train_summary.json").read_text())}
        try:
            r["gguf"] = export(cfg, bindir)
        except Exception as exc:  # noqa: BLE001
            log(f"!!! export {name} failed: {exc}")
            results["runs"][name] = {**r, "export_failed": str(exc)}
            continue
        if not args.skip_bench:
            for q in cfg.get("bench_quants", [cfg.get("bench_quant", "Q8_0")]):
                for split in cfg.get("bench_splits", ["val_iid", "val_topic"]):
                    f = WORK / "sft_synth" / f"{split}.jsonl"
                    f = f if f.exists() else data_dir_for(cfg) / f"{split}.jsonl"
                    if f.exists() and q in r["gguf"]:
                        try:
                            r[f"cpu_{split}_{q}"] = cpu_bench(Path(r["gguf"][q]["path"]), bindir, f, args.bench_n,
                                                              f"{name}_{split}_{q}")
                        except Exception as exc:  # noqa: BLE001 — замер не должен ронять пайплайн
                            log(f"!!! cpu bench {name}/{split}/{q} failed: {exc}")
        results["runs"][name] = r
        (WORK / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str))

    final_cfg = next((c for c in cfgs if c.get("final_model")), None)
    if final_cfg:
        q = final_cfg.get("final_quant", "Q8_0")
        if q == "auto":
            q = pick_fastest(results["runs"][final_cfg["name"]], final_cfg.get("bench_quants", ["Q8_0"]))
        src = Path(results["runs"][final_cfg["name"]]["gguf"][q]["path"])
        shutil.copy(src, WORK / "model.gguf")
        results["model_gguf"] = {"from": str(src), "quant": q, "sha256": sha256(WORK / "model.gguf"),
                                 "size_mb": round((WORK / "model.gguf").stat().st_size / 2**20, 1)}
        (WORK / "model.gguf.sha256").write_text(f"{results['model_gguf']['sha256']}  model.gguf\n")
    (WORK / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str))
    log("DONE")
    print(json.dumps({k: v for k, v in results.items() if k != "configs"}, indent=1, ensure_ascii=False,
                     default=str)[:6000])


if __name__ == "__main__":
    main()
