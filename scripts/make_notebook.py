"""Собирает kaggle/ai-tutor-train.ipynb (ноутбук Kaggle) из параметров.

python scripts/make_notebook.py --ref <git commit> --configs configs/final.json --final
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


_ID = iter(range(1000))


def md(text):
    return {"cell_type": "markdown", "id": f"c{next(_ID)}", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "id": f"c{next(_ID)}", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="https://github.com/stanislavtvs/AI-Tutor.git")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--bench-n", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "kaggle" / "ai-tutor-train.ipynb"))
    a = ap.parse_args()
    flags = " ".join(filter(None, ["--final" if a.final else "", "--no-synth" if a.no_synth else "",
                                   f"--bench-n {a.bench_n}"]))
    cells = [
        md(f"""
# AI for Education — ИИ-репетитор: дообучение Qwen3.5-0.8B и сборка model.gguf

Ноутбук воспроизводит модель из Docker-образа команды. **Run All** (GPU T4 x2, Internet On):

1. клонирует репозиторий команды на зафиксированном коммите;
2. ставит зависимости (версии закреплены в `kaggle/requirements-kaggle.txt`);
3. скачивает базовую модель `Qwen/Qwen3.5-0.8B`;
4. готовит SFT-датасет из `data/train.csv` (+ синтетика `data/synthetic/`), `data/check.csv` не используется;
5. дообучает (LoRA, конфиги в `configs/`), сливает адаптер с базовыми весами;
6. конвертирует в GGUF тем же `convert_hf_to_gguf.py` llama.cpp **b13075**, что в базовом образе, квантует;
7. замеряет модель на CPU x86-64 (llama-server, 4 потока) и пишет `model.gguf`, `model.gguf.sha256`, `results.json` в Output.

Код всех шагов — в репозитории: `kaggle/pipeline.py`, `training/prepare_data.py`, `training/train_sft.py`.
"""),
        code(f"""
REPO_URL = "{a.repo}"
REPO_REF = "{a.ref}"   # зафиксированный коммит
CONFIGS = "{' '.join(a.configs)}"
FLAGS = "{flags}"
"""),
        code("""
import subprocess, socket
gpu = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout
print(gpu or "NO GPU")
try:
    socket.gethostbyname("huggingface.co"); print("internet: ok")
except OSError:
    print("internet: NO")
assert gpu, "Нужен GPU: Settings → Accelerator → GPU T4 x2 (аккаунт Kaggle с подтверждённым телефоном)"
"""),
        code("""
!nvidia-smi
!lscpu | head -15
!free -g
!df -h /kaggle/working /tmp
"""),
        code("""
# Исходники: git clone репозитория команды на зафиксированном коммите.
# Резерв (пока GitHub недоступен): архив того же коммита из приватного датасета Kaggle ai-tutor-src.
import glob, subprocess, pathlib
subprocess.run("rm -rf /kaggle/repo", shell=True)
rc = subprocess.run(f"git clone -q {REPO_URL} /kaggle/repo && cd /kaggle/repo && git checkout -q {REPO_REF}", shell=True).returncode
if rc != 0:
    # Kaggle распаковывает архив датасета: ищем каталог с файлом COMMIT нужного коммита
    marks = [p for p in glob.glob("/kaggle/input/**/COMMIT", recursive=True)
             if open(p).read().strip() == REPO_REF]
    tars = glob.glob("/kaggle/input/**/src-*.tar.gz", recursive=True)
    if marks:
        print("git clone failed, using source dataset:", marks[0])
        subprocess.run(f"cp -r {pathlib.Path(marks[0]).parent} /kaggle/repo", shell=True, check=True)
    elif tars:
        print("git clone failed, using source archive:", tars[-1])
        pathlib.Path("/kaggle/repo").mkdir()
        subprocess.run(f"tar xzf {tars[-1]} -C /kaggle/repo", shell=True, check=True)
    else:
        raise SystemExit("no source: git clone failed and no ai-tutor-src dataset for " + REPO_REF)
print(open("/kaggle/repo/COMMIT").read() if pathlib.Path("/kaggle/repo/COMMIT").exists() else subprocess.getoutput("cd /kaggle/repo && git log -1 --oneline"))
"""),
        code("""
!pip install -q -r /kaggle/repo/kaggle/requirements-kaggle.txt 2>&1 | tail -3
!python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.device_count())"
"""),
        code("""
!cd /kaggle/repo && python kaggle/pipeline.py --configs $CONFIGS $FLAGS
"""),
        code("""
import json, pathlib
res = json.loads(pathlib.Path("/kaggle/working/results.json").read_text())
for name, r in res["runs"].items():
    if "train_summary" not in r or "gguf" not in r:
        print(name, "FAILED", r); continue
    ts = r["train_summary"]
    print(name, "eval_loss:", ts["final_eval"].get("eval_loss"), "train_runtime_s:", ts["train_metrics"].get("train_runtime"))
    for k, v in r.items():
        if k.startswith("cpu_"):
            print("  ", k, {x: v[x] for x in ("json_ok", "leak", "strict_leak_after", "lang_ok", "chrf_diag", "chrf_hints", "latency_avg", "tok_per_s_median", "load_s")})
    print("  gguf:", {q: (g["size_mb"], g["sha256"][:12]) for q, g in r["gguf"].items()})
print(res.get("model_gguf"))
"""),
        code("""
!ls -la /kaggle/working /kaggle/working/runs/*/gguf 2>/dev/null; cat /kaggle/working/model.gguf.sha256 2>/dev/null
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(a.out).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
