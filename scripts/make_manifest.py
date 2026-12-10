"""Манифест артефактов: sha256 и размеры моделей, данных и отчётов → artifacts_manifest.json.

GGUF-файлы не хранятся в git (размер): они лежат локально в runs/ (Output Kaggle-ноутбуков) и в models/.
Аудитор сверяет файлы командой `python scripts/make_manifest.py --verify`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts_manifest.json"
PATTERNS = ["models/model.gguf", "runs/*/model.gguf", "runs/*/runs/*/gguf/*.gguf", "runs/*/results.json",
            "data/train.csv", "data/check.csv", "data/synthetic/*.csv", "configs/*.json", "BENCH_REPORT.md",
            "experiments/offline_check/BENCH_REPORT_offline.md", "kaggle/ai-tutor-train.ipynb",
            "models/model.gguf.sha256", "audit/AUDIT_REPORT.md", "audit/AUDIT_REPORT_02.md", "audit/AUDIT_REPORT_03.md", "devsets/*.jsonl",
            "experiments/remediation/offline_final/BENCH_REPORT_offline.md",
            "experiments/remediation2/offline_check/BENCH_REPORT_offline.md",
            "experiments/remediation3/offline_check/BENCH_REPORT_offline.md"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> dict:
    out = {}
    for pat in PATTERNS:
        for p in sorted(ROOT.glob(pat)):
            if p.is_symlink() or not p.is_file():   # runs/fake — ссылка на базовую модель для замера exp0_base
                continue
            out[str(p.relative_to(ROOT))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="сверить файлы с artifacts_manifest.json")
    args = ap.parse_args()
    if args.verify:
        ref = json.loads(OUT.read_text())["files"]
        bad = 0
        for rel, meta in ref.items():
            p = ROOT / rel
            if not p.exists():
                print(f"MISSING  {rel}")
                continue
            ok = sha256(p) == meta["sha256"]
            bad += not ok
            print(f"{'OK      ' if ok else 'MISMATCH'} {rel}")
        # GGUF из Output Kaggle должны совпадать с sha256, записанными самим ноутбуком в results.json
        for res in sorted(ROOT.glob("runs/*/results.json")):
            for run, info in json.loads(res.read_text()).get("runs", {}).items():
                for quant, g in (info.get("gguf") or {}).items():
                    p = res.parent / "runs" / run / "gguf" / Path(g["path"]).name
                    if p.exists():
                        ok = sha256(p) == g["sha256"]
                        bad += not ok
                        print(f"{'OK      ' if ok else 'MISMATCH'} {p.relative_to(ROOT)} == {res.parent.name}/results.json")
        sys.exit(1 if bad else 0)
    files = collect()
    final = files.get("models/model.gguf", {}).get("sha256")
    OUT.write_text(json.dumps({"final_model_sha256": final,
                               "note": "models/model.gguf = runs/ai-tutor-final/model.gguf (Kaggle ai-tutor-final, Q6_K)",
                               "files": files}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(files)} files → {OUT.name}; final model {final}")


if __name__ == "__main__":
    main()
