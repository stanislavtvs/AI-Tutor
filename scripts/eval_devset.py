"""Прогон репетитора на наборе новых задач (devsets/*.jsonl) через llama-server.

Нужен для сравнения версий сервиса на одних и тех же весах: baseline (аудированный коммит) и
исправленной. Код репетитора берётся из --app-root, поэтому baseline можно запустить из git worktree:

  scripts/serve_llama.sh models/model.gguf 8091 4 4-7          # отдельно
  python scripts/eval_devset.py --data devsets/dev.jsonl --out experiments/remediation/dev_new.jsonl
  python scripts/eval_devset.py --app-root ../ai-tutor-baseline-wt --data devsets/dev.jsonl \
      --out experiments/remediation/dev_base.jsonl

Метрики считает scripts/score_devset.py (одинаково для всех версий). data/check.csv не используется.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--app-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--llama-url", default="http://127.0.0.1:8091")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    os.environ.setdefault("TUTOR_BACKEND", "llamacpp")
    os.environ["LLAMA_URL"] = args.llama_url
    os.environ.setdefault("FEWSHOT_K", "0")
    os.environ.setdefault("MAX_NEW_TOKENS", "320")
    root = Path(args.app_root).resolve()
    sys.path.insert(0, str(root))
    from app.tutor import Tutor  # noqa: E402 — код выбранной версии

    import requests
    props = requests.get(args.llama_url + "/props", timeout=10).json()
    tutor = Tutor()
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            t0 = time.perf_counter()
            try:
                parsed, raw = tutor.answer(row)
            except Exception as exc:  # noqa: BLE001 — модель не ответила: пустой ответ, как в бенче
                parsed, raw = None, f"ERROR: {exc}"
            dt = time.perf_counter() - t0
            rec = {"id": row["id"], "label": args.label or root.name, "app_root": str(root),
                   "model_path": props.get("model_path"), "latency": round(dt, 3), "raw": raw,
                   "answer": parsed.to_dict() if parsed else None}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{i}/{len(rows)} {row['id']} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
