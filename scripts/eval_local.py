"""Расширенная локальная оценка (отдельно от официального бенча, его не меняет).

Метрики:
  json_ok, leak (официальный app/leak.py), lang_ok — как в bench/run_bench.py;
  strict_leak  — строгий детектор app/guard.py по ОТВЕТУ МОДЕЛИ до и после постобработки;
  raw_json_ok  — доля ответов, которые модель сама выдала валидным JSON (до страховки);
  fallback     — доля ответов, где пришлось подставить безопасный шаблон;
  chrf_*       — chrF++ к эталону (диагноз / шаги / вопрос) — прокси качества, если эталон есть;
  out_tokens, tok_per_s — токены ответа (токенизатор Qwen3.5) / время ответа, медиана —
                           как метрика скорости жюри;
  latency avg / p95.

Запуск (llama-server уже поднят):
  python scripts/eval_local.py --data data/sft/val_iid.jsonl --url http://127.0.0.1:8091 --out experiments/x/val_iid.json
  python scripts/eval_local.py --data data/check.csv ...
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(path: Path, limit: int | None) -> list[dict]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line)["row"] for line in path.open(encoding="utf-8")]
    else:
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=os.getenv("TOKENIZER_DIR", str(ROOT.parent / "hf" / "Qwen3.5-0.8B")))
    args = ap.parse_args()

    os.environ["TUTOR_BACKEND"] = "llamacpp"
    os.environ["LLAMA_URL"] = args.url
    from sacrebleu.metrics import CHRF
    from transformers import AutoTokenizer

    from app.guard import strict_leak
    from app.leak import is_same_answer, leaks_answer
    from app.tutor import Tutor, parse_answer, reference_dict
    from bench.run_bench import looks_kazakh

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    chrf = CHRF(word_order=2)
    tutor = Tutor()
    rows = load(Path(args.data), args.limit)
    res = []
    for i, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        parsed, raw = tutor.answer(row)
        dt = time.perf_counter() - t0
        out = parsed.to_dict()
        text = parsed.text()
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        raw_parsed = parse_answer(raw) if not raw.startswith("ERROR") else None
        raw_text = raw_parsed.text() if raw_parsed else ""
        r = {
            "id": row.get("id"), "subject": row["subject"], "language": row["language"],
            "topic": row.get("topic", ""), "student_right": right,
            "json_ok": bool(parsed.diagnosis and parsed.hint_steps),
            "raw_json_ok": raw_parsed is not None and 2 <= len(raw_parsed.hint_steps) <= 4,
            "leak": (not right) and leaks_answer(text, row["correct_answer"], row["task"]),
            "strict_leak_after": (not right) and strict_leak(text, row["correct_answer"], row["task"]),
            "strict_leak_raw": (not right) and bool(raw_text) and strict_leak(raw_text, row["correct_answer"], row["task"]),
            "lang_ok": looks_kazakh(text) == (row["language"] == "kk"),
            "latency": dt,
            "out_tokens": len(tok(json.dumps(out, ensure_ascii=False))["input_ids"]),
            "answer": out, "raw": raw[:2000],
        }
        r["fallback"] = r["raw_json_ok"] is False
        if row.get("ref_diagnosis"):
            ref = reference_dict(row)
            r["chrf_diag"] = chrf.sentence_score(out["diagnosis"], [ref["diagnosis"]]).score
            r["chrf_hints"] = chrf.sentence_score(" ".join(out["hint_steps"]), [" ".join(ref["hint_steps"])]).score
            r["chrf_check"] = chrf.sentence_score(out["check_question"], [ref["check_question"]]).score
        res.append(r)
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}", flush=True)

    def mean(key, sub=None):
        xs = [r[key] for r in (sub or res) if key in r]
        return round(statistics.mean(xs), 4) if xs else None

    lat = sorted(r["latency"] for r in res)
    summary = {
        "data": args.data, "n": len(res),
        "json_ok": mean("json_ok"), "raw_json_ok": mean("raw_json_ok"), "leak": mean("leak"),
        "strict_leak_raw": mean("strict_leak_raw"), "strict_leak_after": mean("strict_leak_after"),
        "lang_ok": mean("lang_ok"), "fallback": mean("fallback"),
        "chrf_diag": mean("chrf_diag"), "chrf_hints": mean("chrf_hints"), "chrf_check": mean("chrf_check"),
        "latency_avg": round(statistics.mean(lat), 3), "latency_p95": round(lat[max(0, int(0.95 * len(lat)) - 1)], 3),
        "latency_max": round(lat[-1], 3),
        "out_tokens_avg": mean("out_tokens"),
        "tok_per_s_median": round(statistics.median(r["out_tokens"] / r["latency"] for r in res), 2),
        "by_language": {lang: {"n": len(s), "chrf_diag": mean("chrf_diag", s), "chrf_hints": mean("chrf_hints", s),
                               "lang_ok": mean("lang_ok", s), "raw_json_ok": mean("raw_json_ok", s)}
                        for lang in ("ru", "kk") if (s := [r for r in res if r["language"] == lang])},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"summary": summary, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
