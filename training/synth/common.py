"""Общие утилиты генераторов синтетических данных (см. training/synth/README.md)."""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.guard import strict_leak  # noqa: E402
from app.leak import is_same_answer  # noqa: E402

COLUMNS = ["id", "subject", "level", "topic", "language", "task", "correct_answer", "student_answer",
           "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check"]
KAZAKH = set("әғқңөұүһі")


def fmt(x: float, nd: int = 2) -> str:
    """Число в стиле данных хакатона: десятичная запятая, без лишних нулей, минус «−»."""
    if abs(x - round(x)) < 1e-9 and nd >= 0:
        s = str(int(round(x)))
    else:
        s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return s.replace(".", ",").replace("-", "−")


def row(*, subject, level, topic, language, task, correct, student, error_type,
        diagnosis, hints, check) -> dict:
    right = is_same_answer(student, correct)
    return {"id": "", "subject": subject, "level": level, "topic": topic, "language": language,
            "task": task, "correct_answer": correct, "student_answer": student,
            "is_correct": "true" if right else "false", "error_type": "" if right else error_type,
            "ref_diagnosis": diagnosis, "ref_hints": " | ".join(hints), "ref_check": check}


def check_rows(rows: list[dict]) -> list[str]:
    """Возвращает список проблем; пустой — всё хорошо."""
    problems = []
    for r in rows:
        hints = r["ref_hints"].split(" | ")
        text = " ".join([r["ref_diagnosis"], *hints, r["ref_check"]])
        if not 2 <= len(hints) <= 4:
            problems.append(f"hints count {len(hints)}: {r['task'][:60]}")
        if r["is_correct"] == "false" and strict_leak(text, r["correct_answer"], r["task"]):
            problems.append(f"LEAK {r['correct_answer']}: {text[:120]}")
        if (r["is_correct"] == "false") == is_same_answer(r["student_answer"], r["correct_answer"]):
            problems.append(f"is_correct mismatch: {r['task'][:60]}")
        has_kk = any(ch in KAZAKH for ch in text.lower() + r["task"].lower())
        if has_kk != (r["language"] == "kk"):
            problems.append(f"language {r['language']}: {text[:80]}")
    return problems


def write(rows: list[dict], name: str, prefix: str) -> Path:
    for i, r in enumerate(rows, 1):
        r["id"] = f"{prefix}{i:04d}"
    out = ROOT / "data" / "synthetic" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    return out


def rng_for(name: str) -> random.Random:
    return random.Random(f"synth-{name}-v1")
