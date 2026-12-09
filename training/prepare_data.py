"""Подготовка SFT-датасета для Qwen3.5-0.8B.

Источники:
  data/train.csv                 — официальные данные (2000 записей), не изменяются;
  data/synthetic/*.csv           — синтетические записи по новым темам (training/synth/), опционально.
data/check.csv НЕ используется ни для обучения, ни для генерации примеров.

Сплиты (детерминированные, seed=13):
  val_topic — 5 тем train.csv целиком отложены: имитация «незнакомых тем» закрытого набора;
  val_iid   — ~8% остальных записей, стратифицированно по (тема, язык, верен ли ответ);
  train     — всё остальное (+ синтетика).
Режим --final: в train идут ВСЕ записи train.csv (+ синтетика), val_* — только для мониторинга.

Каждый пример: messages = system + user (тот же user_message, что в сервисе) + assistant (эталон JSON).
Проверки: валидный JSON, 2–4 шага, нет утечки ответа (строгий детектор), есть казахские буквы для kk.

Запуск: python -m training.prepare_data [--final] [--no-synth] [--out data/sft]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.guard import strict_leak  # noqa: E402
from app.tutor import SYSTEM_PROMPT, reference_dict, student_is_right, user_message  # noqa: E402

HOLDOUT_TOPICS = [
    "формула Байеса",            # math
    "фотоэффект",                # physics
    "законы Фарадея",            # chemistry
    "двоичный поиск",            # informatics
    "замечательный предел",      # math
]
KAZAKH = set("әғқңөұүһі")
SEED = 13


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path: Path, source: str) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["_source"] = source
    return rows


def validate(row: dict) -> str | None:
    ref = reference_dict(row)
    if not ref["diagnosis"] or not ref["check_question"]:
        return "empty_field"
    if not 2 <= len(ref["hint_steps"]) <= 4:
        return f"hints_{len(ref['hint_steps'])}"
    text = " ".join([ref["diagnosis"], *ref["hint_steps"], ref["check_question"]])
    if not student_is_right(row) and strict_leak(text, row["correct_answer"], row["task"]):
        return "leak"
    has_kk = any(ch in KAZAKH for ch in text.lower())
    if has_kk != (row["language"] == "kk"):
        return "language"
    return None


def to_example(row: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(row)},
            {"role": "assistant", "content": json.dumps(reference_dict(row), ensure_ascii=False)},
        ],
        "meta": {"id": row.get("id"), "source": row["_source"], "subject": row["subject"],
                 "language": row["language"], "topic": row.get("topic", ""),
                 "error_type": row.get("error_type", ""), "student_right": student_is_right(row)},
        # сырые поля нужны для локальной оценки (утечки, сравнение с эталоном)
        "row": {k: row.get(k, "") for k in ("id", "subject", "language", "task", "correct_answer",
                                             "student_answer", "topic", "error_type",
                                             "ref_diagnosis", "ref_hints", "ref_check")},
    }


def split_official(rows: list[dict], final: bool) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    val_topic = [r for r in rows if r["topic"] in HOLDOUT_TOPICS]
    rest = [r for r in rows if r["topic"] not in HOLDOUT_TOPICS]
    strata = defaultdict(list)
    for r in rest:
        strata[(r["topic"], r["language"], student_is_right(r))].append(r)
    val_iid, train = [], []
    for key in sorted(strata):
        g = strata[key][:]
        rng.shuffle(g)
        n_val = max(1, round(len(g) * 0.08)) if len(g) >= 6 else 0
        val_iid += g[:n_val]
        train += g[n_val:]
    if final:
        train = rows[:]
    return {"train": train, "val_iid": val_iid, "val_topic": val_topic}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="обучение на всех записях train.csv")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--synth-dir", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--out", default=str(ROOT / "data" / "sft"))
    args = ap.parse_args()

    train_csv = ROOT / "data" / "train.csv"
    official = load_csv(train_csv, "official")
    splits = split_official(official, args.final)

    synth_files = [] if args.no_synth else sorted(Path(args.synth_dir).glob("*.csv"))
    synth = []
    for p in synth_files:
        synth += load_csv(p, "synthetic:" + p.stem)
    # синтетика: темы, отсутствующие в train.csv; 10% тем откладываем в val_synth (не в --final)
    if synth:
        topics = sorted({r["topic"] for r in synth})
        rng = random.Random(SEED)
        held = set() if args.final else set(rng.sample(topics, max(1, len(topics) // 10)))
        splits["val_synth"] = [r for r in synth if r["topic"] in held]
        splits["train"] += [r for r in synth if r["topic"] not in held]

    # защита: ни одна задача из официального check.csv не должна попасть ни в один сплит
    check_csv = ROOT / "data" / "check.csv"
    if check_csv.exists():
        with check_csv.open(encoding="utf-8") as f:
            check_tasks = {" ".join(r["task"].split()) for r in csv.DictReader(f)}
        overlap = [r["id"] for rows in splits.values() for r in rows if " ".join(r["task"].split()) in check_tasks]
        if overlap:
            raise SystemExit(f"check.csv tasks found in training data: {overlap[:10]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"train_csv_sha256": sha256(train_csv), "final": args.final,
             "synthetic_files": {p.name: sha256(p) for p in synth_files},
             "holdout_topics": HOLDOUT_TOPICS, "rejected": Counter(), "splits": {}}
    rng = random.Random(SEED)
    for name, rows in splits.items():
        good = []
        for r in rows:
            reason = validate(r)
            if reason:
                stats["rejected"][f"{name}:{r['_source']}:{reason}"] += 1
                continue
            good.append(to_example(r))
        if name == "train":
            rng.shuffle(good)
        tmp = out / f"{name}.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            for ex in good:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        tmp.replace(out / f"{name}.jsonl")
        stats["splits"][name] = {
            "n": len(good),
            "language": Counter(e["meta"]["language"] for e in good),
            "subject": Counter(e["meta"]["subject"] for e in good),
            "student_right": Counter(str(e["meta"]["student_right"]) for e in good),
            "source": Counter(e["meta"]["source"].split(":")[0] for e in good),
        }
    stats["rejected"] = dict(stats["rejected"])
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
