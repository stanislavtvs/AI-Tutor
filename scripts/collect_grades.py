"""Сводка слепой оценки: python scripts/collect_grades.py devsets/holdout.jsonl GRADING_DIR

Читает GRADING_DIR/key.json и GRADING_DIR/grades_*.jsonl (строки оценщиков), раскрывает буквы и печатает
средний балл версий: итог, диагноз, шаги, вопрос; по типам задач и языкам; попарные победы.
"""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    rows = {json.loads(x)["id"]: json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
            if x.strip()}
    d = Path(sys.argv[2])
    key = json.loads((d / "key.json").read_text(encoding="utf-8"))
    scores: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in sorted(d.glob("grades_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            g = json.loads(line)
            label = key[g["task"]][g["letter"]]
            scores[label][g["task"]] = g
    labels = sorted(scores)
    out = {}
    for label in labels:
        s = scores[label]
        by = defaultdict(list)
        for tid, g in s.items():
            by[rows[tid]["case"]].append(g["total"])
            by["lang:" + rows[tid]["language"]].append(g["total"])
            by["new_topic" if rows[tid].get("new_topic") else "familiar_topic"].append(g["total"])
        out[label] = {
            "n": len(s),
            "total": round(statistics.mean(g["total"] for g in s.values()), 1),
            "diagnosis": round(statistics.mean(g["diagnosis"] for g in s.values()), 1),
            "steps": round(statistics.mean(g["steps"] for g in s.values()), 1),
            "check": round(statistics.mean(g["check"] for g in s.values()), 1),
            "leaks": sum(bool(g.get("leak")) for g in s.values()),
            "by": {k: round(statistics.mean(v), 1) for k, v in sorted(by.items())},
        }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    for a, b in itertools.combinations(labels, 2):
        common = set(scores[a]) & set(scores[b])
        wins = sum(scores[a][t]["total"] > scores[b][t]["total"] for t in common)
        losses = sum(scores[a][t]["total"] < scores[b][t]["total"] for t in common)
        diff = statistics.mean(scores[a][t]["total"] - scores[b][t]["total"] for t in common) if common else 0
        print(f"{a} vs {b}: {wins} лучше, {losses} хуже, {len(common) - wins - losses} равно; средняя разница {diff:+.1f}")


if __name__ == "__main__":
    main()
