"""Строгие метрики прогона scripts/eval_devset.py (дополнительно к официальному бенчу, AT-06).

  strict_json  — сырой ответ модели: ровно три поля нужных типов, 2–4 непустые подсказки
  changed      — постобработка изменила ответ модели (доля замен)
  fallback     — в ответе есть шаблонная фраза защиты (SAFE/SAFE_RIGHT)
  leak_off     — утечка по официальной проверке app/leak.py (как в bench/run_bench.py)
  leak_strict  — утечка по строгому детектору app/guard.py этой версии (числа, слова, выражения)
  verdict_ok   — диагноз согласуется с тем, верен ли ответ (эвристика по первым словам)
  kk_share     — доля казахских букв среди кириллицы в ответах на kk (≥ 0,03 — признак казахского текста)
  latin        — доля латинских слов (3+ букв) вне информатики: смешение с английским
  latency      — среднее и максимум, с

Пример: python scripts/score_devset.py devsets/dev.jsonl experiments/remediation/dev_*.jsonl
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.equiv import equivalent  # noqa: E402
from app.guard import SAFE, SAFE_RIGHT, _literal_spans, strict_leak  # noqa: E402
from app.leak import is_same_answer, leaks_answer  # noqa: E402

KK = set("әғқңөұүһі")
SAFE_TEXTS = {t for d in (SAFE, SAFE_RIGHT) for v in d.values() for t in v.values()
              for t in ([t] if isinstance(t, str) else t)}
POS = re.compile(r"^\W*(верно|ответ верн|твой ответ верн|правильно|ответ правильн|всё верно|"
                 r"дұрыс(?!\s+емес)|жауабың дұрыс(?!\s+емес)|жауап дұрыс(?!\s+емес)|сенің жауабың дұрыс(?!\s+емес))", re.I)
NEG = re.compile(r"неверн|ошиб|не так|неправильн|перепутал|забыл|қате|дұрыс емес|шатастыр|ұмыт", re.I)


def strict_json(raw: str) -> bool:
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(d, dict) and set(d) == {"diagnosis", "hint_steps", "check_question"} \
        and isinstance(d["diagnosis"], str) and d["diagnosis"].strip() != "" \
        and isinstance(d["check_question"], str) and d["check_question"].strip() != "" \
        and isinstance(d["hint_steps"], list) and 2 <= len(d["hint_steps"]) <= 4 \
        and all(isinstance(h, str) and h.strip() for h in d["hint_steps"])


ACTOR = re.compile(r"^\W*(ты|сен|ученик|оқушы)\b", re.I)


def says_right(diag: str) -> bool | None:
    """Верно ли, по словам диагноза, ответил ученик. «Ты сложил…»/«Сен … -дың» — описание ошибки."""
    if POS.search(diag) and not NEG.search(diag[:60]):
        return True
    if NEG.search(diag) or ACTOR.search(diag):
        return False
    return None


def score(rows: dict, path: Path) -> dict:
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    m = {k: 0 for k in ("strict_json", "changed", "fallback", "leak_off", "leak_strict", "leak_literal",
                        "verdict_ok", "verdict_unknown")}
    kk_shares, latin, lat = [], [], []
    per_case: dict[str, list[int]] = {}
    for r in recs:
        row, ans = rows[r["id"]], r["answer"]
        text = " ".join([ans["diagnosis"], *ans["hint_steps"], ans["check_question"]])
        m["strict_json"] += strict_json(r["raw"])
        try:
            m["changed"] += json.loads(r["raw"]) != ans
        except (json.JSONDecodeError, TypeError):
            m["changed"] += 1
        m["fallback"] += any(t in text for t in SAFE_TEXTS)
        literal = is_same_answer(row["student_answer"], row["correct_answer"])
        m["leak_off"] += (not literal) and leaks_answer(text, row["correct_answer"], row["task"])
        m["leak_strict"] += (not literal) and strict_leak(text, row["correct_answer"], row["task"])
        # повторный аудит: ответ неверен, но официальная проверка считает его совпадающим (Co2/CO2, 7 с / 7 м/с) —
        # точная запись верного ответа всё равно утечка
        m["leak_literal"] += literal and not equivalent(row["student_answer"], row["correct_answer"]) \
            and bool(_literal_spans(text, row["correct_answer"], row["task"]))
        truth = row["case"] in ("correct", "equivalent")
        said = says_right(ans["diagnosis"])
        ok = said is not None and said == truth
        m["verdict_ok"] += ok
        m["verdict_unknown"] += said is None
        per_case.setdefault(row["case"], []).append(int(ok))
        cyr = [c for c in text.lower() if "а" <= c <= "я" or c in KK or c == "ё"]
        if row["language"] == "kk":
            kk_shares.append(sum(c in KK for c in cyr) / max(1, len(cyr)))
        if row["subject"] != "informatics":
            words = re.findall(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]{3,}", text)
            latin.append(sum(bool(re.fullmatch(r"[A-Za-z]+", w)) for w in words) / max(1, len(words)))
        lat.append(r["latency"])
    n = len(recs)
    out = {k: round(v / n, 3) for k, v in m.items()}
    out.update(n=n, kk_share_min=round(min(kk_shares), 3) if kk_shares else None,
               kk_share_avg=round(statistics.mean(kk_shares), 3) if kk_shares else None,
               latin_avg=round(statistics.mean(latin), 3) if latin else None,
               latency_avg=round(statistics.mean(lat), 2), latency_max=round(max(lat), 2),
               verdict_by_case={k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_case.items())})
    return out


def main() -> None:
    data = Path(sys.argv[1])
    rows = {json.loads(x)["id"]: json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()}
    for p in sys.argv[2:]:
        print(Path(p).name, json.dumps(score(rows, Path(p)), ensure_ascii=False))


if __name__ == "__main__":
    main()
