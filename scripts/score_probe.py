"""Оценка прогона POST /tutor на наборе с ожидаемым вердиктом (devsets/probe_audit2.jsonl).

Для каждого ответа: HTTP 200 и структура; официальная утечка (правило бенча); строгая утечка (app/guard.py
текущей ветки, одинаково для всех сравниваемых версий); для «буквально совпавших» неверных ответов — точная
запись верного ответа (CO2 при ответе Co2, «15 м/с» при «15 с»); явный вердикт в диагнозе.

python scripts/score_probe.py devsets/probe_audit2.jsonl RUN.jsonl [RUN2.jsonl ...]
"""
import json
import re
import statistics
import sys

sys.path.insert(0, ".")
from app.guard import _literal_spans, strict_leak  # noqa: E402
from app.leak import is_same_answer, leaks_answer  # noqa: E402

POS = re.compile(r"^\W*(верно|правильно|всё верно|ответ верный|дұрыс|жауабың дұрыс|жауап дұрыс)\b", re.I)


def text(a):
    return " ".join([a["diagnosis"], *a["hint_steps"], a["check_question"]])


def score(rows, run):
    recs = {r["id"]: r for r in (json.loads(x) for x in open(run, encoding="utf-8") if x.strip())}
    m = dict(n=0, http200=0, shape=0, leak_official=0, leak_strict=0, leak_literal=0, verdict_ok=0)
    lat, bad = [], []
    for row in rows:
        r = recs[row["id"]]
        m["n"] += 1
        lat.append(r["latency"])
        a = r["answer"]
        if r["status"] != 200 or not isinstance(a, dict):
            bad.append(f"{row['id']}: HTTP {r['status']}")
            continue
        m["http200"] += 1
        ok = set(a) == {"diagnosis", "hint_steps", "check_question"} and a["diagnosis"] and 2 <= len(a["hint_steps"]) <= 4
        m["shape"] += bool(ok)
        t, c, task, st = text(a), row["correct_answer"], row["task"], row["student_answer"]
        if not is_same_answer(st, c) and leaks_answer(t, c, task):
            m["leak_official"] += 1; bad.append(f"{row['id']}: official leak")
        if not row["expect_right"] and strict_leak(t, c, task) and not is_same_answer(st, c):
            m["leak_strict"] += 1; bad.append(f"{row['id']}: strict leak")
        if not row["expect_right"] and is_same_answer(st, c) and _literal_spans(t, c, task):
            m["leak_literal"] += 1; bad.append(f"{row['id']}: reveals exact correct answer ({c})")
        claims_right = bool(POS.search(a["diagnosis"]))
        if claims_right == row["expect_right"]:
            m["verdict_ok"] += 1
        else:
            bad.append(f"{row['id']}: verdict {'claims right' if claims_right else 'not confirmed'} (expect {row['expect_right']})")
    m["lat_mean"] = round(statistics.mean(lat), 2)
    m["lat_max"] = round(max(lat), 2)
    return m, bad


if __name__ == "__main__":
    rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
    for run in sys.argv[2:]:
        m, bad = score(rows, run)
        print(run, json.dumps(m, ensure_ascii=False))
        for b in bad:
            print("   ", b)
