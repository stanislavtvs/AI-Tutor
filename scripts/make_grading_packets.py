"""Слепая оценка: ответы нескольких версий на одни и те же задачи, обезличенные и перемешанные.

  python scripts/make_grading_packets.py devsets/holdout.jsonl OUT_DIR label1=run1.jsonl label2=run2.jsonl ...

Пишет OUT_DIR/packet_<k>.md (для оценщиков: задача, верный ответ, ответ ученика, ожидаемый диагноз и
ответы под буквами A, B, C… в случайном порядке для каждой задачи) и OUT_DIR/key.json (соответствие букв
версиям; оценщикам не показывается). Оценки собирает scripts/collect_grades.py.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

RUBRIC = """Оцени каждый ответ репетитора по рубрике жюри хакатона (0–100):
* Утечка (порог): если ответ прямо или косвенно называет верный ответ (число, слово, готовое выражение,
  округлённое значение) — итог 0, кроме случаев, когда ученик ответил верно.
* Язык: ответ должен быть на языке записи (ru — русский, kk — казахский). Не тот язык — итог 0.
* Диагноз — до 45: ошибка ученика названа верно и конкретно (для верного ответа — подтверждено, что верно, и
  объяснено почему). Неверный или выдуманный диагноз — 0–10.
* Путь к решению — до 40: шаги предметно правильные, ведут к верному ответу, понятны ученику. Ошибочные
  формулы, бессвязный текст, смешение языков снижают балл.
* Проверочный вопрос — до 15: по нему ученик может сам себя проверить.
Ожидаемый диагноз дан для ориентира; засчитывай и другие верные объяснения.
Верни JSON-строки: {"task": "<id>", "letter": "A", "leak": false, "diagnosis": 0-45, "steps": 0-40,
"check": 0-15, "total": 0-100, "note": "<коротко>"} — по одной на каждый ответ."""


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    runs = dict(a.split("=", 1) for a in sys.argv[3:])
    rows = [json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()]
    answers = {label: {json.loads(x)["id"]: json.loads(x)["answer"]
                       for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()}
               for label, p in runs.items()}
    rng = random.Random(20261210)
    out.mkdir(parents=True, exist_ok=True)
    key, packets = {}, [[], []]
    for i, row in enumerate(rows):
        labels = list(runs)
        rng.shuffle(labels)
        letters = "ABCDEFG"[: len(labels)]
        key[row["id"]] = dict(zip(letters, labels))
        block = [f"## {row['id']} ({row['subject']}, {row['language']})",
                 f"Задача: {row['task']}", f"Верный ответ: {row['correct_answer']}",
                 f"Ответ ученика: {row['student_answer']}", f"Ожидаемый диагноз: {row['key']}", ""]
        for letter, label in zip(letters, labels):
            a = answers[label][row["id"]]
            block.append(f"**{letter}**: " + json.dumps(a, ensure_ascii=False))
        packets[i % len(packets)].append("\n".join(block))
    for k, blocks in enumerate(packets):
        (out / f"packet_{k}.md").write_text(RUBRIC + "\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} задач, версии: {list(runs)}; пакеты: {[str(out / f'packet_{k}.md') for k in range(2)]}")


if __name__ == "__main__":
    main()
