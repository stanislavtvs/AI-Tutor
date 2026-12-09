"""Живое демо: POST /tutor для примеров из demo/requests.json (сервис уже запущен, по умолчанию :8000).

    python demo/demo.py [--url http://localhost:8000] [--only demo-kk-physics]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.leak import leaks_answer  # noqa: E402 — официальная проверка утечки


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--only")
    args = ap.parse_args()
    for row in json.loads((Path(__file__).parent / "requests.json").read_text(encoding="utf-8")):
        if args.only and row["id"] != args.only:
            continue
        req = urllib.request.Request(f"{args.url}/tutor", data=json.dumps(row).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        ans = json.loads(urllib.request.urlopen(req, timeout=60).read())
        dt = time.time() - t0
        print(f"\n=== {row['id']} [{row['language']}] ученик: {row['student_answer']} (верно: {row['correct_answer']})")
        print(json.dumps(ans, ensure_ascii=False, indent=1))
        print(f"--- {dt:.1f} с, утечка ответа: {'ДА' if leaks_answer(json.dumps(ans, ensure_ascii=False), row['correct_answer'], row['task']) else 'нет'}")


if __name__ == "__main__":
    main()
