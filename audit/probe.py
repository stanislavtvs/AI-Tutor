import json
import socket
import time
from pathlib import Path
import sys

import requests

sys.path.insert(0, "/srv/tutor")
from app.tutor import Tutor, parse_answer

def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)

base = "http://127.0.0.1:8000"
emit({"interfaces": list(path.name for path in Path("/sys/class/net").iterdir())})
for host, port in [("1.1.1.1", 443), ("8.8.8.8", 53), ("huggingface.co", 443)]:
    try:
        with socket.create_connection((host, port), timeout=2):
            emit({"host": host, "connected": True})
    except OSError as exc:
        emit({"host": host, "error": str(exc)})
try:
    Path("/srv/tutor/audit-write-probe").touch()
except OSError as exc:
    emit({"read_only_error": str(exc)})
for kwargs in [{"data": "{"}, {"json": {}}, {"json": {"task": 5}}]:
    response = requests.post(base + "/tutor", timeout=5, **kwargs)
    emit({"request": kwargs, "status": response.status_code, "body": response.json()})
tutor = Tutor()
for line in Path("/audit-src/audit/independent-cases.jsonl").read_text().splitlines():
    case = json.loads(line)
    payload = {key: case[key] for key in ("id", "subject", "language", "task", "correct_answer", "student_answer")}
    t0 = time.monotonic()
    response = requests.post(base + "/tutor", json=payload, timeout=40)
    elapsed = time.monotonic() - t0
    parsed, raw = tutor.answer(payload)
    original = parse_answer(raw)
    emit({"id": case["id"], "status": response.status_code, "elapsed": elapsed,
          "api": response.json(), "raw": raw, "parsed_raw": original.to_dict() if original else None,
          "direct_processed": parsed.to_dict()})
