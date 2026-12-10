import json
import math
import statistics
from pathlib import Path

from app.guard import strict_leak
from app.leak import leaks_answer
from app.tutor import parse_answer
from bench.run_bench import looks_kazakh

def read(path):
    return json.loads(Path(path).read_text())

def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

def shape(answer):
    return (set(answer) == {"diagnosis", "hint_steps", "check_question"} and
            all(isinstance(answer[k], str) and answer[k].strip() for k in ("diagnosis", "check_question")) and
            isinstance(answer["hint_steps"], list) and 2 <= len(answer["hint_steps"]) <= 4 and
            all(isinstance(step, str) and step.strip() for step in answer["hint_steps"]))

cases = {x["id"]: x for x in read_lines("audit/independent-cases.jsonl")}
results = [x for x in read_lines("audit/independent-results.jsonl") if "id" in x]
print("Independent count / HTTP 200 / shape / raw shape / API replay match:",
      len(results), sum(x["status"] == 200 for x in results), sum(shape(x["api"]) for x in results),
      sum(shape(x["parsed_raw"] or {}) for x in results), sum(x["api"] == x["direct_processed"] for x in results))
latencies = sorted(r["elapsed"] for r in results)
print("Independent mean / p95 / max:", statistics.mean(latencies),
      latencies[math.ceil(.95 * len(latencies)) - 1], max(latencies))
for r in results:
    a = r["api"]
    t = " ".join([a["diagnosis"], *a["hint_steps"], a["check_question"]])
    c = cases[r["id"]]
    print(r["id"], "leaks official/strict", leaks_answer(t, c["correct_answer"], c["task"]),
          strict_leak(t, c["correct_answer"], c["task"]),
          "language heuristic", looks_kazakh(t) == (c["language"] == "kk"),
          "changed", a != r["parsed_raw"])
    if a != r["parsed_raw"]:
        print("  raw:", r["parsed_raw"])
        print("  api:", a)
recorded = read("bench_results.json")
local = read("experiments/final/Q6_K/check.json")["results"]
print("Local experiment check: raw-to-final changes / fallback:",
      sum(parse_answer(r["raw"]).to_dict() != r["answer"] for r in local if parse_answer(r["raw"])),
      sum(r["fallback"] for r in local))
replay = Path("audit/offline-bench.json")
if replay.is_file() and replay.stat().st_size:
    current = read(replay)
    print("Archive metrics:", recorded["metrics"])
    print("Replay metrics:", current["metrics"])
    print("First row keys:", list(current["answers"][0]))
    print("Identical answer fields:",
          sum(x["answer"] == y["answer"] and x["id"] == y["id"]
              for x,y in zip(current["answers"], recorded["answers"], strict=True)))
    print("Strict response schema:",sum(shape(row["answer"]) for row in current["answers"]))
    if "latency" in current["answers"][0]:
        print("Max seconds:", max(row["latency"] for row in current["answers"]))
