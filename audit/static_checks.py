import csv
import hashlib
import importlib.util
import json
from pathlib import Path

from app.guard import strict_leak
from app.leak import is_same_answer, leaks_answer
from app.tutor import Tutor
from scripts.night_orchestrator import choose

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

def norm(text):
    return " ".join(text.casefold().split())

sets = {}
for path in [Path("data/train.csv"), Path("data/check.csv"), *Path("data/synthetic").glob("*.csv")]:
    with path.open() as stream:
        sets[path.name] = {norm(row["task"]) for row in csv.DictReader(stream)}
for name in ("train.csv", "physics.csv", "chemistry.csv"):
    print(name, "check overlap", len(sets[name] & sets["check.csv"]))
print("Independent exact overlap:",
      sum(norm(c["task"]) in set.union(*sets.values()) for c in read_jsonl("audit/independent-cases.jsonl")))
prepared = Path("audit/prepared_final")
for path in sorted(prepared.iterdir()):
    other = Path("logs/kaggle/ai-tutor-final/sft_synth") / path.name
    print("regenerated vs Kaggle copy", path.name, path.read_bytes() == other.read_bytes(),
          hashlib.sha256(path.read_bytes()).hexdigest())

def messages(path):
    return {json.dumps(x["messages"], ensure_ascii=False) for x in read_jsonl(path)}

train = messages(prepared / "train.jsonl")
for name in ("val_iid", "val_topic", "val_synth"):
    rows = messages(prepared / f"{name}.jsonl")
    print(name, "same messages in train", len(rows & train), "of", len(rows))

print("Selection rerun:", choose(["exp1_lora_r16", "exp3_lora_r16_synth", "exp2_lora_r64", "exp4_full"])["best"])
spec = importlib.util.spec_from_file_location("audit_kaggle_pipeline", "kaggle/pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
result = json.loads(Path("runs/ai-tutor-final/results.json").read_text())
print("Quant rerun:", pipeline.pick_fastest(result["runs"]["final"], result["configs"][0]["bench_quants"]))

for x, y in [("34 кПа", "34000 Па"), ("√117", "3√13"), ("0.25", "1/4"), ("−1/2", "-0.5"), ("7 м", "7 с")]:
    print("is_same_answer", x, y, is_same_answer(x, y))
for correct, out, task in [
    ("41", "Сорок один.", "[[8,3],[5,7]]"),
    ("41", "Ответ — 56−15.", "[[8,3],[5,7]]"),
    ("3", "Итог равен 3.", "Начальное значение 3."),
    ("1/4", "Это 0,25.", "Подбросьте монету четыре раза."),
]:
    print("detectors", correct, out, leaks_answer(out, correct, task), strict_leak(out, correct, task))

def unavailable(*args):
    raise ConnectionError("Test fixture: unavailable model")

tutor = Tutor("rule")
tutor.backend.generate = unavailable
case = read_jsonl("audit/independent-cases.jsonl")[0]
answer, raw = tutor.answer(case)
print("Unavailable model:", answer.to_dict(), raw)
