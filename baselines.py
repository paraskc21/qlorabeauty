import json
from collections import Counter
from pathlib import Path

from common import normalise
from prompts import answer_json, build_messages
from scoring import FIELDS, print_report, score

ROOT = Path(__file__).resolve().parent


def load(name):
    with (ROOT / f"data/splits/{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def first_word(ex):
    words = normalise(ex["text"].split("\n")[0]).split()
    return words[0] if words else ""


train, val = load("train"), load("val")
known = {f: Counter() for f in FIELDS}
not_brands = set()
for ex in train:
    for field, value in ex["answer"].items():
        if value is not None:
            known[field][normalise(value)] += 1
    if "brand" in ex["answer"] and ex["answer"]["brand"] is None:
        not_brands.add(first_word(ex))


def lookup(ex):
    text = f" {normalise(ex['text'])} "
    answer = {}
    for field in ex["answer"]:
        if field == "brand":
            word = first_word(ex)
            answer[field] = None if word in not_brands else word
            continue
        hits = [v for v, c in known[field].items() if c >= 2 and f" {v} " in text]
        answer[field] = max(
            hits, key=lambda v: (len(v.split()), known[field][v]), default=None)
    return json.dumps(answer, ensure_ascii=False)


print("=== ONE PROMPT ===")
for m in build_messages(val[0]):
    print(f"[{m['role']}]\n{m['content']}\n")
print("[expected answer]\n" + answer_json(val[0]))

runs = {
    "Perfect answers (must be 100%)": [answer_json(e) for e in val],
    "Always null": [json.dumps({k: None for k in e["answer"]}) for e in val],
    "Lookup": [lookup(e) for e in val],
}
results = {name: score(val, outputs) for name, outputs in runs.items()}
for name, result in results.items():
    print_report(name, result)

out = ROOT / "data/baseline_scores_val.json"
out.write_text(json.dumps(results, indent=2), encoding="utf-8")