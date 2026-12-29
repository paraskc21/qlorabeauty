import json
from collections import Counter
from pathlib import Path

from common import clean_text, normalise

ROOT = Path(__file__).resolve().parent
IN = ROOT / "data/sample_30000.jsonl"
OUT = ROOT / "data/clean.jsonl"
MIN_CHARS = 20
MAX_CHARS = 4_000

counts, seen, kept = Counter(), set(), []

with IN.open(encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        counts["start"] += 1

        parts = [clean_text(row[k]) for k in ["title", "features", "description"]]
        text = "\n".join(p for p in parts if p)

        details = row["details"]
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except json.JSONDecodeError:
                details = {}
        if not isinstance(details, dict) or not details:
            counts["dropped: no details"] += 1
            continue
        if len(text) < MIN_CHARS:
            counts["dropped: too short"] += 1
            continue
        if len(text) > MAX_CHARS:
            counts["dropped: too long"] += 1
            continue

        key = normalise(text)
        if key in seen:
            counts["dropped: duplicate text"] += 1
            continue
        seen.add(key)

        kept.append({"id": row["parent_asin"], "text": text,
                     "store": clean_text(row["store"]), "details": details})

with OUT.open("w", encoding="utf-8") as f:
    for row in kept:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

for name, count in counts.items():
    print(f"{name:<26}{count:>8,}")
print(f"{'kept':<26}{len(kept):>8,}")