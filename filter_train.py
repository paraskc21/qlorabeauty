import json
import shutil
from collections import defaultdict
from pathlib import Path

from common import normalise

SPLITS = Path(__file__).resolve().parent / "data/splits"
TRAIN = SPLITS / "train.jsonl"
BACKUP = SPLITS / "train_before_filter.jsonl"
MAX_OVERLAP = 0.8
ORDINARY_WORD = 30   # a "brand" in more titles than this may be a normal word


def load(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def title(ex):
    return normalise(ex["text"].split("\n")[0])


def words(ex):
    return {w for w in title(ex).split() if not w.isdigit()}


# Always start from the original, so running this twice is safe.
if not BACKUP.exists():
    shutil.copy2(TRAIN, BACKUP)
train = load(BACKUP)
held_out = load(SPLITS / "val.jsonl") + load(SPLITS / "test.jsonl")

brands = {normalise(e["answer"]["brand"]) for e in held_out
          if e["answer"].get("brand")}
titles = [f" {title(e)} " for e in train]
hits = defaultdict(list)
for brand in brands:
    if len(brand) >= 3:
        for i, t in enumerate(titles):
            if f" {brand} " in t:
                hits[brand].append(i)

ordinary = {b: len(r) for b, r in hits.items() if len(r) > ORDINARY_WORD}
shared = {b: r for b, r in hits.items() if b not in ordinary}
brand_rows = {i for r in shared.values() for i in r}

held_words = [words(e) for e in held_out]
copy_rows = set()
for i, e in enumerate(train):
    w = words(e)
    if any(len(w & h) / max(1, len(w | h)) >= MAX_OVERLAP for h in held_words):
        copy_rows.add(i)

remove = brand_rows | copy_rows
kept = [e for i, e in enumerate(train) if i not in remove]
with TRAIN.open("w", encoding="utf-8") as f:
    for e in kept:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

print(f"Training products before:     {len(train):,}")
print(f"Removed for a shared brand:   {len(brand_rows):,}")
print(f"Removed as a near-copy:       {len(copy_rows):,}")
print(f"Training products after:      {len(kept):,}")

print("\nShared brands, largest first:")
for b, r in sorted(shared.items(), key=lambda x: -len(x[1]))[:25]:
    print(f"  {len(r):>4}  {b}")
print("\nNOT removed, look like ordinary words:")
for b, n in sorted(ordinary.items(), key=lambda x: -x[1]):
    print(f"  {n:>4}  {b}")