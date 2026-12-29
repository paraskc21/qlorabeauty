import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import normalise

ROOT = Path(__file__).resolve().parent
IN = ROOT / "data/examples.jsonl"
OUT_DIR = ROOT / "data/splits"
REVIEW = OUT_DIR / "test_review.csv"
FIELDS = ["brand", "material", "item_form", "hair_type", "color"]
MIN_FIELDS = 2
TRAIN_SIZE = 8_000
SIZES = {"test": 1_000, "val": 500}
MAX_PER_BRAND = 10
REVIEW_PRODUCTS = 100
SEED = 42

if REVIEW.exists():
    raise SystemExit(f"{REVIEW} exists and may hold your hand checks. "
                     "Move or delete it before making new splits.")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def group_of(ex):
    return ex["brand_group"] or "id:" + ex["id"]


def template(ex):
    """The title without numbers, to spot size and pack variants."""
    title = normalise(ex["text"].split("\n")[0])
    title = " ".join(re.sub(r"\d+", " ", title).split())
    return title or "id:" + ex["id"]


with IN.open(encoding="utf-8") as f:
    examples = [json.loads(line) for line in f]
examples = [e for e in examples if len(e["answer"]) >= MIN_FIELDS]

groups = defaultdict(list)
for e in examples:
    groups[group_of(e)].append(e)

rng = random.Random(SEED)
names = sorted(groups)
rng.shuffle(names)

splits = {"train": [], "val": [], "test": []}
unused = Counter()
for name in names:
    members = groups[name]
    rng.shuffle(members)
    target = next((s for s in SIZES if len(splits[s]) < SIZES[s]), "train")
    if target != "train":
        unused["over the brand limit"] += max(0, len(members) - MAX_PER_BRAND)
        members = members[:MAX_PER_BRAND]
    splits[target].extend(members)

for s, size in SIZES.items():
    unused["over the split size"] += max(0, len(splits[s]) - size)
    splits[s] = splits[s][:size]

# Remove near-copies, always protecting the test set first.
blocked = {template(e) for e in splits["test"]}
for s in ["val", "train"]:
    before = len(splits[s])
    splits[s] = [e for e in splits[s] if template(e) not in blocked]
    unused[f"near-copies removed from {s}"] = before - len(splits[s])
    blocked |= {template(e) for e in splits[s]}

for s in splits:
    rng.shuffle(splits[s])
unused["spare training rows"] = max(0, len(splits["train"]) - TRAIN_SIZE)
splits["train"] = splits["train"][:TRAIN_SIZE]

# Stop if anything is shared between splits.
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    for label, key in [("id", lambda e: e["id"]), ("brand", group_of),
                       ("title", template)]:
        shared = {key(e) for e in splits[a]} & {key(e) for e in splits[b]}
        if shared:
            raise SystemExit(f"LEAK: {len(shared)} shared {label}(s) in {a}/{b}")
print("No shared ids, brands or titles between splits.")

for s, items in splits.items():
    with (OUT_DIR / f"{s}.jsonl").open("w", encoding="utf-8") as f:
        for e in items:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

with REVIEW.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["n", "id", "field", "our_answer", "corrected", "text"])
    n = 0
    for e in splits["test"][:REVIEW_PRODUCTS]:
        for field, value in e["answer"].items():
            n += 1
            writer.writerow([n, e["id"], field,
                             "NULL" if value is None else value, "", e["text"]])

print(f"\nExamples with {MIN_FIELDS}+ fields: {len(examples):,}")
for s, items in splits.items():
    brands = len({group_of(e) for e in items})
    all_null = sum(all(v is None for v in e["answer"].values()) for e in items)
    print(f"\n{s.upper()}: {len(items):,} products, {brands:,} brands, "
          f"{all_null:,} with every answer null")
    for field in FIELDS:
        asked = [e["answer"][field] for e in items if field in e["answer"]]
        nulls = sum(v is None for v in asked)
        print(f"  {field:<10} found {len(asked) - nulls:>6,}   null {nulls:>6,}")

print("\nNot used:")
for reason, count in unused.items():
    print(f"  {reason:<34}{count:>6,}")
print(f"\nQuestions to check by hand: {n}")