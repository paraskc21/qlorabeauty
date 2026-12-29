import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/meta_All_Beauty.jsonl.gz"
OUT = ROOT / "data/sample_30000.jsonl"
SAMPLE_SIZE = 30_000
SEED = 42
KEEP = ["parent_asin", "title", "features", "description", "details",
        "store", "main_category", "categories", "price"]

if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Delete it first to resample.")

rng = random.Random(SEED)
sample, seen_ids = [], set()
total = duplicates = 0

with gzip.open(RAW, "rt", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        if total == 0:
            print("Real keys:", sorted(row))
            missing = set(KEEP) - set(row)
            if missing:
                raise SystemExit(f"Expected keys not found: {missing}")
        total += 1

        if row["parent_asin"] in seen_ids:
            duplicates += 1
        seen_ids.add(row["parent_asin"])

        small = {k: row.get(k) for k in KEEP}
        if len(sample) < SAMPLE_SIZE:
            sample.append(small)
        else:
            j = rng.randrange(total)
            if j < SAMPLE_SIZE:
                sample[j] = small

rng.shuffle(sample)
with OUT.open("w", encoding="utf-8") as f:
    for row in sample:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Products in file:       {total:,}  (expected about 112,600)")
print(f"Repeated parent_asin:   {duplicates:,}")
print(f"Products in the sample: {len(sample):,}")