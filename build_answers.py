import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import clean_text, match_status, normalise

ROOT = Path(__file__).resolve().parent
IN = ROOT / "data/clean.jsonl"
OUT = ROOT / "data/examples.jsonl"
FIELDS = {"Brand": "brand", "Material": "material", "Item Form": "item_form",
          "Hair Type": "hair_type", "Color": "color"}
VAGUE = {"all", "all hair types", "generic", "unbranded", "no brand", "other",
         "not applicable", "does not apply", "as shown", "as pictured",
         "material", "color", "hair"}
# If we were about to answer null, these words mean the text may hold an answer.
HINTS = {
    "material": {"made of", "made from", "made with", "alloy", "fabric",
                 "velvet", "satin", "silk", "leather", "wood", "wooden", "steel"},
    "item_form": {"mist", "wash", "soap", "balm", "oil", "wipes", "lacquer"},
    "hair_type": {"wave", "waves", "twist", "twists", "curl", "curls", "loose",
                  "kinky", "coily", "yaki", "afro"},
    "color": {"nude", "blonde", "brunette", "natural color"},
}
BLACK_PEOPLE = re.compile(
    r"\bblack(?=\s+(?:women|woman|men|man|girls?|boys?|ladies|females?|people)\b)",
    re.IGNORECASE)
MAX_VALUE_CHARS = 60
COMMON = 5
RARE = 2
SHOW = {"absent": 4, "found": 3}
STATUSES = ["found", "absent", "partial", "conflict", "wrong_field", "unusable"]


def usable(value):
    simple = normalise(value)
    return (len(simple) >= 2 and simple not in VAGUE
            and len(value) <= MAX_VALUE_CHARS)


with IN.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

# Pass 1: learn which values are normal for each field.
counts = {name: Counter() for name in FIELDS.values()}
for row in rows:
    for source, name in FIELDS.items():
        value = clean_text(row["details"].get(source))
        if value and usable(value):
            counts[name][normalise(value)] += 1

others = [n for n in FIELDS.values() if n != "brand"]
signals = {
    n: {v for v, c in counts[n].items() if c >= COMMON and len(v) >= 3} | HINTS[n]
    for n in others
}
known_brands = {b for b, c in counts["brand"].items() if c >= 2 and len(b) >= 3}


def in_wrong_field(name, value):
    v = normalise(value)
    return (name != "brand" and counts[name][v] <= RARE
            and any(counts[o][v] >= COMMON for o in others if o != name))


def title_starts_with_brand(row):
    title = row["text"].split("\n")[0]
    if "®" in title or "(r)" in title.lower():
        return True
    first = re.sub(r"[^A-Za-z]", "", title.split()[0])
    if len(first) >= 4 and first.isupper() and not title.isupper():
        return True
    words = normalise(title).split()
    return any(" ".join(words[:k]) in known_brands for k in range(1, 5))


def text_disagrees(name, row):
    """The listed value is absent. Does the text offer a different one?"""
    if name == "brand":
        store = row["store"]
        if normalise(store) and match_status(store, row["text"]) != "absent":
            return True
        return title_starts_with_brand(row)
    text = f" {normalise(row['text'])} "
    return any(f" {v} " in text for v in signals[name])


def get_status(name, value, row):
    if not usable(value):
        return "unusable"
    if in_wrong_field(name, value):
        return "wrong_field"
    status = match_status(value, row["text"])
    if name == "color" and status == "found":
        without_people = BLACK_PEOPLE.sub(" ", row["text"])
        if match_status(value, without_people) != "found":
            return "conflict"
    if status == "absent" and text_disagrees(name, row):
        return "conflict"
    return status


# Pass 2: build the answers.
stats = defaultdict(Counter)
checks = defaultdict(list)
examples = []

for row in rows:
    answer = {}
    for source, name in FIELDS.items():
        value = clean_text(row["details"].get(source))
        if not value:
            continue
        status = get_status(name, value, row)
        stats[name][status] += 1
        checks[(status, name)].append((value, row["text"]))
        if status == "found":
            answer[name] = value
        elif status == "absent":
            answer[name] = None

    if answer:
        brand = clean_text(row["details"].get("Brand")) or row["store"]
        examples.append({"id": row["id"], "text": row["text"],
                         "brand_group": normalise(brand), "answer": answer})

with OUT.open("w", encoding="utf-8") as f:
    for ex in examples:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print("=== A. ANSWERS PER FIELD (absent = null) ===")
print(f"{'field':<11}" + "".join(f"{s:>12}" for s in STATUSES))
for name in FIELDS.values():
    print(f"{name:<11}" + "".join(f"{stats[name][s]:>12,}" for s in STATUSES))

print("\n=== B. EXAMPLES ===")
for k in range(1, len(FIELDS) + 1):
    print(f"At least {k} field(s): {sum(len(e['answer']) >= k for e in examples):,}")
all_null = sum(all(v is None for v in e["answer"].values()) for e in examples)
print(f"Every answer is null: {all_null:,}")
print(f"No brand or store: {sum(not e['brand_group'] for e in examples):,}")

print("\n=== C. CHECK THESE BY HAND ===")
rng = random.Random(44)
for status, how_many in SHOW.items():
    for name in FIELDS.values():
        pool = checks[(status, name)]
        for value, text in rng.sample(pool, min(how_many, len(pool))):
            shown = text if len(text) <= 400 else text[:400] + " [CUT FOR DISPLAY]"
            print(f"\n[{status.upper()}] {name} = {value!r}\n{shown}")