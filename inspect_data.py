import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data/sample_30000.jsonl"
CANDIDATES = ["Brand", "Color", "Material", "Item Form", "Scent"]
MISSING = {"", "none", "null", "nan", "n/a", "na", "unknown"}


def to_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(to_text(v) for v in value).strip()
    text = str(value).strip()
    return "" if text.lower() in MISSING else text


def get_details(row):
    d = row["details"]
    if isinstance(d, str):
        try:
            d = json.loads(d)
        except json.JSONDecodeError:
            return {}
    return d if isinstance(d, dict) else {}


def normalise(text):
    return re.sub(r"\s+", " ", html.unescape(text)).strip().lower()


def appears_in(value, text):
    # Whole words only, so "tan" does not match "titanium".
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


with SAMPLE.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
n = len(rows)

print(f"\n=== A. EMPTY FIELDS ({n:,} products) ===")
for name in ["title", "features", "description", "store", "price", "categories"]:
    empty = sum(not to_text(r[name]) for r in rows)
    print(f"{name:<14}{empty / n:>7.1%} empty")
no_details = sum(not get_details(r) for r in rows)
print(f"{'details':<14}{no_details / n:>7.1%} empty")

print("\n=== B. INPUT TEXT ===")
raw_texts = [
    " ".join(to_text(r[k]) for k in ["title", "features", "description"])
    for r in rows
]
texts = [normalise(t) for t in raw_texts]
lengths = sorted(len(t) for t in texts)
for p in [5, 25, 50, 75, 95, 99]:
    print(f"{p:>3}th percentile: {lengths[int((n - 1) * p / 100)]:>7,} characters")
print(f"Longest:         {lengths[-1]:>7,} characters")
with_html = sum(bool(re.search(r"</?[a-zA-Z][^>]*>", t)) for t in raw_texts)
print(f"Contain HTML tags: {with_html / n:.1%}")
print(f"Exact repeats of another product's text: {n - len(set(texts)):,}")

print("\n=== C. DETAILS FIELDS (top 30) ===")
filled, in_text = Counter(), Counter()
values = defaultdict(Counter)
for row, text in zip(rows, texts):
    for key, value in get_details(row).items():
        value = normalise(to_text(value))
        if not value:
            continue
        filled[key] += 1
        in_text[key] += appears_in(value, text)
        values[key][value] += 1

print(f"{'field':<32}{'filled':>8}{'in text':>9}{'distinct':>10}  common values")
for key, count in filled.most_common(30):
    common = ", ".join(v[:20] for v, _ in values[key].most_common(3))
    print(f"{key[:31]:<32}{count / n:>8.1%}{in_text[key] / count:>9.1%}"
          f"{len(values[key]):>10,}  {common}")

print(f"\n=== D. USABLE PRODUCTS, using {CANDIDATES} ===")
per_row = [
    sum(bool(to_text(get_details(r).get(k))) for k in CANDIDATES) for r in rows
]
for k in range(1, len(CANDIDATES) + 1):
    print(f"At least {k} field(s) filled: {sum(c >= k for c in per_row):,}")

print("\n=== E. THREE PRODUCTS (text cut to 500 characters for display) ===")
for row, text in list(zip(rows, raw_texts))[:3]:
    print("\nTEXT:   ", text[:500])
    print("DETAILS:", json.dumps(get_details(row), ensure_ascii=False)[:500])