import json
from pathlib import Path

from common import normalise

SPLITS = Path(__file__).resolve().parent / "data/splits"


def load(name):
    with (SPLITS / f"{name}.jsonl").open(encoding="utf-8") as f:
        titles = [json.loads(line)["text"].split("\n")[0] for line in f]
    return [(t, {w for w in normalise(t).split() if not w.isdigit()})
            for t in titles]


train = load("train")
for name in ["val", "test"]:
    best = []
    for title, words in load(name):
        score, match = max(
            ((len(words & w) / max(1, len(words | w)), t) for t, w in train),
            key=lambda x: x[0])
        best.append((score, title, match))
    best.sort(reverse=True)
    print(f"\n=== {name.upper()}: closest training title ===")
    for limit in [0.9, 0.8, 0.7]:
        print(f"{limit:.0%}+ of words shared: {sum(b[0] >= limit for b in best)}")
    for score, title, match in best[:5]:
        print(f"\n{score:.0%}\n  {name}: {title[:150]}\n  train: {match[:150]}")