import json
from collections import Counter, defaultdict

from common import normalise

FIELDS = ["brand", "material", "item_form", "hair_type", "color"]
NULL_WORDS = {"", "null", "none", "n/a", "na", "nan", "unknown",
              "not specified", "not mentioned", "not provided"}


def parse_output(output):
    """Return (answer or None, whether the reply was only JSON)."""
    text = output.strip()
    start = text.find("{")
    while start != -1:
        try:
            obj, end = json.JSONDecoder().raw_decode(text[start:])
            return obj, start == 0 and end == len(text)
        except ValueError:
            start = text.find("{", start + 1)
    return None, False


def to_value(value):
    if value is None:
        return None
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value if v is not None)
    value = str(value).strip()
    return None if value.lower() in NULL_WORDS else value


def judge(gold, answer, field):
    if answer is None or field not in answer:
        return "no answer"
    value = to_value(answer[field])
    if gold is None:
        return "exact" if value is None else "invented"
    if value is None:
        return "missed"
    g, v = normalise(gold), normalise(value)
    if g == v:
        return "exact"
    if v and (f" {v} " in f" {g} " or f" {g} " in f" {v} "):
        return "close"
    return "wrong"


def score(examples, outputs):
    if len(examples) != len(outputs):
        raise ValueError(f"{len(examples)} examples, {len(outputs)} outputs")
    counts = defaultdict(Counter)
    clean = 0
    for ex, output in zip(examples, outputs):
        answer, only_json = parse_output(output)
        clean += only_json
        for field, gold in ex["answer"].items():
            kind = "null" if gold is None else "found"
            verdict = judge(gold, answer, field)
            for name in (field, "ALL"):
                counts[(name, kind)][verdict] += 1

    result = {"clean_json": clean / len(examples), "fields": {}}
    for name in FIELDS + ["ALL"]:
        found, null = counts[(name, "found")], counts[(name, "null")]
        nf, nn = max(1, found.total()), max(1, null.total())
        result["fields"][name] = {
            "found_n": found.total(), "exact": found["exact"] / nf,
            "exact_or_close": (found["exact"] + found["close"]) / nf,
            "missed": found["missed"] / nf,
            "null_n": null.total(), "null_correct": null["exact"] / nn,
            "balanced": (found["exact"] / nf + null["exact"] / nn) / 2,
        }
    return result


def print_report(title, result):
    print(f"\n=== {title} ===  clean JSON: {result['clean_json']:.1%}")
    print(f"{'field':<11}{'found n':>8}{'exact':>8}{'+close':>8}{'missed':>8}"
          f"{'null n':>8}{'null ok':>9}{'BALANCED':>10}")
    for name, r in result["fields"].items():
        print(f"{name:<11}{r['found_n']:>8,}{r['exact']:>8.1%}"
              f"{r['exact_or_close']:>8.1%}{r['missed']:>8.1%}"
              f"{r['null_n']:>8,}{r['null_correct']:>9.1%}{r['balanced']:>10.1%}")


if __name__ == "__main__":
    assert parse_output('{"brand": null}') == ({"brand": None}, True)
    assert parse_output('Sure! {"brand": "A"}') == ({"brand": "A"}, False)
    assert parse_output("no json") == (None, False)
    assert judge("Human Hair", {"material": "human hair"}, "material") == "exact"
    assert judge("Human Hair", {"material": "100% human hair"}, "material") == "close"
    assert judge("Silk", {"material": "Cotton"}, "material") == "wrong"
    assert judge("Silk", {"material": None}, "material") == "missed"
    assert judge(None, {"material": "Silk"}, "material") == "invented"
    assert judge(None, {"material": "None"}, "material") == "exact"
    assert judge(None, {}, "material") == "no answer"
    print("Scoring checks passed.")