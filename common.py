import html
import re
import unicodedata

MISSING = {"", "none", "null", "nan", "n/a", "na", "unknown"}
FILLER = {"and", "the", "for", "with"}


def clean_text(value):
    """Tidy text for the model to read. Keeps capitals and punctuation."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(p for p in (clean_text(v) for v in value) if p)
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub(r"\s+", " ", text).strip()
    return "" if text.lower() in MISSING else text


def normalise(text):
    """Simplify text for comparing only. The model never sees this."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"['’`]", "", text.replace("&", " and "))
    text = re.sub(r"[\W_]+", " ", text)
    return re.sub(r"\bgrey\b", "gray", text).strip()


def match_status(value, text):
    """Return 'found', 'partial' or 'absent'."""
    v, t = normalise(value), normalise(text)
    if f" {v} " in f" {t} ":
        return "found"
    words = set(t.split())
    for token in v.split():
        if len(token) < 3 or token in FILLER:
            continue
        for w in words:
            if w == token:
                return "partial"
            if min(len(w), len(token)) >= 4 and (
                w.startswith(token) or token.startswith(w)
            ):
                return "partial"
    joined = v.replace(" ", "")
    if len(joined) >= 4 and joined in t.replace(" ", ""):
        return "partial"
    return "absent"