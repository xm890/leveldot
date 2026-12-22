"""Extract numeric GSM8K answers for strict scoring and an optional fallback."""

import re
from decimal import Decimal, InvalidOperation


def predict(text):
    text = re.split(r"\n(?:Question|Q):", text, 1)[0]
    strict = re.findall(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)", text)
    loose = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if strict:
        return strict[0], strict[0]
    return None, loose[-1] if loose else None


def number(s):
    if not s:
        return None
    try:
        return Decimal(s.replace(",", "").replace("$", "").strip())
    except InvalidOperation:
        return None
