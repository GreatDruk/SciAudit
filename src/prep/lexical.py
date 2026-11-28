"""Normalize PDF and TeX text for sequence and exact number checks."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

WORD = re.compile(r"[^\W_]+(?:\.\d+)?", re.UNICODE)
NUMBER = re.compile(
    r"(?<![^\W_])(?<![.^])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:e[-+]?\d+)?"
    r"(?:\s*%)?(?!\w|\.\d)",
    re.IGNORECASE,
)
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def normalized(text: str) -> str:
    text = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "^" + m[1].translate(SUPERSCRIPT), text
    )
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    return text.translate(str.maketrans("−–—’", "---'")).casefold()


def tokens(text: str) -> list[str]:
    text = normalized(text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"\\(?:begin|end)\{[^{}]*\}", " ", text)
    text = re.sub(r"\\(?:mathcal|mathrm|mathbf|text|overline|left|right)\b", "", text)
    text = text.replace(r"\%", "%")
    return WORD.findall(text)


def number_sequence(text: str) -> list[str]:
    text = (
        normalized(text)
        .replace(r"\%", "%")
        .replace(r"\times", "×")
        .replace(r"\cdot", "·")
    )
    text = re.sub(r"\\(?:pm|mp)(?![a-z])", "±", text)
    text = re.sub(r"(?<=\w)\$\^\{?\d+\}?\$", "", text)
    text = re.sub(r"\$(?=\s*%)(?!\$)", "", text)
    text = re.sub(r"\b[a-z]+(?:-[a-z]+)*-\d[\w.-]*", " ", text)
    text = re.sub(
        r"(?<=\d)\s*[×·x]\s*10\s*"
        r"(?:\^\s*(?:\{\s*([+-]?\d+)\s*\}|([+-]?\d+))|([+-]\d+))",
        lambda m: f"e{int(m[1] or m[2] or m[3])}",
        text,
    )
    return [re.sub(r"\s+", "", match[0]) for match in NUMBER.finditer(text)]


def numbers(text: str) -> Counter[str]:
    return Counter(number_sequence(text))
