"""Numeric self-check (B5.4): every number in the answer must come from the evidence.

A number in the answer is supported if it matches (after rounding to the precision it is written
with, or within 0.5%) a number in a retrieved chunk, a calculator result or the question, as written
or as a ratio for a percent. A thousand/million/billion apart ("$1.6 billion" vs "1,577" million)
counts only when a unit word follows the number in the answer, and a percent for a ratio
("4.8%" vs 0.048) only when "%" follows it. Ignored: citation markers [n], years 1990-2039 written as 4 plain digits and whole numbers below 13 (counts,
"Q2", "Item 7").
"""

import re

from app.llm.answer import CITATION

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
# A scale is only tried when the answer says so right after the number: "$1.6 billion" may come from
# "1,577" (in millions), "4.8%" from a ratio 0.048. A bare "1,612" must match a number as written;
# trying every scale for every number let ~10-30% of made-up numbers through on real chunks.
_SCALE_WORD = re.compile(r"\s*(?:thousand|million|billion|trillion|bn|mn|[kmb])\b", re.IGNORECASE)
_PERCENT = re.compile(r"\s*(?:%|percent\b|per\s+cent\b)", re.IGNORECASE)
_PLAIN_SCALES = (1, 100)  # as written, or a ratio written for a percent in the evidence (0.243 vs 24.3%)
_UNIT_SCALES = (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9)
_PERCENT_SCALES = (0.01,)
REL_TOLERANCE = 0.005


def _scan(text: str) -> list[tuple[float, int, str, tuple[float, ...]]]:
    """(value, decimals written, as written, scales allowed by the words after it) of each number."""
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group().rstrip(",").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        rest = text[m.end():m.end() + 16]
        scales = _PLAIN_SCALES
        if _SCALE_WORD.match(rest):
            scales += _UNIT_SCALES
        if _PERCENT.match(rest):
            scales += _PERCENT_SCALES
        out.append((value, len(raw.split(".")[1]) if "." in raw else 0, m.group().rstrip(","), scales))
    return out


def numbers(text: str) -> list[tuple[float, int, str]]:
    """(value, decimals written, as written) of each unsigned number in ``text``."""
    return [(value, decimals, raw) for value, decimals, raw, _ in _scan(text)]


def _ignored(value: float, decimals: int, raw: str) -> bool:
    year = raw.isdigit() and len(raw) == 4 and 1990 <= value <= 2039  # "2018", but not "1,999"
    return decimals == 0 and (value < 13 or year)


def _supported(value: float, decimals: int, evidence: list[float], scales: tuple[float, ...] = _PLAIN_SCALES) -> bool:
    half_step = 0.5 * 10 ** -decimals  # "24.3" stands for anything in [24.25, 24.35]
    for e in evidence:
        for s in scales:
            target = e / s
            diff = abs(value - target)
            # The 0.5% slack is for converted numbers only ("$1.57 billion" for 1,577 million);
            # a number as written must round to the evidence.
            if diff <= half_step + 1e-9 or (s != 1 and diff <= REL_TOLERANCE * target):
                return True
    return False


def unsupported_numbers(answer: str, sources: list[str], extra: list[float] = ()) -> list[str]:
    """Numbers in ``answer`` found in none of ``sources`` or ``extra`` (calculator results), as written."""
    evidence = [v for text in sources for v, _, _ in numbers(text)] + [abs(x) for x in extra]
    return [raw for value, decimals, raw, scales in _scan(CITATION.sub(" ", answer))
            if not _ignored(value, decimals, raw) and not _supported(value, decimals, evidence, scales)]
