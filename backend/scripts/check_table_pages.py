"""Re-check the evidence pages that match only weakly because they sit on tables (A4.4).

For every evidence item whose snippet covers < 60% of its stated page's plain text (PyMuPDF scrambles
table text), compare that coverage with the same page's extracted tables (A4.1). Higher coverage on
the table rows means the table chunks carry the evidence in readable order.

The weak pages are picked with the word 4-gram test of check_evidence_pages. Many FinanceBench snippets
have their spaces stripped ("Cashandcashequivalents"), so word n-grams undercount on both sides. The
comparison therefore uses spacing-free character n-grams: letters and digits only, in reading order.

Usage (from backend/):  python -m scripts.check_table_pages   (needs scripts.extract_tables first)
"""

import re
import sys

from app.config import PAGES_DIR
from app.dataset import load_questions, read_jsonl
from app.ingest.parse_pdf import read_pages
from app.ingest.tables import render_rows
from scripts.check_evidence_pages import FOUND_THRESHOLD, coverage, ngrams
from scripts.extract_tables import TABLES_DIR


def table_text(items: list[dict]) -> str:
    return "\n".join("\n".join([it["caption"], *render_rows(it["rows"])]) for it in items if it["type"] == "table")


CHAR_N = 12  # long enough to pin a label or a number with its neighbour, short enough to survive cell breaks


def char_ngrams(text: str, n: int = CHAR_N) -> set[str]:
    s = re.sub(r"[^a-z0-9]", "", text.lower())
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def char_coverage(snippet: set, text: str) -> float:
    return len(snippet & char_ngrams(text)) / len(snippet) if snippet else 0.0


def main() -> int:
    weak = 0
    for q in load_questions():
        for ev in q["evidence"]:
            name, page = ev["doc_name"], ev["evidence_page_num"]
            snippet = ngrams(ev["evidence_text"])
            if len(snippet) < 3:
                continue
            text_cov = coverage(snippet, read_pages(PAGES_DIR / f"{name}.jsonl")[page]["text"])
            if text_cov >= FOUND_THRESHOLD:
                continue
            weak += 1
            chars = char_ngrams(ev["evidence_text"])
            text_cov = char_coverage(chars, read_pages(PAGES_DIR / f"{name}.jsonl")[page]["text"])
            tables = {r["page"]: r["items"] for r in read_jsonl(TABLES_DIR / f"{name}.jsonl")}
            tab_cov = char_coverage(chars, table_text(tables.get(page, [])))
            if page not in tables:
                verdict = "no table found"
            else:
                verdict = "table holds it" if tab_cov >= FOUND_THRESHOLD else "table misses it"
            print(f"{q['financebench_id']} {name} p{page}: page text {text_cov:.2f} -> tables {tab_cov:.2f}  {verdict}")
    print(f"{weak} weak evidence items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
