"""Citation viewer: filing labels, passage finding, and the /filings endpoints."""

import pytest
from fastapi.testclient import TestClient

from app import config
from app.api import filings, main
from app.api.filings import _Word, best_span, line_boxes, visual_lines

JNJ = "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30"
HAS_JNJ = (config.PDF_DIR / f"{JNJ}.pdf").exists()


def page(*lines: str, gap_before: dict[int, float] | None = None) -> list[_Word]:
    """Words laid out like a PDF page: one printed line per string, 12 pt apart (more where gap_before says)."""
    words, y = [], 0.0
    for i, line in enumerate(lines):
        y += 12 + (gap_before or {}).get(i, 0)
        x = 10.0
        for t in line.split():
            words.append(_Word(x, y, x + 6 * len(t), y + 10, t))
            x += 6 * len(t) + 4
    return visual_lines(words)


def text(span: list[_Word]) -> str:
    return " ".join(w.text for w in span)


def test_clause_with_the_number_across_a_line_break():
    words = page("As a result, Johnson & Johnson will now present its Consumer Health",
                 "results as discontinued operations, including a gain of approximately $20 billion in the third quarter of",
                 "2023. The Company maintains its dividend.")
    span = best_span(words, "Approximately $20 billion. [1]", "What gain did J&J report from the separation?")
    assert text(span) == "including a gain of approximately $20 billion in the third quarter of 2023."
    assert len(line_boxes(span)) == 2  # one box per printed line


def test_table_row_stays_whole():
    words = page("Cash Flows from Investing Activities",
                 "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420)",
                 "Proceeds from sale of PP&E and other assets 262 49 58", gap_before={1: 8})
    span = best_span(words, "Capital expenditures were $1,577 million [1].", "What was 3M's FY2018 capex?")
    assert text(span) == "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420)"


def test_text_claim_picks_the_sentence():
    words = page("Revenue grew in all segments. The Company maintains its quarterly dividend of $1.19 per share.",
                 "Other matters are described below.")
    span = best_span(words, "The company maintains its quarterly dividend [1].")
    assert text(span) == "The Company maintains its quarterly dividend of $1.19 per share."


def test_no_highlight_when_the_number_is_not_on_the_page():
    words = page("Net sales were $32,765 million in 2018.")
    assert best_span(words, "Capex was $1,577 million [1].", "capex net sales") == []
    assert best_span(words, "Gross margin is not relevant for a bank [1].") == []


def test_labels():
    info = filings.filing_info(JNJ, with_pages=False)
    assert (info["company"], info["form"], info["date"], info["date_short"]) == \
           ("Johnson & Johnson", "Form 8-K", "August 30, 2023", "Aug 30, 2023")
    assert filings.filing_info("BESTBUY_2024Q2_10Q", with_pages=False)["date"] == "Q2 2024"
    assert filings.filing_info("3M_2018_10K", with_pages=False)["form"] == "Form 10-K"


@pytest.mark.parametrize("name", ["../secrets", "..", "nope_2020_10K", "a/b"])
def test_unknown_or_unsafe_names_are_404(name):
    r = TestClient(main.app).get(f"/filings/{name}")
    assert r.status_code == 404


@pytest.mark.skipif(not HAS_JNJ, reason="needs data/pdfs (python -m scripts.download_data)")
def test_filing_endpoints_on_a_real_8k():
    client = TestClient(main.app)
    info = client.get(f"/filings/{JNJ}").json()
    assert info["company"] == "Johnson & Johnson" and info["n_pages"] == 27

    img = client.get(f"/filings/{JNJ}/pages/3/image?scale=1")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png" and img.content[:4] == b"\x89PNG"
    assert client.get(f"/filings/{JNJ}/pages/99/image").status_code == 404

    r = client.post(f"/filings/{JNJ}/pages/3/passage",
                    json={"claim": "Approximately $20 billion. [1]",
                          "question": "What gain did Johnson & Johnson report from the Consumer Health separation?"})
    body = r.json()
    assert body["text"] == "including a gain of approximately $20 billion in the third quarter of 2023."
    assert len(body["boxes"]) == 2 and body["width"] > 500

    pdf = client.get(f"/filings/{JNJ}/pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"].startswith("inline")
