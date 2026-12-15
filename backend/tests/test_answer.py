"""Answer prompt tests. No real LLM calls."""

from app.llm import answer as answer_mod
from app.llm.client import LLMResult

CHUNKS = [
    {"doc_name": "3M_2018_10K", "page": 59, "text": "Purchases of PP&E (1,577)"},
    {"doc_name": "3M_2018_10K", "page": 60, "text": "Other text"},
]


def test_prompt_numbers_sources():
    p = answer_mod.build_prompt("What was capex?", CHUNKS)
    assert "[1] 3M_2018_10K\nPurchases of PP&E (1,577)" in p
    assert "[2] 3M_2018_10K" in p
    assert p.endswith("Question: What was capex?")


def test_citations_map_to_pages():
    cites = answer_mod.cited_chunks("$1,577 million [1]. See also 【1】[2] and [9].", CHUNKS)
    assert cites == [{"doc_name": "3M_2018_10K", "page": 59}, {"doc_name": "3M_2018_10K", "page": 60}]


def test_gpt_oss_line_range_citations_are_kept():
    text = "Capex was $1,577 million【1†L31-L38】 of $32,765 million【2†L1-L9】【1】, see [2, 1]."
    assert answer_mod.cited_chunks(text, CHUNKS) == [{"doc_name": "3M_2018_10K", "page": 59},
                                                     {"doc_name": "3M_2018_10K", "page": 60}]
    assert answer_mod.clean_citations(text) == "Capex was $1,577 million[1] of $32,765 million[2][1], see [2][1]."


def test_answer_text_shows_plain_citations(monkeypatch):
    monkeypatch.setattr(answer_mod, "complete",
                        lambda *a, **k: LLMResult(text="$1,577 million【1†L5-L9】.", model="m", cached=False,
                                                  latency_ms=1.0))
    a = answer_mod.answer("What was capex?", CHUNKS)
    assert a.text == "$1,577 million[1]." and a.citations == [{"doc_name": "3M_2018_10K", "page": 59}]


def test_answer_and_abstention(monkeypatch):
    replies = iter(["$1,577 million [1].", "Cannot answer."])
    monkeypatch.setattr(answer_mod, "complete",
                        lambda *a, **k: LLMResult(text=next(replies), model="m", cached=False, latency_ms=1.0))
    a = answer_mod.answer("What was capex?", CHUNKS)
    assert not a.abstained and a.citations == [{"doc_name": "3M_2018_10K", "page": 59}]
    b = answer_mod.answer("What was capex?", CHUNKS)
    assert b.abstained and b.citations == []


def test_no_chunks_abstains_without_llm_call():
    assert answer_mod.answer("Anything?", []).abstained
