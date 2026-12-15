"""Agent (B5): calculator, self-check, router, the graph end to end (fake LLM and search), faithfulness."""

import pytest

from app.agent import graph, router
from app.agent.calc import CalcError, calculate, format_result
from app.agent.selfcheck import unsupported_numbers
from app.llm.client import LLMResult
from eval import faithfulness as faith
from eval.make_table import to_markdown
from eval.run_eval import accuracy_by


# --- calculator (B5.3) ---

@pytest.mark.parametrize("expr,value", [
    ("(5363 - 4869) / 4869 * 100", (5363 - 4869) / 4869 * 100),
    ("1,577 / 32,765 * 100", 1577 / 32765 * 100),
    ("$1,577 + $3", 1580),
    ("avg(10, 20, 30)", 20),
    ("-370 * 2", -740),
    ("round(2.345, 2)", 2.35),
])
def test_calculate(expr, value):
    assert calculate(expr) == pytest.approx(value)


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "1/0", "2 ** 1000", "a + 1", "", "[1, 2]"])
def test_calculate_rejects(expr):
    with pytest.raises(CalcError):
        calculate(expr)


def test_format_result():
    assert format_result(1577.0) == "1577" and format_result(10.1458201) == "10.14582"


# --- self-check (B5.4) ---

SOURCE = "Purchases of property, plant and equipment (1,577) (1,373) Net sales 32,765 in 2018"


@pytest.mark.parametrize("answer,bad", [
    ("Capex was $1,577 million [1].", []),
    ("Capex was $1.6 billion [1].", []),             # scale + rounding
    ("Capex was 4.8% of sales [1].", []),             # calculator result 4.813...
    ("In FY2018, over 3 years [2].", []),             # years, small counts, citations ignored
    ("Capex was $1,612 million [1].", ["1,612"]),     # not in the evidence
    ("Margin of 37.5% [1].", ["37.5"]),
    ("Capex was $1,999 million [1].", ["1,999"]),     # a comma means an amount, not the year 1999
    ("Capex was $1.58bn【1†L3-L4】.", []),               # unit word + gpt-oss citation
    ("Capex was $1.57 billion [1].", []),             # converted: 0.5% slack
    ("Capex was 1.6 [1].", ["1.6"]),                  # no unit word: no thousand/million/billion jump
    ("Capex was $1,577,000 [1].", ["1,577,000"]),     # same
    ("Capex was 1,578 [1].", ["1,578"]),              # as written: must round to the evidence, no 0.5% slack
])
def test_unsupported_numbers(answer, bad):
    assert unsupported_numbers(answer, [SOURCE], extra=[1577 / 32765 * 100]) == bad


def test_percent_for_a_ratio_needs_a_percent_sign():
    assert unsupported_numbers("Margin was 4.8% [1].", ["capex/sales 0.048"]) == []
    assert unsupported_numbers("Margin was 4.8 [1].", ["capex/sales 0.048"]) == ["4.8"]
    assert unsupported_numbers("A ratio of 0.24 [1].", ["Gross margin 24.1%"]) == []


# --- router (B5.1, B5.2) ---

def test_router_parse():
    assert router.parse('{"kind": "numeric"}') == ("numeric", [])
    assert router.parse('think... {"kind": "multi-part", "parts": ["a?", "b?"]}') == ("multi-part", ["a?", "b?"])
    assert router.parse('{"kind": "multi-part", "parts": ["only one"]}') is None
    assert router.parse("no json") is None and router.parse('{"kind": "poem"}') is None


def test_router_falls_back_to_rules(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr(router, "complete", boom)
    assert router.route("What is the FY2018 capex for 3M?").kind == "numeric"
    assert router.route("Who are Boeing's primary customers?").kind == "narrative"


# --- the graph end to end ---

CFG = {"retrieval": {"top_k": 5, "metadata_filter": False}, "llm": {"model": "m", "max_tokens": 100}}


def chunk(i, text):
    return {"chunk_id": f"D::{i}", "doc_name": "3M_2018_10K", "page": i, "text": text}


class FakeLLM:
    """Replies by looking at the system prompt / prompt, records every call."""

    def __init__(self, route='{"kind": "numeric"}', answers=()):
        self.route, self.answers, self.calls = route, list(answers), []

    def __call__(self, prompt, *, system=None, model=None, max_tokens=512, **_):
        self.calls.append((system, prompt))
        text = self.route if system == router.SYSTEM else self.answers.pop(0)
        return LLMResult(text=text, model="m", cached=False, latency_ms=1.0, input_tokens=10, output_tokens=5)


@pytest.fixture
def fake(monkeypatch):
    def install(llm, chunks_by_query=None, retry_chunks=()):
        monkeypatch.setattr(router, "complete", llm)
        monkeypatch.setattr(graph, "complete", llm)
        searches = []

        def fake_retrieve(q, cfg, filters=None, exclude=None):
            searches.append(q)
            return (chunks_by_query or {}).get(q, [chunk(1, SOURCE)])

        monkeypatch.setattr(graph.search, "retrieve", fake_retrieve)
        monkeypatch.setattr(graph, "retrieve_retry", lambda *a, **k: list(retry_chunks))
        monkeypatch.setattr(graph, "_GRAPH", None)
        return searches
    return install


def test_numeric_question_uses_the_calculator(fake):
    llm = FakeLLM(answers=["CALC: 1577 / 32765 * 100", "Capex was 4.8% of net sales [1]."])
    fake(llm)
    a = graph.run_agent("What was 3M's FY2018 capex as a % of sales?", CFG)
    assert a.kind == "numeric" and not a.abstained and a.attempts == 0
    assert a.calcs[0]["value"] == pytest.approx(4.8130627)
    assert "1577 / 32765 * 100 = 4.813" in llm.calls[-1][1]  # results handed back to the LLM
    assert a.citations == [{"doc_name": "3M_2018_10K", "page": 1}]
    assert a.llm_calls == 3 and a.input_tokens == 30 and not a.cached


def test_narrative_question_is_one_answer_call(fake):
    llm = FakeLLM(route='{"kind": "narrative"}', answers=["3M sells to many industries [1]."])
    fake(llm)
    a = graph.run_agent("Who are 3M's customers?", CFG)
    assert a.kind == "narrative" and a.text.startswith("3M sells") and len(llm.calls) == 2
    assert graph.CALC_SYSTEM not in [s for s, _ in llm.calls]


def test_multi_part_searches_each_part_and_merges(fake):
    parts = ["What was 3M capex in FY2018?", "What were 3M net sales in FY2018?"]
    llm = FakeLLM(route='{"kind": "multi-part", "parts": %s}' % str(parts).replace("'", '"'),
                  answers=["Capex 1,577 and sales 32,765 [1][2]."])
    searches = fake(llm, {parts[0]: [chunk(1, "capex (1,577)")], parts[1]: [chunk(2, "sales 32,765")]})
    a = graph.run_agent("What were 3M's FY2018 capex and net sales?", CFG)
    assert sorted(searches) == sorted(parts) and [c["chunk_id"] for c in a.chunks] == ["D::1", "D::2"]
    assert not a.abstained and a.unsupported == []


def test_unsupported_number_retries_then_passes(fake):
    llm = FakeLLM(answers=["Capex was $1,612 million [1].", "Capex was $1,612 million [1]."])
    fake(llm, retry_chunks=[chunk(9, "Capital spending 1,612")])
    a = graph.run_agent("What was 3M's FY2018 capex?", CFG)
    assert a.attempts == 1 and not a.abstained and a.chunks[0]["chunk_id"] == "D::9"


def test_still_unsupported_after_retry_abstains(fake):
    llm = FakeLLM(answers=["Capex was $1,612 million [1].", "Capex was $1,999 million [1]."])
    fake(llm, retry_chunks=[chunk(9, "nothing useful")])
    a = graph.run_agent("What was 3M's FY2018 capex?", CFG)
    assert a.abstained and a.text == "Cannot answer." and a.citations == [] and a.attempts == 1


# --- faithfulness (B5.6) and the B4.2 breakdown ---

def test_faithfulness(monkeypatch):
    reply = '{"claims": [{"claim": "capex 1,577", "supported": true}, {"claim": "up 20%", "supported": false}]}'
    monkeypatch.setattr(faith, "complete", lambda *a, **k: LLMResult(text=reply, model="m", cached=True, latency_ms=0))
    score, usage = faith.faithfulness("q", "Capex 1,577, up 20% [1].", [chunk(1, SOURCE)])
    assert score == 0.5 and usage == {"input_tokens": 0, "output_tokens": 0}
    monkeypatch.setattr(faith, "complete", lambda *a, **k: LLMResult(text="garbled", model="m", cached=True, latency_ms=0))
    assert faith.faithfulness("q", "a", [chunk(1, SOURCE)])[0] is None


def test_accuracy_breakdown_and_table():
    rows = [{"question_type": "metrics-generated", "answer_kind": "numeric", "correct": True},
            {"question_type": "metrics-generated", "answer_kind": "numeric", "correct": False},
            {"question_type": "domain-relevant", "answer_kind": "text", "correct": True}]
    by_type = accuracy_by(rows, "question_type")
    assert by_type == {"domain-relevant": {"n": 1, "accuracy": 1.0}, "metrics-generated": {"n": 2, "accuracy": 0.5}}
    md = to_markdown([{"config": "x", "accuracy": 0.6, "by_question_type": by_type,
                       "by_answer_kind": accuracy_by(rows, "answer_kind")}])
    assert "| x | 1.000 (1) | 0.500 (2) | 0.500 (2) | 1.000 (1) |" in md
