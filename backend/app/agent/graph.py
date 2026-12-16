"""The agent (B5): a LangGraph graph around retrieval and the answer prompt.

    run_agent(question, cfg) -> AgentAnswer        # cfg = a whole eval config (retrieval + llm)

    route -> retrieve -> answer -> check --ok--------------------------> done
                           ^          |--numbers not in evidence / abstained, first time--> retry
                           |__________/   (rewrite the query, search again without the chunks seen)
                                      |--still failing after the retry--> abstain ("Cannot answer.")

- route (B5.1): numeric / narrative / multi-part (router.py).
- retrieve (B5.2): multi-part questions search once per sub-question, in parallel, all within the
  whole question's filings; results interleaved so every part keeps its evidence.
- answer (B5.3): numeric and multi-part questions may not do arithmetic themselves: the LLM writes
  ``CALC: <expression>`` lines, Python computes them (calc.py), then the LLM writes the answer
  with the results. Narrative questions are one plain answer call.
- check (B5.4): every number in the answer must be in a chunk, a calculator result or the question
  (selfcheck.py). One retry with a rewritten query (A5.2), then abstain (B5.5).
Every LLM call goes through app.llm (cached, retried on 429).
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import progress
from app.agent.calc import CalcError, calculate, format_result
from app.agent.router import route
from app.agent.selfcheck import unsupported_numbers
from app.llm.answer import (CANNOT_ANSWER, SYSTEM_PROMPT, build_prompt, cited_chunks, clean_citations,
                            is_abstention)
from app.llm.client import complete
from app.retrieval import filters as qfilters
from app.retrieval import search
from app.retrieval.rewrite import retrieve_retry

MAX_CHUNKS = 10  # multi-part questions and retries get more than top_k, but never more than this
MAX_RETRIES = 1
_CALC_LINE = re.compile(r"^\s*CALC:\s*(.+?)\s*$", re.MULTILINE)

CALC_SYSTEM = SYSTEM_PROMPT + """
5. Never do arithmetic yourself. If the answer needs any calculation, reply with only calculation lines,
   one per line, and nothing else: CALC: <expression>
   Use plain numbers copied from the sources (no units or % signs; a negative as -370), + - * / and
   parentheses, and avg(a, b, c) for averages. You will get the results and then write the answer."""
RESULTS_NOTE = """Calculator results (exact; use them and do not recompute):
{results}

Now write the final answer following the rules. Show each calculation briefly with its result."""


class State(TypedDict, total=False):
    question: str
    cfg: dict
    kind: str
    parts: list[str]
    filters: dict | None
    chunks: list[dict]
    text: str
    calcs: list[dict]
    unsupported: list[str]
    attempts: int
    abstained: bool
    usage: dict


@dataclass
class AgentAnswer:
    text: str
    abstained: bool
    citations: list[dict] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)
    kind: str = ""
    parts: list[str] = field(default_factory=list)
    calcs: list[dict] = field(default_factory=list)
    attempts: int = 0
    unsupported: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    cached: bool = True  # True only if every LLM call came from the cache


def _add_usage(usage: dict, input_tokens=0, output_tokens=0, cached=True) -> dict:
    return {"input_tokens": usage.get("input_tokens", 0) + (input_tokens or 0),
            "output_tokens": usage.get("output_tokens", 0) + (output_tokens or 0),
            "llm_calls": usage.get("llm_calls", 0) + 1,
            "cached": usage.get("cached", True) and cached}


def _llm(state: State, prompt: str, system: str) -> tuple[str, dict]:
    llm = state["cfg"].get("llm", {})
    r = complete(prompt, system=system, model=llm.get("model"), max_tokens=llm.get("max_tokens", 2048))
    return r.text, _add_usage(state.get("usage", {}), r.input_tokens, r.output_tokens, r.cached)


def _merge(lists: list[list[dict]], limit: int = MAX_CHUNKS) -> list[dict]:
    out, seen = [], set()
    for rank in zip_longest(*lists):
        for c in rank:
            if c and c["chunk_id"] not in seen:
                seen.add(c["chunk_id"])
                out.append(c)
    return out[:limit]


# --- nodes ---

def route_node(state: State) -> State:
    progress.emit("scope", "active", "Reading the question: a figure, an explanation or several parts?")
    r = route(state["question"], state["cfg"].get("llm", {}).get("model"))
    usage = state.get("usage", {})
    if r.usage:
        usage = _add_usage(usage, r.usage["input_tokens"], r.usage["output_tokens"], r.usage["cached"])
    rcfg = state["cfg"]["retrieval"]
    docs = qfilters.filter_docs(state["question"]) if rcfg.get("metadata_filter") else None
    kinds = {"numeric": "a figure", "narrative": "an explanation", "multi-part": f"{len(r.parts)} parts"}
    progress.emit("scope", "active", detail=f"The question asks for {kinds.get(r.kind, r.kind)}.")
    return {"kind": r.kind, "parts": r.parts, "filters": {"doc_names": docs} if docs else None,
            "usage": usage, "attempts": 0}


def retrieve_node(state: State) -> State:
    rcfg, flt = state["cfg"]["retrieval"], state.get("filters")
    queries = state.get("parts") or [state["question"]]
    first = search.retrieve(queries[0], rcfg, filters=flt)  # also loads the models once, before threads
    if len(queries) == 1:
        return {"chunks": first}
    with ThreadPoolExecutor(len(queries) - 1) as pool:
        # each thread reports progress like the first search (the listener lives in a context variable)
        jobs = [progress.run_in_context(search.retrieve, q, rcfg, filters=flt) for q in queries[1:]]
        rest = list(pool.map(lambda job: job(), jobs))
    return {"chunks": _merge([first, *rest])}


def answer_node(state: State) -> State:
    question, chunks = state["question"], state["chunks"]
    if not chunks:
        return {"text": CANNOT_ANSWER, "calcs": []}
    prompt = build_prompt(question, chunks)
    progress.emit("compose", "active", f"Using the {len(chunks)} selected passages to draft an answer with page citations.")
    if state["kind"] == "narrative":
        text, usage = _llm(state, prompt, SYSTEM_PROMPT)
        return {"text": text, "calcs": [], "usage": usage}

    text, usage = _llm(state, prompt, CALC_SYSTEM)
    expressions = _CALC_LINE.findall(text)
    if not expressions:
        return {"text": text, "calcs": [], "usage": usage}
    progress.emit("compose", "active", detail=f"Calculating in Python: {len(expressions)} "
                                              f"calculation{'s' if len(expressions) != 1 else ''}.")
    calcs = []
    for expr in expressions:
        try:
            calcs.append({"expression": expr, "value": calculate(expr)})
        except CalcError as e:
            calcs.append({"expression": expr, "error": str(e)})
    results = "\n".join(f"{c['expression']} = {format_result(c['value'])}" if "value" in c
                        else f"{c['expression']} = error ({c['error']})" for c in calcs)
    text, usage = _llm({**state, "usage": usage}, f"{prompt}\n\n{RESULTS_NOTE.format(results=results)}", SYSTEM_PROMPT)
    text = _CALC_LINE.sub("", text).strip() or CANNOT_ANSWER
    return {"text": text, "calcs": calcs, "usage": usage}


def check_node(state: State) -> State:
    if is_abstention(state["text"]):
        return {"abstained": True, "unsupported": []}
    sources = [c["text"] for c in state["chunks"]] + [state["question"]]
    values = [c["value"] for c in state.get("calcs", []) if "value" in c]
    bad = unsupported_numbers(state["text"], sources, values)
    progress.emit("compose", "active", detail="Checked every number in the draft against the passages: "
                                              + (f"{len(bad)} not found." if bad else "all found."))
    return {"abstained": False, "unsupported": bad}


def retry_node(state: State) -> State:
    cfg = state["cfg"]
    progress.emit("compose", "active", detail="Searching again with a rewritten question.")
    seen = [c["chunk_id"] for c in state["chunks"]]
    fresh = retrieve_retry(state["question"], cfg["retrieval"], seen=seen, filters=state.get("filters"),
                           model=cfg.get("llm", {}).get("model"))
    top_k = cfg["retrieval"].get("top_k", 5)
    return {"chunks": _merge([fresh[:top_k], state["chunks"][:top_k]]), "attempts": state.get("attempts", 0) + 1}


def abstain_node(state: State) -> State:
    progress.emit("compose", "active", detail="Still not supported by the passages: abstaining.")
    return {"text": CANNOT_ANSWER, "abstained": True}


def after_check(state: State) -> str:
    if not state["abstained"] and not state["unsupported"]:
        return "done"
    return "retry" if state.get("attempts", 0) < MAX_RETRIES else "abstain"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("route", route_node), ("retrieve", retrieve_node), ("answer", answer_node),
                     ("check", check_node), ("retry", retry_node), ("abstain", abstain_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_edge("route", "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges("check", after_check, {"done": END, "retry": "retry", "abstain": "abstain"})
    g.add_edge("retry", "answer")
    g.add_edge("abstain", END)
    return g.compile()


_GRAPH = None


def run_agent(question: str, cfg: dict) -> AgentAnswer:
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    s = _GRAPH.invoke({"question": question, "cfg": cfg, "usage": {}})
    usage = s.get("usage", {})
    abstained = s.get("abstained", False)
    text = clean_citations(s["text"])
    return AgentAnswer(
        text=text, abstained=abstained,
        citations=[] if abstained else cited_chunks(text, s["chunks"]),
        chunks=s["chunks"], kind=s["kind"], parts=s.get("parts", []), calcs=s.get("calcs", []),
        attempts=s.get("attempts", 0), unsupported=s.get("unsupported", []),
        input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
        llm_calls=usage.get("llm_calls", 0), cached=usage.get("cached", True),
    )
