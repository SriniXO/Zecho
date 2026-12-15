"""Answer prompt (B2.3): answer only from the retrieved chunks, cite them, or abstain.

Chunks are shown to the LLM as numbered sources [1]..[k]; the LLM cites those numbers and the
code maps them back to (doc_name, page). The LLM never has to copy page numbers, so a citation
cannot point at a page that was not retrieved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.llm.client import complete

CANNOT_ANSWER = "Cannot answer."
# [1], [2, 3]; gpt-oss sometimes writes 【1】 or 【1†L31-L38】 (source number, then a line range).
CITATION = re.compile(r"[\[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】\n]*)?[\]】]")

SYSTEM_PROMPT = f"""You are the Zecho assistant. You answer questions about SEC filings
(10-K, 10-Q, 8-K and earnings releases) using only the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge.
2. Cite the source number after every fact, like [1] or [2][3].
3. Give the direct answer first, with units (for example "$1,577 million" or "24.3%"), then at most
   three sentences of explanation. Show any calculation briefly.
4. If the sources do not contain enough information, reply exactly: {CANNOT_ANSWER}
5. If the user asks who you are or what you do, reply politely in one or two sentences: you are the
   Zecho assistant, you answer questions about SEC filings with page citations, and you say so
   when the filings do not contain the answer. Do not cite sources or use rule 4 for this reply."""


@dataclass
class Answer:
    text: str
    abstained: bool
    citations: list[dict] = field(default_factory=list)  # [{"doc_name", "page"}], page is 0-based
    model: str = ""
    cached: bool = False
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None


def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(f"[{i}] {c['doc_name']}\n{c['text']}" for i, c in enumerate(chunks, 1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def _numbers(group: str) -> list[int]:
    return [int(n) for n in group.split(",")]


def cited_chunks(text: str, chunks: list[dict]) -> list[dict]:
    """The (doc_name, page) of each source the answer cites, in order of first citation."""
    out: list[dict] = []
    for group in CITATION.findall(text):
        for n in _numbers(group):
            i = n - 1
            if 0 <= i < len(chunks):
                cite = {"doc_name": chunks[i]["doc_name"], "page": chunks[i]["page"]}
                if cite not in out:
                    out.append(cite)
    return out


def clean_citations(text: str) -> str:
    """Every citation marker written as plain [n]: '【1†L31-L38】' -> '[1]', '[2, 3]' -> '[2][3]'."""
    return CITATION.sub(lambda m: "".join(f"[{n}]" for n in _numbers(m.group(1))), text)


def is_abstention(text: str) -> bool:
    return text.strip().lower().startswith(CANNOT_ANSWER.lower().rstrip("."))


def answer(question: str, chunks: list[dict], *, model: str | None = None, max_tokens: int = 2048) -> Answer:
    """Answer ``question`` from ``chunks`` with one LLM call (cached, temperature 0)."""
    if not chunks:
        return Answer(text=CANNOT_ANSWER, abstained=True)
    r = complete(build_prompt(question, chunks), system=SYSTEM_PROMPT, model=model, max_tokens=max_tokens)
    text = clean_citations(r.text)
    abstained = is_abstention(text)
    return Answer(
        text=text,
        abstained=abstained,
        citations=[] if abstained else cited_chunks(text, chunks),
        model=r.model,
        cached=r.cached,
        latency_ms=r.latency_ms,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
    )
