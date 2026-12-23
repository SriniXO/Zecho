"""Filings for the citation viewer: readable labels, page images and the passage to highlight.

    filing_info(doc_name)                       -> company, "Form 8-K", "Aug 30, 2023", page count
    render_page(doc_name, page, scale)          -> PNG bytes of one page (zero-based, like FinanceBench)
    find_passage(doc_name, page, claim, question) -> the boxes of the passage on that page that best
                                                   supports ``claim`` (the answer sentence citing it)

The passage is found in PyMuPDF's words: the page is cut into sentences (and, when the claim has a
number, into clauses at commas), and the shortest stretch that holds the claim's numbers and words wins.
Numbers count most, then words of the claim, then words of the question.
"""

from __future__ import annotations

import datetime as dt
import functools
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx
import pymupdf

from app import config
from app.dataset import load_documents
from app.ingest.metadata import build_meta

FORMS = {"10-K": "Form 10-K", "10-Q": "Form 10-Q", "8-K": "Form 8-K", "EARNINGS": "Earnings release",
         "ANNUAL_REPORT": "Annual report"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
_DOC_NAME = re.compile(r"^[A-Za-z0-9][\w.&-]*$")
_DOWNLOAD_LOCK = threading.Lock()  # one download at a time, so a PDF is never fetched twice
_LOCK = threading.Lock()  # PyMuPDF documents are not thread-safe; FastAPI runs sync routes in a pool


class FilingNotFound(LookupError):
    pass


class FilingUnavailable(RuntimeError):
    """The filing exists but its PDF could not be downloaded; the message is safe to show."""


@functools.lru_cache(maxsize=1)
def _documents() -> dict[str, dict]:
    try:
        return load_documents()
    except FileNotFoundError:
        return {}


def pdf_path(doc_name: str) -> Path:
    """The filing's PDF, downloaded from DATA_REPO if it is not here; FilingNotFound for unknown or unsafe names."""
    return _local_pdf(doc_name) or _download(doc_name)


def pdf_link(doc_name: str) -> str | None:
    """A temporary direct link to a PDF that is not on this server, or None to send the file itself.

    Vercel cannot reliably send a file over ~4.5 MB, so the browser gets it from Hugging Face's file storage. The
    link works for that one file, for about an hour, and does not hold our token.
    """
    if _local_pdf(doc_name):
        return None
    link = _request(_pdf_url(doc_name), doc_name, follow_redirects=False).headers.get("location", "")
    return link if link.startswith("https://") else None


def _local_pdf(doc_name: str) -> Path | None:
    """The PDF in PDF_DIR, None if DATA_REPO has it instead; FilingNotFound for unknown or unsafe names."""
    path = config.PDF_DIR / f"{doc_name}.pdf"
    if not _DOC_NAME.match(doc_name) or path.resolve().parent != config.PDF_DIR.resolve():
        raise FilingNotFound(doc_name)
    if path.exists():
        return path
    if not config.DATA_REPO or doc_name not in _documents():
        raise FilingNotFound(doc_name)
    return None


def _pdf_url(doc_name: str) -> str:
    return f"https://huggingface.co/datasets/{config.DATA_REPO}/resolve/main/pdfs/{doc_name}.pdf"


def _download(doc_name: str) -> Path:
    path = config.PDF_CACHE_DIR / f"{doc_name}.pdf"
    with _DOWNLOAD_LOCK:
        if path.exists():
            return path
        data = _fetch(_pdf_url(doc_name), doc_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{uuid.uuid4().hex}.part")  # never leave half a PDF under the real name
        part.write_bytes(data)
        part.replace(path)
    return path


def _request(url: str, doc_name: str, follow_redirects: bool) -> httpx.Response:
    headers = {"Authorization": f"Bearer {config.HF_TOKEN}"} if config.HF_TOKEN else {}
    try:  # httpx drops the token when Hugging Face redirects to its file storage
        return httpx.get(url, headers=headers, timeout=30, follow_redirects=follow_redirects)
    except httpx.HTTPError as exc:
        raise FilingUnavailable(f"Could not download {doc_name} ({type(exc).__name__}); try again.") from exc


def _fetch(url: str, doc_name: str) -> bytes:
    resp = _request(url, doc_name, follow_redirects=True)
    if resp.status_code == 404 and config.HF_TOKEN:
        raise FilingNotFound(doc_name)
    if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
        raise FilingUnavailable(f"Could not download {doc_name} (HTTP {resp.status_code}); check DATA_REPO and HF_TOKEN.")
    return resp.content


@functools.lru_cache(maxsize=8)
def _open(doc_name: str) -> pymupdf.Document:
    return pymupdf.open(pdf_path(doc_name))


def _page(doc_name: str, page: int) -> pymupdf.Page:
    doc = _open(doc_name)
    if not 0 <= page < doc.page_count:
        raise FilingNotFound(f"{doc_name} has no page {page}")
    return doc[page]


def filing_info(doc_name: str, *, with_pages: bool = True) -> dict:
    """Readable labels for a filing: {company, form, date, date_short, n_pages}."""
    try:
        meta = build_meta(doc_name, _documents().get(doc_name))
    except ValueError:
        return {"company": doc_name, "form": "Filing", "date": "", "date_short": "", "n_pages": None}
    company = meta.company
    if company == company.upper() and len(company) > 4:  # a name parsed from the doc name: JOHNSON_JOHNSON
        company = company.replace("_", " ").title()
    if meta.filing_date:
        d = dt.date.fromisoformat(meta.filing_date)
        date, date_short = f"{MONTHS[d.month - 1]} {d.day}, {d.year}", f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}"
    elif meta.quarter:
        date = date_short = f"Q{meta.quarter} {meta.year}"
    else:
        date = date_short = f"FY {meta.year}"
    n_pages = None
    if with_pages:
        try:
            with _LOCK:
                n_pages = _open(doc_name).page_count
        except FilingNotFound:
            pass
    return {"company": company, "form": FORMS.get(meta.filing_type, meta.filing_type), "date": date,
            "date_short": date_short, "n_pages": n_pages}


@functools.lru_cache(maxsize=64)
def render_page(doc_name: str, page: int, scale: float = 2.0) -> bytes:
    pdf_path(doc_name)  # a download must not hold the lock
    with _LOCK:
        return _page(doc_name, page).get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")


# --- finding the passage ---

_STOPWORDS = set("""a an the and or of in on at to for from by with as is are was were be been being this that these
those it its their his her our your what which who whom how much many did does do has have had will would can could
should may might than then there here into over under about after before during per not no yes any each other such
company companys report reported reports approximately total amount""".split())
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z'&-]+")
_CITE = re.compile(r"\[\d+\]|【[^】]*】")
_SENTENCE_END = (".", "?", "!", ";", ":")
_SCALES = (1, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9, 100, 0.01)
MAX_UNIT_WORDS = 60  # longer "sentences" (tables, lists without full stops) are cut into lines


@dataclass
class _Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    line: int = 0  # visual line on the page, top to bottom
    starts_paragraph: bool = False


def visual_lines(words: list[_Word]) -> list[_Word]:
    """Words in reading order, grouped into printed lines by position.

    PyMuPDF's blocks are no help here: some filings put every printed line in its own block, and tables put
    every cell in one. A printed line is the words whose vertical middles are close; a paragraph starts after
    a gap taller than ~half a line or at a bullet.
    """
    lines: list[list[_Word]] = []
    for w in sorted(words, key=lambda w: (w.y0 + w.y1) / 2):
        mid, height = (w.y0 + w.y1) / 2, w.y1 - w.y0
        if lines:
            last = lines[-1]
            last_mid = sum((x.y0 + x.y1) / 2 for x in last) / len(last)
            if abs(mid - last_mid) <= 0.45 * max(height, last[0].y1 - last[0].y0):
                last.append(w)
                continue
        lines.append([w])
    out, prev = [], None
    for i, line in enumerate(lines):
        line.sort(key=lambda w: w.x0)
        top, bottom = min(w.y0 for w in line), max(w.y1 for w in line)
        gap = top - prev[1] if prev else 0
        new_para = prev is None or gap > 0.55 * (bottom - top) or line[0].text in ("•", "●", "▪", "-", "–")
        for k, w in enumerate(line):
            w.line, w.starts_paragraph = i, new_para and k == 0
        out.extend(line)
        prev = (top, bottom)
    return out


def _is_number(text: str) -> bool:
    return bool(re.fullmatch(r"[($]*-?\d[\d,.]*%?\)?|—|–|-", text))


def _numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals written) of each number, without plain years (they are matched as words)."""
    out = []
    for m in _NUM.finditer(text):
        raw = m.group().rstrip(",").replace(",", "")
        if not raw or (raw.isdigit() and len(raw) == 4 and 1990 <= int(raw) <= 2039):
            continue
        try:
            out.append((float(raw), len(raw.split(".")[1]) if "." in raw else 0))
        except ValueError:
            continue
    return out


def _keywords(text: str) -> set[str]:
    words = {w.strip("'-") for w in _WORD.findall(text.lower())}
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS} | years


def _same_number(claim: tuple[float, int], value: float) -> bool:
    v, decimals = claim
    half = 0.5 * 10 ** -decimals
    return any(abs(v - value / s) <= half + 1e-9 or abs(v - value / s) <= 0.005 * abs(v) for s in _SCALES)


def _units(words: list[_Word], by_clause: bool) -> list[list[list[_Word]]]:
    """Sentences (paragraphs never run together), each cut into clauses (or kept in one piece).

    A table row (a printed line ending in a number, with at least two numbers) ends a unit too.
    """
    numbers_in_line: dict[int, int] = {}
    last_in_line: dict[int, _Word] = {}
    for w in words:
        numbers_in_line[w.line] = numbers_in_line.get(w.line, 0) + _is_number(w.text)
        last_in_line[w.line] = w
    sentences, current = [], []  # (words, is a table row)
    prev_line = None
    for w in words:
        if current and w.starts_paragraph:
            sentences.append((current, False))
            current = []
        current.append(w)
        first_in_line, prev_line = w.line != prev_line, w.line
        not_an_end = (re.fullmatch(r"[A-Z]\.|[A-Za-z]\.[A-Za-z]\.", w.text)  # initials, "N.J."
                      or (first_in_line and re.fullmatch(r"\d{1,2}\.|[a-z]\.|\(?[a-z0-9]{1,3}\)\.?", w.text)))  # "1."
        sentence_end = w.text.endswith(_SENTENCE_END) and not not_an_end
        row_end = last_in_line[w.line] is w and numbers_in_line[w.line] >= 2 and _is_number(w.text)
        if sentence_end or row_end:
            sentences.append((current, row_end and not sentence_end))
            current = []
    if current:
        sentences.append((current, False))
    out = []
    for s, is_row in sentences:
        if len(s) > MAX_UNIT_WORDS:  # a run-on list without full stops: one unit per line
            lines: dict[int, list[_Word]] = {}
            for w in s:
                lines.setdefault(w.line, []).append(w)
            out.extend([[line] for line in lines.values()])
            continue
        if not by_clause or is_row:  # a table row stays whole: "Purchases of property, plant and ..."
            out.append([s])
            continue
        clauses, cur = [], []
        for w in s:
            cur.append(w)
            if w.text.endswith(",") and not w.text[:-1].replace(",", "").isdigit():
                clauses.append(cur)
                cur = []
        if cur:
            clauses.append(cur)
        out.append(clauses)
    return out


def _matched_numbers(text: str, nums: list[tuple[float, int]]) -> int:
    values = [v for v, _ in _numbers(text)]
    return sum(any(_same_number(n, v) for v in values) for n in nums)


def _score(span: list[_Word], nums: list[tuple[float, int]], claim_kw: set[str], question_kw: set[str]) -> float:
    text = " ".join(w.text for w in span)
    kw = _keywords(text)
    return (4 * _matched_numbers(text, nums) + len(kw & claim_kw) + 0.2 * len((kw & question_kw) - claim_kw)
            - 0.05 * len(span))


def best_span(words: list[_Word], claim: str, question: str = "") -> list[_Word]:
    """The words of the passage that best supports ``claim``; [] when nothing on the page matches."""
    claim = _CITE.sub(" ", claim)
    nums, claim_kw, question_kw = _numbers(claim), _keywords(claim), _keywords(question)
    best, best_score = [], 0.0
    for clauses in _units(words, by_clause=bool(nums)):
        for i in range(len(clauses)):
            for j in range(i + 1, len(clauses) + 1):
                span = [w for c in clauses[i:j] for w in c]
                s = _score(span, nums, claim_kw, question_kw)
                if s > best_score:
                    best, best_score = span, s
    if nums and not _matched_numbers(" ".join(w.text for w in best), nums):
        return []  # the claim is about a number this page does not show
    return best if best_score >= 1.5 else []


def line_boxes(span: list[_Word], pad: float = 1.5) -> list[list[float]]:
    """One box per text line of the span: [x0, y0, x1, y1] in PDF points."""
    lines: dict[int, list[float]] = {}
    for w in span:
        b = lines.get(w.line)
        lines[w.line] = [w.x0, w.y0, w.x1, w.y1] if b is None else [min(b[0], w.x0), min(b[1], w.y0),
                                                                     max(b[2], w.x1), max(b[3], w.y1)]
    return [[round(x0 - pad, 1), round(y0 - pad, 1), round(x1 + pad, 1), round(y1 + pad, 1)]
            for x0, y0, x1, y1 in lines.values()]


def find_passage(doc_name: str, page: int, claim: str, question: str = "") -> dict:
    """{width, height, boxes, text} for the passage on ``page`` that best supports ``claim``."""
    pdf_path(doc_name)
    with _LOCK:
        p = _page(doc_name, page)
        raw = p.get_text("words")
        width, height = p.rect.width, p.rect.height
    words = visual_lines([_Word(x0, y0, x1, y1, t) for x0, y0, x1, y1, t, *_ in raw])
    span = best_span(words, claim, question)
    return {"width": round(width, 1), "height": round(height, 1), "boxes": line_boxes(span),
            "text": " ".join(w.text for w in span)}
