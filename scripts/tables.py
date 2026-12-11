"""Find result tables in the post-cutoff filings, with two text renderers."""
from __future__ import annotations

import json
import logging
import re
import subprocess
from functools import lru_cache

import pdfplumber

from organize_pdfs import DATA

logging.getLogger("pdfminer").setLevel(logging.ERROR)
METRICS = [
    ("Revenue from operations", r"(?<!total )(?<!net )revenue from operations"),
    ("Total revenue from operations", r"total revenue from operations"),
    ("Interest earned", r"interest earned"),
    ("Total income", r"total income"),
    ("Total expenses", r"total (expenses|expenditure)"),
    ("Profit before tax", r"profit[^0-9]{0,25}before tax"),
    ("Net profit for the period", r"(net )?profit (/ ?\(loss\) )?(for the (period|quarter)|after tax)"),
    ("Other income", r"other income"),
    ("Employee benefit expense", r"employees? (benefits?|cost)"),
    ("Finance costs", r"finance (costs?|charges)"),
    ("Depreciation and amortisation", r"depreciation"),
    ("Tax expense", r"total tax expenses?"),
    ("Cost of materials consumed", r"cost of materials? consumed"),
    ("Other expenses", r"other expenses"),
]
AMOUNT = re.compile(r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?")
CACHE = DATA / "page_cache"


def squash_lines(text: str) -> str:
    lines = (" ".join(line.split()) for line in text.split("\n"))
    # Re-join numbers the PDF splits, e.g. "19,293 .60" -> "19,293.60".
    return "\n".join(re.sub(r"(\d) ?\.(\d{2})(?!\d)", r"\1.\2", line) for line in lines if line)


@lru_cache(maxsize=None)
def renderings(name: str, split: str = "eval") -> dict[str, list[str]]:
    """{'poppler': [page text], 'plumber': [page text]} for one filing."""
    path = DATA / "raw" / split / "nse" / name
    cached = CACHE / (name + ".json")
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    raw = subprocess.run(["pdftotext", "-enc", "UTF-8", "-table", str(path), "-"], capture_output=True).stdout.decode("utf-8", "replace")
    out = {"poppler": [squash_lines(p) for p in raw.split("\f")]}
    try:
        with pdfplumber.open(path) as pdf:
            out["plumber"] = [squash_lines(p.extract_text(x_tolerance=2, y_tolerance=3) or "") for p in pdf.pages]
    except Exception as exc:
        print("pdfplumber failed on", name, exc)
        out["plumber"] = []
    CACHE.mkdir(exist_ok=True)
    cached.write_text(json.dumps(out), encoding="utf-8")
    return out


def table_rows(text: str) -> list[dict]:
    """Rows where half year == this quarter + previous quarter (this proves the column order)."""
    found: dict[str, dict] = {}
    for line in text.split("\n"):
        for metric, pattern in METRICS:
            match = re.search(pattern, line, re.I)
            if not match or metric in found:
                continue
            tail = re.sub(r"\([^)]*[+\-][^)]*\)|\([ivxa-h]+\)", " ", line[match.end():], flags=re.I)
            tokens = [t for t in tail.split() if any(c.isdigit() for c in t)]
            while len(tokens) > 5 and re.fullmatch(r"\d{1,2}|\(?\d+[)\.]?", tokens[0]):
                tokens.pop(0)
            if len(tokens) not in (5, 6) or not all(AMOUNT.fullmatch(t) for t in tokens):
                continue
            cur, prev, yago, h1, h1_prev = (float(t.replace(",", "")) for t in tokens[:5])
            if min(cur, prev, yago, h1, h1_prev) <= 0:
                continue
            if abs(cur + prev - h1) / h1 > 0.0005 or not (yago < h1_prev and 0.4 < cur / yago < 2.5):
                continue
            found[metric] = {"metric": metric, "line": line, "raw": tokens[:5]}
    return list(found.values())


def head_of(pages: list[str], index: int, first_line: str) -> str:
    return pages[index][: pages[index].find(first_line)].lower()


def scope_and_unit(pages: list[str], index: int, rows: list[dict]) -> tuple[str | None, str | None]:
    head = head_of(pages, index, rows[0]["line"])
    scopes = {s for s in ("consolidated", "standalone") if s in head or s.replace("a", "a ", 1) in head}
    if not scopes and index:  # table continued from the previous page
        scopes = {s for s in ("consolidated", "standalone") if s in pages[index - 1].lower()}
    units = re.findall(r"\b(crore|million|lakh|lacs)", head) or re.findall(r"\bin (?:rs\.? ?|₹ ?)?(crore|million|lakh|lacs)",
                                                                          pages[index].lower())
    unit = {"crore": "INR_CRORE", "million": "INR_MILLION", "lakh": "INR_LAKH", "lacs": "INR_LAKH"}.get(units[-1]) if units else None
    return (scopes.pop() if len(scopes) == 1 else None), unit


def find_tables(name: str) -> list[dict]:
    """Best validated table per scope for one filing."""
    best: dict[str, dict] = {}
    for engine, pages in renderings(name).items():
        for index, text in enumerate(pages):
            rows = table_rows(text)
            if not rows or "segment" in head_of(pages, index, rows[0]["line"]):
                continue
            scope, unit = scope_and_unit(pages, index, rows)
            if scope and unit and (scope not in best or len(rows) > len(best[scope]["rows"])):
                best[scope] = {"doc": name, "page": index + 1, "scope": scope, "unit": unit, "rows": rows,
                               "text": text, "engine": engine}
    return [best[s] for s in sorted(best)]


def clean(value):
    """Replace glyphs the PDF fonts cannot map (U+FFFD): rupee sign after "face value", else a space."""
    if isinstance(value, str):
        value = re.sub("(face value[^\ufffd\n]{0,20})\ufffd", "\\1\u20b9", value, flags=re.I)
        return value.replace("\ufffd", " ")
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value
