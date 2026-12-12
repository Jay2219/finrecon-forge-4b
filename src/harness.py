"""Lightweight verification harness: page-density filter + one targeted retry.

The filter shrinks long, filler-heavy contexts before the model sees them. The guard runs verify.py on the
model's Dual-Block output and, on failure, asks for one repair quoting the exact errors. Verification always
uses the ORIGINAL context, so a filtered page can never make a span look valid.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from prompting import SYSTEM, user_message
from verify import verify

PAGE_RE = re.compile(r"(?m)^\[PAGE_(\d+)\]\s*$")
NUM_RE = re.compile(r"\(?-?\d[\d,]*\.?\d*\)?%?")
CURRENCY_RE = re.compile(r"₹|\bRs\.?\b|\bINR\b|\bcrores?\b|\blakhs?\b|\bmillions?\b|\bper cent\b|%", re.I)
NOTE_RE = re.compile(r"(?m)^\s*(notes?\b|notes to|segment|reconciliation|standalone|consolidated|statement of)", re.I)
BOILER_RE = re.compile(
    r"registered office|\bCIN\b|website|e-?mail|telephone|\bdisclaimer\b|forward[- ]looking|press release|"
    r"safe harbou?r|dear sir|yours faithfully|for and on behalf|place:|date:|signature|digitally signed|"
    r"board of directors|chairman|stock exchange limited|scrip code|isin\b", re.I)
STOP = set("the a an of in for to and or is was what which how much many did does do by on at as with from that this "
           "quarter ended q1 q2 q3 q4 fy rs crore lakh million".split())


@dataclass
class Page:
    name: str
    text: str
    score: float = 0.0


def split_pages(context: str) -> list[Page]:
    marks = list(PAGE_RE.finditer(context))
    if not marks:
        return [Page("PAGE_0", context)]
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(context)
        out.append(Page(f"PAGE_{m.group(1)}", context[m.start():end]))
    return out


def density(text: str) -> float:
    """Numbers, currency words, table-like lines and Note headers per 100 words, minus a boilerplate penalty."""
    words = max(1, len(text.split()))
    nums = len(NUM_RE.findall(text))
    cur = len(CURRENCY_RE.findall(text))
    lines = [l for l in text.splitlines() if l.strip()]
    table = sum(1 for l in lines if len(NUM_RE.findall(l)) >= 3)
    notes = len(NOTE_RE.findall(text))
    boiler = len(BOILER_RE.findall(text))
    return (100 * nums / words) + 2 * cur / max(1, words / 100) + 3 * table / max(1, len(lines) / 10) + 2 * notes - 4 * boiler


def keywords(question: str) -> set[str]:
    return {w for w in re.findall(r"[A-Za-z][A-Za-z&\-]{2,}", question.lower()) if w not in STOP}


def filter_pages(context: str, question: str = "", budget_tokens: int = 6000, min_pages: int = 1,
                 min_density: float = 8.0) -> str:
    """Keep dense or question-relevant pages in original order until the token budget (4 chars/token) is used."""
    pages = split_pages(context)
    if len(pages) <= min_pages:
        return context
    kw = keywords(question)
    for p in pages:
        low = p.text.lower()
        hits = sum(1 for w in kw if w in low)
        p.score = density(p.text) + 6 * hits
    ranked = sorted(pages, key=lambda p: p.score, reverse=True)
    keep, used = set(), 0
    for p in ranked:
        cost = len(p.text) // 4
        if len(keep) < min_pages or (p.score >= min_density and used + cost <= budget_tokens):
            keep.add(p.name)
            used += cost
    return "".join(p.text if p.text.endswith("\n") else p.text + "\n" for p in pages if p.name in keep)


HINTS = {
    "schema": "the JSON is missing, malformed or breaks the schema (raw_unit must be one of INR_CRORE, INR_LAKH, INR_MILLION, USD_MILLION, PERCENT, RATIO, DAYS, COUNT, NONE; normalized_value must be a number)",
    "audit_missing": "Block 1 '### Financial Reconciliation Audit' is missing",
    "audit_heading": "Block 1 must start with '### Financial Reconciliation Audit'",
    "audit_fabricated_number": "Block 1 contains a number that is not in the JSON or context",
    "span_not_in_context": "a verbatim_span is not an exact substring of the context; copy it character for character",
    "fabricated_number": "a raw_value does not appear in the context",
    "value_not_in_span": "raw_value does not appear inside its verbatim_span",
    "unit_mismatch": "rupee raw_unit and normalized_unit are inconsistent",
    "unit_math": "normalized_value is wrong: divide Lakhs by 100 and Millions by 10 to reach Crores",
    "bad_formula": "the formula uses something other than numbers, + - * / and brackets",
    "arithmetic": "computed_value does not equal the formula result",
    "ungrounded_operand": "a formula number is not an extracted value",
    "computed_without_formula": "computed_value is set but the formula is missing",
    "abstain_has_values": "an unanswerable answer must have empty extracted_values",
    "abstain_has_computed": "an unanswerable answer must have computed_value null",
    "abstain_no_reason": "abstention_reason is required",
    "answered_without_values": "an answered result needs extracted_values",
}


def repair_message(errors: list[str]) -> str:
    lines = "\n".join(f"- {e}: {HINTS.get(e, 'fix this check')}" for e in errors)
    return ("Your previous reply failed verification:\n" + lines +
            "\nReply again with only the corrected two blocks. Change nothing that was not wrong. "
            "If the context does not disclose the answer, abstain.")


@dataclass
class Result:
    output: str
    errors: list[str]
    retried: bool = False
    first_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def run(generate: Callable[[list[dict]], str], context: str, question: str, retries: int = 1,
        filter_context: bool = True, budget_tokens: int = 6000) -> Result:
    shown = filter_pages(context, question, budget_tokens) if filter_context else context
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(shown, question)}]
    out = generate(messages)
    errors = verify(out, context)
    first = list(errors)
    retried = False
    for _ in range(min(retries, 1)):  # hard cap: one repair
        if not errors:
            break
        messages = messages + [{"role": "assistant", "content": out}, {"role": "user", "content": repair_message(errors)}]
        out, retried = generate(messages), True
        errors = verify(out, context)
    return Result(out, errors, retried, first)
