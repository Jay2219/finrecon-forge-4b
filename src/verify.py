"""Deterministic verifier: pre-training filter and benchmark scorer (PRD section 3.2).

Filter a dataset:
    python src/verify.py data/export.jsonl --out data/adapt_verified_train.jsonl --report data/verify_report.json

Each JSONL row needs a context field and an output field (JSON string or object).
Rows that also carry `gold` are scored against it.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import FinReconAnswer  # noqa: E402

UNIT_TOL = 1e-3
ARITH_TOL = 0.005
# Value of one unit expressed in crore.
INR_IN_CRORE = {"INR_CRORE": 1.0, "INR_LAKH": 0.01, "INR_MILLION": 0.1}
# Literals a formula may use without being extracted values (percent, scale factors, periods).
FORMULA_CONSTANTS = (1, 2, 4, 10, 12, 100, 365)
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def squash(text: str) -> str:
    return " ".join(text.split())


def parse_number(raw: str) -> float:
    """'14,250.40' -> 14250.4; '(1,234)' -> -1234.0; '₹ 12.5%' -> 12.5."""
    s = re.sub(r"(?i)rs\.|inr|usd|[₹$,%\s]", "", raw)
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]
    value = float(s)
    if not math.isfinite(value):
        raise ValueError(raw)
    return -value if negative else value


def contains_number(haystack: str, raw: str) -> bool:
    """raw appears as a whole figure: '250.40' does not match inside '14,250.40'."""
    pattern = r"(?<!\d)(?<!\d[.,])" + re.escape(squash(raw)) + r"(?!\d|[.,]\d)"
    return re.search(pattern, squash(haystack)) is not None


def safe_eval(formula: str) -> tuple[float, list[float]]:
    """Evaluate + - * / arithmetic only. Returns (result, numeric literals used)."""
    literals: list[float] = []

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literals.append(float(node.value))
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError(f"disallowed syntax: {type(node).__name__}")

    if len(formula) > 500:
        raise ValueError("formula too long")
    return walk(ast.parse(formula, mode="eval").body), literals


def close(a: float, b: float, rel: float = ARITH_TOL) -> bool:
    return abs(a - b) / max(abs(b), 1e-6) <= rel


AUDIT_HEADING = "### Financial Reconciliation Audit"
AUDIT_MAX_CHARS = 2000
ANSWERED_LABELS = ("Scope Verified", "Source & Citation", "Verbatim Evidence",
                   "Unit Normalization", "Reconciliation Math", "Conclusion")
ABSTAIN_LABELS = ("Scope Verified", "Abstention Reason")
_FENCE = re.compile(r"```json\s*\n(.*?)\n\s*```", re.S)
# Period and citation references are not financial figures.
_REFERENCE = re.compile(
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b(?:Q[1-4]|H[12]|FY\s?\d{2,4}(?:-\d{2})?|20\d\d(?:-\d{2})?)\b"
    r"|\[PAGE_\d+\]|\b(?:pages?|notes?|para(?:graph)?|clause|section)\s*\d+(?:\.\d+)*"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?=January|February|March|April|May|June|July|August|September|October|November|December)",
    re.I)
_NUMBER = re.compile(r"(?<![A-Za-z_\d])\d[\d,]*(?:\.\d+)?")


def split_output(output: str | dict) -> tuple[str | None, str]:
    """(audit markdown or None, json text). Dual-block needs exactly one fenced json block, at the end."""
    if not isinstance(output, str):
        return None, json.dumps(output)
    blocks = list(_FENCE.finditer(output))
    if len(blocks) == 1 and not output[blocks[0].end():].strip():
        return output[:blocks[0].start()].strip(), blocks[0].group(1)
    return None, output


def parse_output(output: str | dict) -> FinReconAnswer:
    """Raises unless the output is bare JSON or audit + one fenced JSON block."""
    return FinReconAnswer.model_validate_json(split_output(output)[1])


def audit_errors(audit: str, ans: FinReconAnswer) -> list[str]:
    errors = []
    if not audit.startswith(AUDIT_HEADING):
        errors.append("audit_missing_heading")
    if len(audit) > AUDIT_MAX_CHARS:
        errors.append("audit_too_long")
    labels = ABSTAIN_LABELS if ans.answer_status == "unanswerable" else ANSWERED_LABELS
    if any(label.lower() not in audit.lower() for label in labels):
        errors.append("audit_missing_section")

    # Every figure in the audit must trace back to the JSON (rounding to the shown decimals is fine).
    rec = ans.reconciliation
    sources = [rec.formula or ""]
    allowed = [float(c) for c in FORMULA_CONSTANTS]
    if rec.computed_value is not None:
        allowed.append(abs(rec.computed_value))
    for ev in ans.extracted_values:
        allowed.append(abs(ev.normalized_value))
        sources += [ev.raw_value, ev.verbatim_span, ev.metric]
    for text in sources:
        allowed += [float(n.replace(",", "")) for n in _NUMBER.findall(_REFERENCE.sub(" ", text))]
    names = " ".join(ev.source_doc for ev in ans.extracted_values)
    body = audit
    for word in names.split():
        body = body.replace(word, " ")
    for token in _NUMBER.findall(_REFERENCE.sub(" ", body)):
        number = token.rstrip(",").replace(",", "")
        places = len(number.split(".")[1]) if "." in number else 0
        if not any(abs(float(number) - a) <= 0.5 * 10 ** -places + 1e-9 for a in allowed):
            errors.append("audit_fabricated_number")
            break
    return errors


def verify(output: str | dict, context: str, require_audit: bool = True) -> list[str]:
    """Return error codes; an empty list means the row passes.

    require_audit=False accepts bare JSON (gold labels, baselines). A block that is present is always checked.
    """
    try:
        ans = parse_output(output)
    except (ValidationError, ValueError, TypeError):
        return ["schema"]

    audit = split_output(output)[0]
    errors: list[str] = []
    if audit is not None:
        errors += audit_errors(audit, ans)
    elif require_audit:
        errors.append("audit_missing")
    rec = ans.reconciliation
    flat = squash(context)
    reason = (ans.abstention_reason or "").strip()

    if ans.answer_status == "unanswerable":
        if ans.extracted_values:
            errors.append("abstain_has_values")
        if rec.computed_value is not None:
            errors.append("abstain_has_computed")
        if not reason:
            errors.append("abstain_no_reason")
        return errors

    if not ans.extracted_values:
        errors.append("answered_without_values")
    if ans.answer_status == "partially_answerable" and not reason:
        errors.append("abstain_no_reason")

    grounded: list[float] = []
    for ev in ans.extracted_values:
        span = squash(ev.verbatim_span)
        if span not in flat:
            errors.append("span_not_in_context")
        if not contains_number(context, ev.raw_value):
            errors.append("fabricated_number")
        elif not contains_number(span, ev.raw_value):
            errors.append("value_not_in_span")
        try:
            raw = parse_number(ev.raw_value)
        except ValueError:
            errors.append("unparseable_number")
            continue
        grounded += [raw, ev.normalized_value]
        if ev.raw_unit in INR_IN_CRORE:
            if ans.normalized_unit not in INR_IN_CRORE:
                errors.append("unit_mismatch")
                continue
            expected = raw * INR_IN_CRORE[ev.raw_unit] / INR_IN_CRORE[ans.normalized_unit]
        else:
            expected = raw
        if abs(ev.normalized_value - expected) > UNIT_TOL:
            errors.append("unit_math")

    if rec.formula:
        try:
            result, literals = safe_eval(rec.formula)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
            errors.append("bad_formula")
        else:
            if rec.computed_value is None or not close(result, rec.computed_value):
                errors.append("arithmetic")
            allowed = grounded + list(FORMULA_CONSTANTS)
            if any(not any(close(x, abs(g), 1e-6) for g in map(abs, allowed)) for x in literals):
                errors.append("ungrounded_operand")
    elif rec.computed_value is not None:
        lookup_ok = rec.operation in ("direct_lookup", "none") and any(
            close(rec.computed_value, g) for g in grounded
        )
        if not lookup_ok:
            errors.append("computed_without_formula")

    return errors


def score(output: str | dict, context: str, gold: str | dict) -> dict:
    """Benchmark one prediction against a gold answer."""
    errors = verify(output, context, require_audit=False)
    truth = parse_output(gold)
    abstain_gold = truth.answer_status == "unanswerable"
    try:
        pred = parse_output(output)
    except (ValidationError, ValueError, TypeError):
        return {"correct": False, "abstain_pred": False, "abstain_gold": abstain_gold,
                "wrong_numbers": 0, "errors": errors}

    got, want = pred.reconciliation.computed_value, truth.reconciliation.computed_value
    correct = pred.answer_status == truth.answer_status
    if correct and not abstain_gold:
        correct = pred.scope_verified == truth.scope_verified
        if want is None:
            correct = correct and sorted(v.normalized_value for v in pred.extracted_values) == sorted(
                v.normalized_value for v in truth.extracted_values)
        else:
            correct = (correct and got is not None and close(got, want)
                       and pred.reconciliation.result_unit == truth.reconciliation.result_unit)
    return {
        "correct": correct and not errors,
        "abstain_pred": pred.answer_status == "unanswerable",
        "abstain_gold": abstain_gold,
        "wrong_numbers": sum(not contains_number(context, v.raw_value) for v in pred.extracted_values),
        "errors": errors,
    }


def summarize(scores: list[dict]) -> dict:
    n = len(scores)
    if not n:
        return {}
    tp = sum(s["abstain_pred"] and s["abstain_gold"] for s in scores)
    fp = sum(s["abstain_pred"] and not s["abstain_gold"] for s in scores)
    fn = sum(s["abstain_gold"] and not s["abstain_pred"] for s in scores)
    return {
        "n": n,
        "accuracy_pct": 100 * sum(s["correct"] for s in scores) / n,
        "wrong_numbers_per_100": 100 * sum(s["wrong_numbers"] for s in scores) / n,
        "abstention_f1_pct": 100 * 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("--out", help="write passing rows here")
    p.add_argument("--report", help="write JSON report here")
    p.add_argument("--context-field", default="context")
    p.add_argument("--output-field", default="output")
    p.add_argument("--allow-pure-json", action="store_true", help="do not require the audit block")
    args = p.parse_args()

    rows = read_jsonl(args.input)
    kept, failures, scores = [], [], []
    codes: Counter = Counter()
    by_task: dict[str, Counter] = {}
    for i, row in enumerate(rows):
        context = row.get(args.context_field)
        output = row.get(args.output_field)
        if not isinstance(context, str) or output is None:
            errors = ["missing_field"]
        else:
            errors = verify(output, context, require_audit=not args.allow_pure_json)
            if "gold" in row:
                scores.append(score(output, context, row["gold"]))
        task = by_task.setdefault(str(row.get("task_type", "unknown")), Counter())
        task["total"] += 1
        if errors:
            codes.update(set(errors))
            failures.append({"row": i, "id": row.get("id"), "errors": errors})
        else:
            task["passed"] += 1
            kept.append(row)

    report = {
        "total": len(rows), "passed": len(kept), "failed": len(failures),
        "pass_rate_pct": round(100 * len(kept) / len(rows), 2) if rows else 0.0,
        "rows_by_error": dict(codes.most_common()),
        "by_task_type": {k: {"total": v["total"], "passed": v["passed"]} for k, v in by_task.items()},
        "scores": summarize(scores),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    if args.report:
        Path(args.report).write_text(json.dumps({**report, "failures": failures}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
