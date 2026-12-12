import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import json

import verify as v
from verify import contains_number, parse_number, safe_eval, score, summarize  # noqa: E402


def verify(output, context):
    return v.verify(output, context, require_audit=False)

SPAN_NOW = "Revenue from operations for the quarter ended 30.09.2026: 14,250.40 (Rs. in Lakhs)"
SPAN_PREV = "Revenue from operations for the quarter ended 30.09.2025: 12,810.00 (Rs. in Lakhs)"
CONTEXT = f"[PAGE_4]\n{SPAN_NOW}\n{SPAN_PREV}\n"


def value(raw, normalized, span, period):
    return {"metric": "Revenue from Operations", "period": period, "raw_value": raw, "raw_unit": "INR_LAKH",
            "normalized_value": normalized, "source_doc": "a.pdf", "page_or_note": "Page 4", "verbatim_span": span}


GOOD = {
    "answer_status": "answered", "scope_verified": "consolidated", "normalized_unit": "INR_CRORE",
    "extracted_values": [value("14,250.40", 142.504, SPAN_NOW, "Q2 FY27"),
                         value("12,810.00", 128.1, SPAN_PREV, "Q2 FY26")],
    "reconciliation": {"operation": "yoy_pct_change", "formula": "(142.504 - 128.1) / 128.1 * 100",
                       "computed_value": 11.244, "result_unit": "PERCENT", "invariant_check": "pass"},
    "final_answer": "Up 11.24% YoY.", "abstention_reason": None,
}
ABSTAIN = {
    "answer_status": "unanswerable", "scope_verified": "not_applicable", "normalized_unit": "NONE",
    "extracted_values": [],
    "reconciliation": {"operation": "none", "formula": None, "computed_value": None,
                       "result_unit": "NONE", "invariant_check": "not_applicable"},
    "final_answer": "Not disclosed.", "abstention_reason": "Standalone figures are not in the excerpt.",
}


def mutate(path, new, base=GOOD):
    out = copy.deepcopy(base)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = new
    return out


def test_valid_rows_pass():
    assert verify(GOOD, CONTEXT) == []
    assert verify(ABSTAIN, CONTEXT) == []


@pytest.mark.parametrize("path,new,code", [
    (["extracted_values", 0, "raw_value"], "99,999.00", "fabricated_number"),
    (["extracted_values", 0, "raw_value"], "250.40", "fabricated_number"),
    (["extracted_values", 0, "verbatim_span"], "Revenue was 14,250.40", "span_not_in_context"),
    (["extracted_values", 0, "normalized_value"], 14.2504, "unit_math"),
    (["reconciliation", "computed_value"], 12.9, "arithmetic"),
    (["reconciliation", "formula"], "__import__('os')", "bad_formula"),
    (["reconciliation", "formula"], "1 / 0", "bad_formula"),
    (["reconciliation", "formula"], "11.244 * 1", "ungrounded_operand"),
    (["reconciliation", "formula"], None, "computed_without_formula"),
])
def test_corruptions_are_caught(path, new, code):
    assert code in verify(mutate(path, new), CONTEXT)


def test_schema_rejects_fences_and_extra_keys():
    assert verify("```json\n{}\n```", CONTEXT) == ["schema"]
    assert verify({**GOOD, "note": "x"}, CONTEXT) == ["schema"]


def test_abstention_must_be_empty():
    assert "abstain_has_computed" in verify(mutate(["reconciliation", "computed_value"], 1.0, ABSTAIN), CONTEXT)
    assert "abstain_no_reason" in verify(mutate(["abstention_reason"], " ", ABSTAIN), CONTEXT)


def test_helpers():
    assert parse_number("(1,234.50)") == -1234.5
    assert contains_number("total 14,250.40.", "14,250.40")
    assert not contains_number("total 14,250.40", "14,250")
    assert safe_eval("-(2 + 4) / 2")[0] == -3


def test_scoring():
    scores = [score(GOOD, CONTEXT, GOOD), score(ABSTAIN, CONTEXT, ABSTAIN), score(ABSTAIN, CONTEXT, GOOD)]
    result = summarize(scores)
    assert [s["correct"] for s in scores] == [True, True, False]
    assert result["wrong_numbers_per_100"] == 0
    assert round(result["abstention_f1_pct"], 1) == 66.7


AUDIT = """### Financial Reconciliation Audit
- **Scope Verified:** Consolidated
- **Source & Citation:** a.pdf, Page 4
- **Verbatim Evidence:** "quarter ended 30.09.2026: 14,250.40"
- **Unit Normalization:** 14,250.40 Lakhs / 100 = 142.504 Crore; 12,810.00 / 100 = 128.1 Crore
- **Reconciliation Math:** (142.504 - 128.1) / 128.1 * 100 = 11.244%
- **Conclusion:** Up 11.24% YoY in Q2 FY27."""


def dual(audit, answer=GOOD):
    return f"{audit}\n\n```json\n{json.dumps(answer)}\n```"


def test_dual_block():
    assert v.verify(dual(AUDIT), CONTEXT) == []
    assert v.verify(GOOD, CONTEXT) == ["audit_missing"]
    assert "audit_fabricated_number" in v.verify(dual(AUDIT.replace("11.24% YoY", "19.5% YoY")), CONTEXT)
    assert "audit_missing_section" in v.verify(dual(AUDIT.replace("Conclusion", "End")), CONTEXT)
    assert v.verify(dual(AUDIT) + "\ntrailing", CONTEXT) == ["schema"]


# ---- Block 1 references: grounded dates/pages/fiscal labels pass, invented ones fail -------------------
REF_CONTEXT = ("[PAGE_32]\nStatement of Standalone Results (Rs. in Crores)\nClause (3) Quarter ended 30-Jun-25\n"
               "Profit before tax 4,775.89 4,881.24 4,471.25 20,624.21\n")
REF_SPAN = "Profit before tax 4,775.89 4,881.24 4,471.25 20,624.21"
REF_ANSWER = {
    "answer_status": "answered", "scope_verified": "standalone", "normalized_unit": "INR_CRORE",
    "extracted_values": [{"metric": "Profit before tax", "period": "Quarter ended 30th Jun 2025", "raw_value": "4,471.25",
                          "raw_unit": "INR_CRORE", "normalized_value": 4471.25, "source_doc": "a.pdf",
                          "page_or_note": "Page 32", "verbatim_span": REF_SPAN}],
    "reconciliation": {"operation": "direct_lookup", "formula": None, "computed_value": 4471.25,
                       "result_unit": "INR_CRORE", "invariant_check": "not_applicable"},
    "final_answer": "4,471.25 crore", "abstention_reason": None}


def ref_audit(source="a.pdf, Page 32, Clause (3)", period="quarter ended 30-Jun-25 (Q1 FY26)", extra=""):
    return ("### Financial Reconciliation Audit\n- **Scope Verified:** standalone\n"
            f"- **Source & Citation:** {source}\n- **Verbatim Evidence:** \"{REF_SPAN}\" under {period}{extra}\n"
            "- **Unit Normalization:** 4,471.25 Crore (no conversion)\n- **Reconciliation Math:** direct lookup\n"
            "- **Conclusion:** Profit before tax was 4,471.25 Crore.")


@pytest.mark.parametrize("source,period", [
    ("a.pdf, Page 32, Clause (3)", "quarter ended 30-Jun-25 (Q1 FY26)"),
    ("a.pdf, PAGE_32", "column 30th Jun 2025"),
    ("a.pdf, Page 32", "30 June 2025, FY26"),
    ("a.pdf, Page 32", "June 30, 2025 and 2025-26"),
])
def test_grounded_references_pass(source, period):
    assert v.verify(dual(ref_audit(source, period), REF_ANSWER), REF_CONTEXT) == []


@pytest.mark.parametrize("source,period,extra", [
    ("a.pdf, Page 99, Clause (3)", "quarter ended 30-Jun-25", ""),           # page not in context
    ("a.pdf, Page 32, Clause (7)", "quarter ended 30-Jun-25", ""),           # clause not in context
    ("a.pdf, Page 32", "quarter ended 31-Dec-25", ""),                       # date not in context
    ("a.pdf, Page 32", "column 30th Jun 2024", ""),                          # right day, wrong year
    ("a.pdf, Page 32", "quarter ended 30-Jun-25 (Q3 FY26)", ""),             # quarter not derivable
    ("a.pdf, Page 32", "quarter ended 30-Jun-25 (FY19)", ""),                # fiscal year not derivable
    ("a.pdf, Page 32", "quarter ended 30-Jun-25", "; Employee cost 42,137"),  # real ungrounded figure
    ("a.pdf, Page 32", "quarter ended 30-Jun-25", "; threshold 15 per cent"),  # ungrounded threshold
])
def test_ungrounded_references_and_figures_fail(source, period, extra):
    assert "audit_fabricated_number" in v.verify(dual(ref_audit(source, period, extra), REF_ANSWER), REF_CONTEXT)


def test_abstention_may_name_the_asked_period():
    ans = {"answer_status": "unanswerable", "scope_verified": "not_applicable", "normalized_unit": "NONE",
           "extracted_values": [], "reconciliation": {"operation": "none", "formula": None, "computed_value": None,
                                                      "result_unit": "NONE", "invariant_check": "not_applicable"},
           "final_answer": "Not disclosed.", "abstention_reason": "No Q2 FY27 data."}
    ok = "### Financial Reconciliation Audit\n- **Scope Verified:** not applicable\n- **Abstention Reason:** No figures for Q2 FY27 (quarter ended 30.09.2026)."
    assert v.verify(dual(ok, ans), REF_CONTEXT) == []
    assert "audit_fabricated_number" in v.verify(dual(ok + " Revenue was 9,999 crore.", ans), REF_CONTEXT)
