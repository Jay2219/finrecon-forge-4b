"""FinRecon output contract (PRD section 3.1)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

AnswerStatus = Literal["answered", "unanswerable", "partially_answerable"]
Scope = Literal["consolidated", "standalone", "regulatory", "not_applicable"]
# INR_MILLION / USD_MILLION go beyond the PRD list: several listed companies report in millions.
Unit = Literal[
    "INR_CRORE", "INR_LAKH", "INR_MILLION", "USD_MILLION",
    "PERCENT", "RATIO", "DAYS", "COUNT", "NONE",
]
Operation = Literal[
    "yoy_pct_change", "qoq_pct_change", "margin_pct", "sum_check",
    "difference", "unit_conversion", "direct_lookup", "none",
]
InvariantCheck = Literal["pass", "fail", "not_applicable"]


class Strict(BaseModel):
    # strict=True: "11.2" is not accepted where a number is required.
    model_config = ConfigDict(extra="forbid", strict=True)


class ExtractedValue(Strict):
    metric: str = Field(min_length=1)
    period: str = Field(min_length=1)
    raw_value: str = Field(min_length=1)
    raw_unit: Unit
    normalized_value: float
    source_doc: str = Field(min_length=1)
    page_or_note: str = Field(min_length=1)
    verbatim_span: str = Field(min_length=1)


class Reconciliation(Strict):
    operation: Operation
    formula: Optional[str]
    computed_value: Optional[float]
    result_unit: Unit
    invariant_check: InvariantCheck


class FinReconAnswer(Strict):
    answer_status: AnswerStatus
    scope_verified: Scope
    normalized_unit: Unit
    extracted_values: list[ExtractedValue]
    reconciliation: Reconciliation
    final_answer: str = Field(min_length=1)
    abstention_reason: Optional[str]
