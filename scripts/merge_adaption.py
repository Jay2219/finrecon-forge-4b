"""Deterministic hybrid gate: merge Adaption's export with our verified completions.

Usage: python scripts/merge_adaption.py data/<adaption_export>.jsonl [--out-dir data]

Outputs
  visualize_adaption_audit.parquet   row-level audit log (for Visualize Collections)
  train_autoscientist_sft.parquet    prompt, completion, source + the audit columns, 100% verified (one file for Visualize and AutoScientist)
  train_autoscientist_dpo.parquet    prompt, chosen (ours), rejected (Adaption's failing rewrite)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompting import SYSTEM, user_message  # noqa: E402
from verify import _FENCE, parse_output, verify  # noqa: E402

COMPUTED_TOL = 0.005  # 0.5 percent

QMARK = "\n\nQuestion: "
ADAPTED_COLUMNS = ("chosen", "enhanced_completion")  # canary exports use chosen; full runs use enhanced_completion


def question_of(prompt: str) -> str:
    head, sep, q = prompt.rpartition(QMARK)
    if not sep or head != SYSTEM:
        raise ValueError("prompt is not SYSTEM + '\\n\\nQuestion: ...'")
    return q.strip()


def inference_prompt(context: str, question: str) -> str:
    """The exact single string used at inference time (system + user turn)."""
    return f"{SYSTEM}\n\n{user_message(context, question)}"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_unit(completion: str) -> str:
    try:
        return json.loads(_FENCE.findall(completion)[-1]).get("normalized_unit", "NONE")
    except Exception:
        return "UNKNOWN"


def errors_of(output, context: str) -> list[str]:
    if not isinstance(output, str) or not output.strip():
        return ["empty"]
    try:
        return sorted(set(verify(output, context)))
    except Exception as exc:  # a malformed row must be a failure, not a crash
        return [f"exception:{type(exc).__name__}"]


def drift(ours: str, theirs: str) -> list[str]:
    """Ways Adaption's answer departs from our verified gold: status, or computed_value dropped, invented or moved."""
    try:
        a, b = parse_output(ours), parse_output(theirs)
    except Exception:
        return []  # unparseable adapted output is already reported by verify
    out = []
    if a.answer_status != b.answer_status:
        out.append(f"drift_status:{a.answer_status}->{b.answer_status}")
    want, got = a.reconciliation.computed_value, b.reconciliation.computed_value
    if want is not None and got is None:
        out.append("drift_computed_value_null")
    elif want is None and got is not None:
        out.append("drift_computed_value_invented")
    elif want is not None and abs(got - want) > COMPUTED_TOL * max(abs(want), 1e-9):
        out.append("drift_computed_value_changed")
    return out


def check_dev_prompts(dev_path: Path) -> tuple[int, int]:
    rows = read_jsonl(dev_path)
    same = sum(
        inference_prompt(r["context"], r["question"]) == f"{r['system']}\n\n{r['user']}"
        and r["system"] == SYSTEM and r["user"] == user_message(r["context"], r["question"])
        for r in rows
    )
    return same, len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--dev", default=str(ROOT / "data" / "dev_val_100.jsonl"))
    a = ap.parse_args()
    out = Path(a.out_dir)

    audit, sft, dpo = [], [], []
    for r in read_jsonl(Path(a.export)):
        ctx = r.get("context") or r.get("original_context") or ""
        prompt = inference_prompt(ctx, question_of(r["prompt"]))
        ours = r["completion"]
        theirs = next((r[k] for k in ADAPTED_COLUMNS if r.get(k)), None)
        if theirs is None:
            raise SystemExit(f"no adapted column found (looked for {ADAPTED_COLUMNS}); columns: {list(r)}")
        ours_err, their_err = errors_of(ours, ctx), errors_of(theirs, ctx)
        if ours_err:
            raise SystemExit(f"our own completion fails verify.py: {ours_err}")
        their_err = their_err + (drift(ours, theirs) if not their_err else [])
        passed = not their_err
        score, top = r.get("checklist_total_score"), r.get("checklist_max_score")
        audit.append({
            "task_type": r["task_type"], "sector": r["sector"], "source_unit": source_unit(ours),
            "checklist_pct": round(100 * score / top, 1) if score is not None and top else None,
            "adaption_passed": passed, "failure_reason": ",".join(their_err),
            "context_tokens": len(ctx) // 4,  # estimate: 4 characters per token
        })
        sft.append({"prompt": prompt, "completion": theirs if passed else ours,
                    "source": "adaption_chosen" if passed else "verified_fallback", **audit[-1],
                    "kept_in_sft": passed})
        if not passed:
            dpo.append({"prompt": prompt, "chosen": ours, "rejected": theirs or "",
                        "failure_reason": ",".join(their_err),
                        "task_type": r["task_type"], "sector": r["sector"]})

    for name, rows in (("visualize_adaption_audit", audit), ("train_autoscientist_sft", sft), ("train_autoscientist_dpo", dpo)):
        pq.write_table(pa.Table.from_pylist(rows), out / f"{name}.parquet")

    kept = sum(s["source"] == "adaption_chosen" for s in sft)
    ctxs = [r.get("context") or r.get("original_context") for r in read_jsonl(Path(a.export))]
    final_ok = sum(not errors_of(s["completion"], c) for s, c in zip(sft, ctxs))
    same, n = check_dev_prompts(Path(a.dev))
    print(f"rows {len(audit)} | chosen kept {kept} | verified fallbacks {len(sft) - kept} | DPO pairs {len(dpo)}")
    print(f"SFT verify.py pass {final_ok}/{len(sft)}")
    print(f"dev prompt format identical to inference_prompt: {same}/{n}")
    if final_ok != len(sft) or same != n:
        raise SystemExit("gate failed")


if __name__ == "__main__":
    main()
