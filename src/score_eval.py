"""Score a predictions file against the frozen eval with cluster-bootstrap confidence intervals.

    python src/score_eval.py --eval data/eval_frozen_300.jsonl --pred runs/qwen_base.jsonl [--cluster doc_id] [--out report.json]

Metrics (per Overall, Split A, Split B, Split C):
  exact_recon_acc      accuracy on cross_table_reconciliation rows
  wrong_nums_per_100   extracted figures that do not appear in the context, per 100 rows
  unit_conv_acc        accuracy on unit_conversion_lakh_crore rows
  verbatim_span_match  share of answered rows whose every verbatim_span is in the context
  abstention_f1        F1 of saying "unanswerable" when gold does
  accuracy             overall correct (verify.py plus gold match): the "fully verified" bar
  answer_accuracy      right answer status and, when the gold has one, the right computed value. It parses the output's
                       JSON leniently and ignores format, evidence and the scope label, so it compares models that do not
                       follow the output contract (an untuned base model scores 0 on accuracy but not here)
Paired: A->C filler-noise drop (accuracy on A minus on its filler twin in C) with McNemar's exact p-value.
Cost: $/1,000 filings from the cost_usd the runner logged.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from verify import close, contains_number, parse_output, score, squash

METRICS = ("accuracy", "answer_accuracy", "exact_recon_acc", "unit_conv_acc", "wrong_nums_per_100", "verbatim_span_match", "abstention_f1")


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written line left by an interrupted run
    return rows


def span_match(output: str, context: str) -> bool | None:
    """True/False for an answered prediction; None when it abstained (no spans to judge)."""
    try:
        ans = parse_output(output)
    except (ValidationError, ValueError, TypeError):
        return False
    if ans.answer_status == "unanswerable":
        return None
    flat = squash(context)
    return bool(ans.extracted_values) and all(squash(v.verbatim_span) in flat for v in ans.extracted_values)


def answer_correct(output: str, gold: str | dict) -> bool:
    """Lenient answer check: same answer_status and, if the gold has a computed value, a matching one."""
    truth = parse_output(gold)
    blocks = re.findall(r"\{.*\}", output or "", re.S)
    for block in reversed(blocks):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or data.get("answer_status") != truth.answer_status:
            return False
        want = truth.reconciliation.computed_value
        if truth.answer_status == "unanswerable" or want is None:
            return True
        got = (data.get("reconciliation") or {}).get("computed_value")
        return isinstance(got, (int, float)) and close(got, want)
    return False


def build_rows(eval_rows: list[dict], preds: dict[str, dict]) -> list[dict]:
    rows = []
    for r in eval_rows:
        p = preds.get(r["id"])
        output = p["output"] if p else ""
        s = score(output, r["context"], r["gold"])
        rows.append({"id": r["id"], "split": r.get("split", "ALL"), "task": r.get("task_type", ""), "pair": r.get("pair_id"),
                     "doc": r.get("doc_id", r["id"]), "company": r.get("company_id", r["id"]), "s": s,
                     "ans": answer_correct(output, r["gold"]) if p else False,
                     "span": span_match(output, r["context"]) if p else False, "answered": p is not None,
                     "cost": (p or {}).get("cost_usd", 0.0), "tokens": (p or {}).get("prompt_tokens", 0) + (p or {}).get("completion_tokens", 0),
                     "retried": bool((p or {}).get("retried")), "c_correct": None})
    by_pair = defaultdict(dict)
    for x in rows:
        if x["pair"]:
            by_pair[x["pair"]][x["split"]] = x
    for pair in by_pair.values():  # attach the filler twin's outcome to the clean row, so a pair is one unit
        if "A" in pair and "C" in pair:
            pair["A"]["c_correct"] = pair["C"]["s"]["correct"]
    return rows


def pct(num: float, den: float) -> float | None:
    return 100 * num / den if den else None


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    recon = [x for x in rows if x["task"] == "cross_table_reconciliation"]
    unit = [x for x in rows if x["task"] == "unit_conversion_lakh_crore"]
    spans = [x["span"] for x in rows if x["span"] is not None]
    tp = sum(x["s"]["abstain_pred"] and x["s"]["abstain_gold"] for x in rows)
    fp = sum(x["s"]["abstain_pred"] and not x["s"]["abstain_gold"] for x in rows)
    fn = sum(x["s"]["abstain_gold"] and not x["s"]["abstain_pred"] for x in rows)
    pairs = [x for x in rows if x["c_correct"] is not None]
    return {
        "n": n,
        "accuracy": pct(sum(x["s"]["correct"] for x in rows), n),
        "answer_accuracy": pct(sum(x["ans"] for x in rows), n),
        "exact_recon_acc": pct(sum(x["s"]["correct"] for x in recon), len(recon)),
        "unit_conv_acc": pct(sum(x["s"]["correct"] for x in unit), len(unit)),
        "wrong_nums_per_100": 100 * sum(x["s"]["wrong_numbers"] for x in rows) / n,
        "verbatim_span_match": pct(sum(spans), len(spans)),
        "abstention_f1": pct(2 * tp, 2 * tp + fp + fn),
        "filler_drop_pts": (pct(sum(x["s"]["correct"] for x in pairs), len(pairs)) - pct(sum(x["c_correct"] for x in pairs), len(pairs))) if pairs else None,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant pairs: b = A right/C wrong, c = A wrong/C right."""
    k = b + c
    if not k:
        return 1.0
    tail = sum(math.comb(k, i) for i in range(min(b, c) + 1)) / 2 ** k
    return min(1.0, 2 * tail)


def paired(rows: list[dict]) -> dict:
    pairs = [x for x in rows if x["c_correct"] is not None]
    b = sum(x["s"]["correct"] and not x["c_correct"] for x in pairs)
    c = sum(not x["s"]["correct"] and x["c_correct"] for x in pairs)
    return {"pairs": len(pairs), "A_right_C_wrong": b, "A_wrong_C_right": c, "mcnemar_p": mcnemar_exact(b, c)}


def bootstrap(rows: list[dict], cluster: str = "doc", resamples: int = 1000, seed: int = 0) -> dict:
    """95% percentile CI per metric, resampling whole clusters (documents or companies) with replacement."""
    groups = defaultdict(list)
    for x in rows:
        groups[x[cluster]].append(x)
    keys = list(groups)
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(resamples):
        sample = [x for k in (rng.choice(keys) for _ in keys) for x in groups[k]]
        for name, value in metrics(sample).items():
            if value is not None and name != "n":
                draws[name].append(value)
    ci = {}
    for name, vals in draws.items():
        vals.sort()
        ci[name] = [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]
    return ci


def report(eval_rows: list[dict], preds: dict[str, dict], cluster: str = "doc", resamples: int = 1000) -> dict:
    rows = build_rows(eval_rows, preds)
    out = {"cluster": cluster, "resamples": resamples, "missing_predictions": sum(not x["answered"] for x in rows), "sets": {}}
    names = ["Overall"] + sorted({x["split"] for x in rows if x["split"] != "ALL"})
    for name in names:
        sub = rows if name == "Overall" else [x for x in rows if x["split"] == name]
        out["sets"][name] = {"metrics": metrics(sub), "ci95": bootstrap(sub, cluster, resamples)}
    out["paired_A_to_C"] = paired(rows)
    n = len(rows)
    out["cost"] = {"usd_per_1k_filings": 1000 * sum(x["cost"] for x in rows) / n if n else 0.0,
                   "tokens_per_filing": sum(x["tokens"] for x in rows) / n if n else 0.0,
                   "harness_retry_rate_pct": 100 * sum(x["retried"] for x in rows) / n if n else 0.0}
    return out


def fmt(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def print_report(rep: dict) -> None:
    print(f"clusters: {rep['cluster']} | resamples: {rep['resamples']} | missing predictions: {rep['missing_predictions']}")
    for name, block in rep["sets"].items():
        m, ci = block["metrics"], block["ci95"]
        print(f"\n[{name}] n={m.get('n')}")
        for k in METRICS:
            lo_hi = ci.get(k)
            print(f"  {k:22} {fmt(m.get(k)):>7}" + (f"   95% CI [{lo_hi[0]:.1f}, {lo_hi[1]:.1f}]" if lo_hi else ""))
    p = rep["paired_A_to_C"]
    if p["pairs"]:
        drop = rep["sets"]["Overall"]["metrics"].get("filler_drop_pts")
        print(f"\nA->C filler-noise drop: {fmt(drop)} pts over {p['pairs']} pairs "
              f"(A right/C wrong {p['A_right_C_wrong']}, A wrong/C right {p['A_wrong_C_right']}), McNemar exact p = {p['mcnemar_p']:.4f}")
    c = rep["cost"]
    print(f"\ncost: ${c['usd_per_1k_filings']:.2f} per 1,000 filings | {c['tokens_per_filing']:.0f} tokens/filing | harness retries {c['harness_retry_rate_pct']:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--cluster", choices=["doc", "company"], default="doc")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args()
    preds = {p["id"]: p for p in read_jsonl(a.pred)}
    rep = report(read_jsonl(a.eval), preds, a.cluster, a.resamples)
    print_report(rep)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
