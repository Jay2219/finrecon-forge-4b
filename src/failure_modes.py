"""Compact scorecard and top failure modes for one or more prediction files.

    python src/failure_modes.py --eval data/dev_val_100.jsonl --pred base_plain=runs/a.jsonl --pred r1_plain=runs/b.jsonl

Failure mode = first verifier error code of a wrong row, or `wrong_answer` (verifier clean, gold mismatch),
or `no_prediction`. Grouped by sector, task_type and noisy vs clean. Dev data only.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict

from score_eval import build_rows, metrics, read_jsonl


def _truthy(v) -> bool:
    return v is True or str(v).strip().lower() in {"true", "1", "yes"}


def mode_of(row: dict) -> str:
    if not row["answered"]:
        return "no_prediction"
    errs = row["s"].get("errors") or []
    if not errs:
        return "wrong_answer"
    m = re.match(r"[A-Za-z_]+", str(errs[0]))
    return m.group(0) if m else "unknown_error"


def breakdown(eval_rows: list[dict], preds: dict[str, dict], top: int = 5) -> dict:
    rows = build_rows(eval_rows, preds)
    meta = {r["id"]: r for r in eval_rows}
    dims = {"sector": lambda r: meta[r["id"]].get("sector", "?"),
            "task_type": lambda r: r["task"] or "?",
            "noisy_vs_clean": lambda r: "noisy" if _truthy(meta[r["id"]].get("noisy")) else "clean"}
    out = {}
    for dim, key in dims.items():
        groups = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        table = {}
        for g, rs in sorted(groups.items()):
            fails = [r for r in rs if not r["s"]["correct"]]
            table[g] = {"n": len(rs), "accuracy": 100 * (len(rs) - len(fails)) / len(rs),
                        "top_failures": Counter(mode_of(r) for r in fails).most_common(top)}
        out[dim] = table
    return out


def scorecard(eval_rows: list[dict], preds: dict[str, dict]) -> dict:
    m = metrics(build_rows(eval_rows, preds))
    rows = build_rows(eval_rows, preds)
    m["retry_rate_pct"] = 100 * sum(r["retried"] for r in rows) / len(rows)
    m["tokens_per_row"] = sum(r["tokens"] for r in rows) / len(rows)
    return m


def fmt(v, nd=1) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--pred", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    ev = read_jsonl(a.eval)
    cols = ["accuracy", "answer_accuracy", "exact_recon_acc", "unit_conv_acc", "wrong_nums_per_100", "verbatim_span_match", "abstention_f1",
            "retry_rate_pct", "tokens_per_row"]
    print(f"{'run':<22}" + "".join(f"{c:>20}" for c in cols))
    all_preds = {}
    for spec in a.pred:
        name, _, path = spec.partition("=")
        preds = {p["id"]: p for p in read_jsonl(path)}
        all_preds[name] = preds
        sc = scorecard(ev, preds)
        print(f"{name:<22}" + "".join(f"{fmt(sc.get(c)):>20}" for c in cols) + f"   n_pred={len(preds)}")
    for name, preds in all_preds.items():
        print(f"\n=== {name}: top {a.top} failure modes ===")
        for dim, table in breakdown(ev, preds, a.top).items():
            print(f"-- by {dim}")
            for g, v in table.items():
                fm = ", ".join(f"{k}x{c}" for k, c in v["top_failures"]) or "none"
                print(f"   {g:<34} n={v['n']:<4} acc={v['accuracy']:5.1f}%  {fm}")


if __name__ == "__main__":
    main()
