import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

import eval_runner  # noqa: E402
import score_eval  # noqa: E402

DEV = [json.loads(line) for line in open(ROOT / "data" / "dev_val_100.jsonl", encoding="utf-8")]


def oracle(rows, break_first=False):
    """Mock model: answers with the verified completion keyed by the question in the user message."""
    by_q = {r["question"]: r["completion"] for r in rows}
    calls = []

    def generate(messages):
        calls.append(messages)
        question = messages[1]["content"].rpartition("Question: ")[2].strip()
        if break_first and len(messages) == 2:
            return "no json here", 100, 5
        return by_q[question], 1000, 200

    generate.calls = calls
    return generate


def test_plain_run_end_to_end(tmp_path):
    out = tmp_path / "p.jsonl"
    assert eval_runner.run_eval(DEV, oracle(DEV), out, "plain", price_in=1.0, price_out=2.0, log=lambda m: None) == 100
    preds = {p["id"]: p for p in score_eval.read_jsonl(out)}
    assert len(preds) == 100 and preds[DEV[0]["id"]]["cost_usd"] == pytest.approx((1000 * 1.0 + 200 * 2.0) / 1e6)
    rep = score_eval.report(DEV, preds, "doc", resamples=50)
    m = rep["sets"]["Overall"]["metrics"]
    assert m["n"] == 100 and m["accuracy"] == 100 and m["wrong_nums_per_100"] == 0 and m["abstention_f1"] == 100
    assert rep["sets"]["Overall"]["ci95"]["accuracy"] == [100, 100]
    assert rep["cost"]["usd_per_1k_filings"] == pytest.approx(1000 * (1000 * 1.0 + 200 * 2.0) / 1e6)


def test_checkpoint_resume_skips_finished_rows(tmp_path):
    out = tmp_path / "r.jsonl"
    gen = oracle(DEV)
    assert eval_runner.run_eval(DEV, gen, out, limit=40, log=lambda m: None) == 40
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "half-written')  # simulate a run killed mid-write
    gen2 = oracle(DEV)
    assert eval_runner.run_eval(DEV, gen2, out, log=lambda m: None) == 60
    assert len(gen2.calls) == 60
    assert len({p["id"] for p in score_eval.read_jsonl(out)}) == 100 == len(eval_runner.done_ids(out))


def test_harness_mode_repairs_once_and_counts_tokens(tmp_path):
    out = tmp_path / "h.jsonl"
    gen = oracle(DEV[:10], break_first=True)
    eval_runner.run_eval(DEV[:10], gen, out, "harness", log=lambda m: None)
    preds = score_eval.read_jsonl(out)
    assert all(p["retried"] and p["first_errors"] == ["schema"] for p in preds)
    assert len(gen.calls) == 20  # exactly one repair per row
    assert preds[0]["prompt_tokens"] == 1100 and preds[0]["completion_tokens"] == 205
    rep = score_eval.report(DEV[:10], {p["id"]: p for p in preds}, "doc", resamples=20)
    assert rep["sets"]["Overall"]["metrics"]["accuracy"] == 100 and rep["cost"]["harness_retry_rate_pct"] == 100


def test_wrong_outputs_and_missing_predictions_score_zero():
    rows = DEV[:20]
    preds = {r["id"]: {"id": r["id"], "output": "garbage"} for r in rows[:10]}  # 10 bad, 10 missing
    rep = score_eval.report(rows, preds, "company", resamples=20)
    assert rep["missing_predictions"] == 10 and rep["sets"]["Overall"]["metrics"]["accuracy"] == 0


def test_cluster_bootstrap_ci_brackets_the_estimate():
    rows = DEV
    preds = {}
    for i, r in enumerate(rows):  # every 4th prediction is wrong
        preds[r["id"]] = {"id": r["id"], "output": "garbage" if i % 4 == 0 else r["completion"]}
    rep = score_eval.report(rows, preds, "doc", resamples=300)
    acc, (lo, hi) = rep["sets"]["Overall"]["metrics"]["accuracy"], rep["sets"]["Overall"]["ci95"]["accuracy"]
    assert 60 < acc < 90 and lo <= acc <= hi and hi - lo > 0


def test_mcnemar_exact():
    assert score_eval.mcnemar_exact(0, 0) == 1.0
    assert score_eval.mcnemar_exact(5, 5) == 1.0
    assert score_eval.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert score_eval.mcnemar_exact(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)


def test_split_metrics_and_paired_filler_drop():
    rows = []
    for i, r in enumerate(DEV[:40]):
        rows.append({**r, "id": f"A-{i}", "split": "A", "pair_id": f"P{i}"})
        rows.append({**r, "id": f"C-{i}", "split": "C", "pair_id": f"P{i}"})
    preds = {}
    for x in rows:  # filler breaks the first 10 pairs' C twin only
        bad = x["split"] == "C" and int(x["id"].split("-")[1]) < 10
        preds[x["id"]] = {"id": x["id"], "output": "garbage" if bad else x["completion"], "cost_usd": 0.01, "prompt_tokens": 500, "completion_tokens": 100}
    rep = score_eval.report(rows, preds, "doc", resamples=50)
    assert rep["sets"]["A"]["metrics"]["accuracy"] == 100 and rep["sets"]["C"]["metrics"]["accuracy"] == 75
    p = rep["paired_A_to_C"]
    assert p["pairs"] == 40 and p["A_right_C_wrong"] == 10 and p["A_wrong_C_right"] == 0
    assert p["mcnemar_p"] == pytest.approx(2 / 1024)
    assert rep["sets"]["Overall"]["metrics"]["filler_drop_pts"] == pytest.approx(25)
    assert rep["cost"]["usd_per_1k_filings"] == pytest.approx(10.0)


def test_failure_modes_breakdown():
    import failure_modes
    rows = [json.loads(l) for l in open(ROOT / "data" / "dev_val_100.jsonl", encoding="utf-8")]
    preds = {r["id"]: {"id": r["id"], "output": r["gold"] if isinstance(r["gold"], str) else json.dumps(r["gold"])} for r in rows[:60]}
    out = failure_modes.breakdown(rows, preds)
    assert set(out) == {"sector", "task_type", "noisy_vs_clean"}
    assert sum(v["n"] for v in out["sector"].values()) == len(rows)
    fails = [m for v in out["task_type"].values() for m, _ in v["top_failures"]]
    assert "no_prediction" in fails
    assert failure_modes.scorecard(rows, preds)["accuracy"] > 50


def test_answer_accuracy_is_lenient_about_format_but_not_about_the_answer():
    row = next(r for r in DEV if json.loads(r["completion"].split("```json")[1].split("```")[0])["reconciliation"]["computed_value"] is not None)
    block = json.loads(row["completion"].split("```json")[1].split("```")[0])
    assert score_eval.answer_correct(row["completion"], row["gold"])
    block["extracted_values"][0]["raw_value"] = 1.5  # wrong format (a number, not the quoted text): still a right answer
    assert score_eval.answer_correct(json.dumps(block), row["gold"])
    block["reconciliation"]["computed_value"] += 1  # wrong number
    assert not score_eval.answer_correct(json.dumps(block), row["gold"])
    assert not score_eval.answer_correct("no json here", row["gold"])
