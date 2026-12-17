import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

import harness  # noqa: E402
from assert_qwen35_lora import check_lora  # noqa: E402
from verify import squash, verify  # noqa: E402

DEV = ROOT / "data" / "dev_val_100.jsonl"
FILLER = ("[PAGE_{n}]\nRegistered Office: 1 Example Road, Mumbai. CIN: L12345MH2000PLC000000\n"
          "Website: www.example.com E-mail: investor@example.com\nForward-looking statements disclaimer. "
          "Dear Sir, Yours faithfully, For and on behalf of the Board of Directors. Place: Mumbai Date: 1 Oct\n")


def rows(n=12):
    with open(DEV, encoding="utf-8") as f:
        return [json.loads(next(f)) for _ in range(n)]


def test_split_pages_roundtrip():
    r = rows(1)[0]
    pages = harness.split_pages(r["context"])
    assert "".join(p.text for p in pages) == r["context"]


def test_filler_scores_below_financial_pages():
    r = next(x for x in rows() if x["task_type"] == "single_table_extraction")
    fin = max(harness.density(p.text) for p in harness.split_pages(r["context"]))
    assert fin > 20 > harness.density(FILLER.format(n=1))


@pytest.mark.parametrize("i", range(12))
def test_filter_drops_filler_keeps_answer_pages(i):
    r = rows()[i]
    if r["gold"]["answer_status"] != "answered":
        pytest.skip("abstention")
    filler = "".join(FILLER.format(n=900 + k) for k in range(8))
    noisy = filler + r["context"].rstrip("\n") + "\n" + filler
    out = harness.filter_pages(noisy, r["question"])
    assert len(out) < len(noisy)
    assert "Example Road" not in out
    for ev in r["gold"]["extracted_values"]:
        assert squash(ev["verbatim_span"]) in squash(out)


def test_one_retry_repairs_with_exact_errors():
    r = rows(1)[0]
    calls = []

    def gen(messages):
        calls.append(messages)
        return "not json" if len(calls) == 1 else r["completion"]

    res = harness.run(gen, r["context"], r["question"])
    assert res.ok and res.retried and res.first_errors == ["schema"]
    assert len(calls) == 2 and "- schema:" in calls[1][-1]["content"] and calls[1][-2]["content"] == "not json"


def test_never_more_than_one_retry():
    r = rows(1)[0]
    calls = []

    def gen(messages):
        calls.append(1)
        return "still bad"

    res = harness.run(gen, r["context"], r["question"], retries=5)
    assert not res.ok and len(calls) == 2


def test_no_retry_when_first_answer_passes():
    r = rows(1)[0]
    calls = []
    res = harness.run(lambda m: (calls.append(1), r["completion"])[1], r["context"], r["question"])
    assert res.ok and not res.retried and len(calls) == 1


def test_verification_uses_original_context():
    r = next(x for x in rows() if x["gold"]["answer_status"] == "answered")
    res = harness.run(lambda m: r["completion"], r["context"], r["question"])
    assert verify(r["completion"], r["context"]) == [] and res.ok


def test_check_lora():
    good = {"base.model.language_model.layers.0.q_proj.lora_A.weight": 0.1,
            "base.model.language_model.layers.0.q_proj.lora_B.weight": 0.02}
    assert check_lora(good)["lora_B_nonzero"] == 1
    for bad in ({}, {"vision_tower.x.lora_B.weight": 1.0},
                {"model.language_model.l.lora_A.weight": 0.1, "model.language_model.l.lora_B.weight": 0.0}):
        with pytest.raises(AssertionError):
            check_lora(bad)


def test_adapter_revision_is_passed_to_peft(monkeypatch):
    import types

    import assert_qwen35_lora as aql
    import eval_runner

    calls = []
    fake = types.ModuleType("peft")
    fake.PeftModel = type("PeftModel", (), {"from_pretrained": staticmethod(
        lambda model, adapter, **kw: calls.append((adapter, kw)) or "attached")})
    monkeypatch.setitem(sys.modules, "peft", fake)
    assert aql.attach_adapter("m", "org/repo", "abc123") == "attached"
    assert aql.attach_adapter("m", "org/repo") == "attached"
    assert calls == [("org/repo", {"revision": "abc123"}), ("org/repo", {"revision": "main"})]
    import inspect
    assert inspect.signature(eval_runner.hf_backend).parameters["adapter_revision"].default == "main"
    for mod in (aql, eval_runner):
        assert "--adapter-revision" in inspect.getsource(mod)
