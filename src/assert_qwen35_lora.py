"""Check that a LoRA adapter really sits on Qwen3.5-4B's language model.

Qwen3.5 is a multimodal checkpoint: load it with AutoModelForImageTextToText, never AutoModelForCausalLM
(which silently drops or renames the language_model.* weights). Usage:

    python src/assert_qwen35_lora.py --adapter path/to/adapter [--base Qwen/Qwen3.5-4B]
"""
from __future__ import annotations

import argparse

BASE = "Qwen/Qwen3.5-4B"


def check_lora(tensors: dict[str, float]) -> dict:
    """tensors maps parameter name -> max absolute value. Pure function, testable without a GPU."""
    lora = {n: m for n, m in tensors.items() if "lora_" in n}
    on_lm = {n: m for n, m in lora.items() if "language_model" in n}
    if not lora:
        raise AssertionError("no lora_ tensors found: adapter missing or not attached")
    if not on_lm:
        raise AssertionError(f"{len(lora)} lora_ tensors, none on language_model.*: adapter hit the wrong module tree")
    b_nonzero = [n for n, m in on_lm.items() if "lora_B" in n and m > 0]
    if not b_nonzero:
        raise AssertionError("all lora_B tensors on language_model.* are zero: the adapter is untrained or failed to load")
    if any(m != m or m == float("inf") for m in on_lm.values()):
        raise AssertionError("NaN or inf in lora_ tensors")
    return {"lora_total": len(lora), "lora_language_model": len(on_lm), "lora_B_nonzero": len(b_nonzero),
            "lora_outside_language_model": len(lora) - len(on_lm)}


def lora_stats(model) -> dict[str, float]:
    """Max absolute value of every lora_ parameter of a loaded PEFT model."""
    return {n: p.detach().abs().max().float().item() for n, p in model.named_parameters() if "lora_" in n}


def attach_adapter(model, adapter: str, adapter_revision: str = "main"):
    """Attach a PEFT adapter (local folder or HF repo id) pinned to a git revision of the repo."""
    from peft import PeftModel
    return PeftModel.from_pretrained(model, adapter, revision=adapter_revision)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-revision", default="main", help="HF repo commit hash/branch of the adapter")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"], help="float16 on T4/P100")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(a.base, torch_dtype=getattr(torch, a.dtype), device_map="auto")
    cls = type(model).__name__
    assert "CausalLM" not in cls, f"loaded {cls}; Qwen3.5 must use AutoModelForImageTextToText"
    assert any("language_model" in n for n, _ in model.named_parameters()), "base model has no language_model.* parameters"
    model = attach_adapter(model, a.adapter, a.adapter_revision)
    print(cls, check_lora(lora_stats(model)))
    print("OK")


if __name__ == "__main__":
    main()
