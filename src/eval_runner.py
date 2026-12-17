"""Run a model over an eval file and write one prediction per line (resumable).

    python src/eval_runner.py --eval data/eval_frozen_300.jsonl --out runs/qwen_base.jsonl \
        --backend hf --model Qwen/Qwen3.5-4B [--adapter path] [--mode harness]
    python src/eval_runner.py ... --backend gguf --model models/finrecon-Q4_K_M.gguf
    python src/eval_runner.py ... --backend api --model deepseek-v3.2 --base-url https://.../v1 \
        --api-key-env API_KEY --price-in 0.28 --price-out 0.42      (prices in USD per million tokens)

--mode plain sends one prompt. --mode harness adds the page-density filter and one verified repair
(src/harness.py). The output file is appended row by row, so a Kaggle or Colab restart skips finished ids.
Each prediction line: id, output, prompt_tokens, completion_tokens, cost_usd, seconds, retried, first_errors.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Callable

import harness
from prompting import SYSTEM, user_message

Generate = Callable[[list[dict]], tuple[str, int, int]]  # messages -> (text, prompt_tokens, completion_tokens)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ---- backends ----------------------------------------------------------------------------------------
def hf_backend(model_name: str, adapter: str | None = None, max_new_tokens: int = 1536,
               adapter_revision: str = "main", dtype: str = "bfloat16",
               device_map: str = "auto", prefill_chunk_size: int | None = None) -> Generate:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # never AutoModelForCausalLM for Qwen3.5

    tok = AutoTokenizer.from_pretrained(model_name)
    kw = {"device_map": device_map}
    if device_map == "skewed":  # most weights on GPU 0, so GPU 1 keeps free memory for long-prompt logits
        kw = {"device_map": "auto", "max_memory": {0: "8GiB", 1: "14GiB"}}
    model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=getattr(torch, dtype), **kw)
    assert "CausalLM" not in type(model).__name__, "Qwen3.5 must load with AutoModelForImageTextToText"
    if adapter:
        from assert_qwen35_lora import attach_adapter, check_lora, lora_stats
        model = attach_adapter(model, adapter, adapter_revision)
        print("LoRA verified:", check_lora(lora_stats(model)))
    model.eval()
    # The full-attention layers build an n x n score matrix: ~900 MiB extra at 7,600 tokens, which overflows a 16 GB T4.
    # Processing the prompt in chunks gives the same result with a peak near 6 GiB.
    chunk = {"prefill_chunk_size": prefill_chunk_size} if prefill_chunk_size else {}

    def generate(messages: list[dict]) -> tuple[str, int, int]:
        try:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        torch.cuda.empty_cache()
        try:
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, **chunk)
        except torch.cuda.OutOfMemoryError:  # one oversized prompt must not kill a multi-hour run: score it as a miss
            torch.cuda.empty_cache()
            print(f"CUDA OOM on a {ids['input_ids'].shape[1]}-token prompt: recorded as empty output", flush=True)
            return "", int(ids["input_ids"].shape[1]), 0
        new = out[0][ids["input_ids"].shape[1]:]
        return tok.decode(new, skip_special_tokens=True), int(ids["input_ids"].shape[1]), int(new.shape[0])

    return generate


def gguf_backend(path: str, n_ctx: int = 16384, max_new_tokens: int = 1536) -> Generate:
    from llama_cpp import Llama

    llm = Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=-1, verbose=False)

    def generate(messages: list[dict]) -> tuple[str, int, int]:
        r = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=max_new_tokens)
        u = r.get("usage", {})
        return r["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

    return generate


def api_backend(model: str, base_url: str, api_key_env: str, max_new_tokens: int = 1536, retries: int = 3) -> Generate:
    """Any OpenAI-compatible /chat/completions endpoint. Exact token counts come from the response usage block."""
    key = os.environ.get(api_key_env, "")
    if not key:
        raise SystemExit(f"set the {api_key_env} environment variable")
    url = base_url.rstrip("/") + "/chat/completions"

    def generate(messages: list[dict]) -> tuple[str, int, int]:
        body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_new_tokens}).encode()
        for attempt in range(retries):
            req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    r = json.load(resp)
                u = r.get("usage", {})
                return r["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt * 3)
        raise RuntimeError("unreachable")

    return generate


# ---- run loop ----------------------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    ids = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            pass  # a half-written last line from a killed run is simply redone
    return ids


def run_eval(rows: list[dict], generate: Generate, out_path: str | Path, mode: str = "plain",
             price_in: float = 0.0, price_out: float = 0.0, limit: int | None = None,
             budget_tokens: int = 6000, log: Callable[[str], None] = lambda m: print(m, flush=True)) -> int:
    """Write one prediction per row; returns how many were newly generated. Safe to call again after a crash."""
    if mode not in ("plain", "harness"):
        raise ValueError("mode must be plain or harness")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out_path)
    todo = [r for r in rows if r["id"] not in finished][: limit if limit else None]
    if out_path.exists() and out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
        with open(out_path, "ab") as f:  # a killed run left a partial last line: close it so the next record stays intact
            f.write(b"\n")
    t_start = time.time()
    log(f"start: {len(todo)} rows to do, {len(finished)} already finished, mode={mode}")
    with open(out_path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            usage = [0, 0]

            def counted(messages: list[dict]) -> str:
                text, p, c = generate(messages)
                usage[0] += p or estimate_tokens(" ".join(m["content"] for m in messages))
                usage[1] += c or estimate_tokens(text)
                return text

            t0 = time.time()
            if mode == "harness":
                res = harness.run(counted, row["context"], row["question"], budget_tokens=budget_tokens)
                output, retried, first = res.output, res.retried, res.first_errors
            else:
                output = counted([{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": user_message(row["context"], row["question"])}])
                retried, first = False, []
            rec = {"id": row["id"], "output": output, "prompt_tokens": usage[0], "completion_tokens": usage[1],
                   "cost_usd": (usage[0] * price_in + usage[1] * price_out) / 1e6, "seconds": round(time.time() - t0, 2),
                   "retried": retried, "first_errors": first, "mode": mode}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            elapsed = time.time() - t_start
            eta = elapsed / i * (len(todo) - i)
            log(f"[{i}/{len(todo)}] {row['id']} {rec['seconds']:.1f}s in={rec['prompt_tokens']} out={rec['completion_tokens']} "
                f"retried={retried} | elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m")
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["hf", "gguf", "api"], required=True)
    ap.add_argument("--model", required=True, help="HF id or merged BF16 folder, GGUF path, or API model name")
    ap.add_argument("--adapter", help="LoRA folder (hf backend); verified before the run")
    ap.add_argument("--adapter-revision", default="main", help="HF repo commit hash/branch of the adapter")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"], help="float16 on T4/P100 (no bf16)")
    ap.add_argument("--device-map", default="auto", help="'balanced' splits layers over two GPUs for long prompts")
    ap.add_argument("--prefill-chunk-size", type=int, help="process long prompts in chunks of this many tokens (fixes CUDA OOM at 7k+ tokens on 16 GB GPUs)")
    ap.add_argument("--mode", choices=["plain", "harness"], default="plain")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key-env", default="API_KEY")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.backend == "hf":
        gen = hf_backend(a.model, a.adapter, a.max_new_tokens, a.adapter_revision, a.dtype, a.device_map, a.prefill_chunk_size)
    elif a.backend == "gguf":
        gen = gguf_backend(a.model, max_new_tokens=a.max_new_tokens)
    else:
        if not a.base_url:
            raise SystemExit("--base-url is required for the api backend")
        gen = api_backend(a.model, a.base_url, a.api_key_env, a.max_new_tokens)
    n = run_eval(read_jsonl(a.eval), gen, a.out, a.mode, a.price_in, a.price_out, a.limit)
    print(f"done: {n} new predictions in {a.out}")


if __name__ == "__main__":
    main()
