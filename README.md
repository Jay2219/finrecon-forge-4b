# FinRecon-Forge-4B

A 4B open model for reconciling figures in Indian financial filings, where every answer carries its evidence and is re-checked by plain Python.

![license](https://img.shields.io/badge/license-Apache--2.0-blue)

Indian filings mix lakhs, crores and millions, standalone and consolidated columns, and pages of boilerplate. A fluent answer with a wrong figure is worse than no answer. FinRecon-Forge-4B is a LoRA fine-tune of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) that answers in a fixed two-block format, and a deterministic verifier decides whether each answer can be trusted.

- **Adapter:** [jay2219/FinRecon-Forge-4B](https://huggingface.co/jay2219/FinRecon-Forge-4B) (Round 1, the adapter every number here comes from; also on [Kaggle](https://www.kaggle.com/models/jay9122/finrecon-forge-4b)). Round 2 lives at [jay2219/adaption_indian_financial_reconciliat](https://huggingface.co/jay2219/adaption_indian_financial_reconciliat).
- **Base model:** Qwen/Qwen3.5-4B (Apache-2.0).
- **Results and method:** [docs/RESULTS.md](docs/RESULTS.md).

## What the model outputs

````text
### Financial Reconciliation Audit
- Scope Verified: ...   - Source & Citation: ...   - Verbatim Evidence: ...
- Unit Normalization: ...   - Reconciliation Math: ...   - Conclusion: ...

```json
{ "answer_status": "answered | unanswerable | partially_answerable",
  "scope_verified": "consolidated | standalone | regulatory | not_applicable",
  "extracted_values": [ { "raw_value": "4,927.87", "raw_unit": "INR_CRORE", "normalized_value": 4927.87,
                          "verbatim_span": "...exact text from the filing..." } ],
  "reconciliation": { "formula": "(968.732 / 1570.659) * 100", "computed_value": 61.68, "result_unit": "PERCENT" },
  "abstention_reason": null }
```
````

`src/verify.py` checks, with no model involved, that every quoted span is an exact substring of the filing, every raw value appears in its span, lakh/crore/million conversions are right, the formula only uses extracted numbers and its result matches `computed_value`, and that undisclosed figures are declined rather than guessed. `src/harness.py` adds an optional page-density filter for long filings and one repair retry driven by the verifier's error codes.

## Results

Frozen exam: 300 questions from filings published after 1 October 2026, hashed before training and never used for tuning or uploaded to the data-adaptation service. Split A is clean, B is out-of-distribution with unanswerable traps, C is split A's questions buried in filler pages. 95% intervals are cluster bootstrap over documents.

| | Base Qwen3.5-4B | Round 1 |
| :--- | :--- | :--- |
| **Answer accuracy**, dev (100 held-out questions) | 55% | **82%** |
| **Answer accuracy**, frozen A | 65% | **90%** |
| **Answer accuracy**, frozen B | 68% | **94%** |
| **Answer accuracy**, frozen C | 61% | **87%** |
| Fully verified, dev | 0% | 78% |
| Fully verified, frozen A / B / C | 0% / 0% / 0% | 84% / 51% / 77% |

*Answer accuracy* is the right answer status and final value, parsed leniently. *Fully verified* additionally needs the exact output contract, evidence, arithmetic and scope label, so the untuned base scores 0% there for format reasons alone. Read the first row as the model comparison and the second as the production bar.

Read these with the caveats:

- **Split B strict score:** 39 of its 44 standalone-versus-consolidated questions fail only on the scope label (the key says `not_applicable`, the model says `consolidated` or `standalone`). We report the score as is.
- **Split C:** all 100 prompts ran (prefill chunking removed the memory failures). Fully verified falls from 84% on A to 77% on the same questions in filler pages (9 lost, 2 gained, McNemar p = 0.065). C was run with the page filter and A without, so this is suggestive, not a pure noise test. Base scores 61% answer accuracy on C (all 100 rows ran, 0% fully verified).
- **Round 2** (0% replay data) ties Round 1 on dev (78% each, p = 1.0), and the one-retry harness added one question, within noise.
- Weakest areas: cross-table reconciliation (52% on dev) and energy, telecom and FMCG filings (42%). Samples are small.

## Repository layout

```text
src/          verifier, harness, schema, prompt, eval runner, scorer, failure-mode report
scripts/      data pipeline: filings manifest, eval build and lock, training-set build, merge gate
tests/        pytest suite (verifier, harness, eval pipeline, data helpers)
data/         dev set (100), frozen eval (300) with its SHA-256 lock, filings manifest
runs/         every prediction file and report behind the numbers above
notebooks/    Kaggle notebook for the dev evaluation
docs/         results and method
```

## Quickstart

Python 3.12. No GPU is needed to verify, score or test.

```powershell
pip install -r requirements.txt
python -m pytest -q
python scripts/lock_eval.py check     # confirms the frozen exam is byte-identical to its lock
```

Check any model output file against its filings:

```powershell
python src/verify.py outputs.jsonl --report report.json      # rows need "context" and "output"
```

## Reproduce the numbers

**Score the included predictions (no GPU).** `score_eval.py` takes one prediction file, so join the splits first:

```powershell
Get-Content runs/frozen/round1_?.jsonl | Set-Content round1_all.jsonl
python src/score_eval.py --eval data/eval_frozen_300.jsonl --pred round1_all.jsonl
python src/failure_modes.py --eval data/dev_val_100.jsonl --pred round1=runs/dev_eval/round1_plain.jsonl
```

**Re-run the model (GPU, about 45 s per question on a T4).**

```powershell
pip install -r requirements-eval.txt
python src/eval_runner.py --eval data/eval_frozen_300.jsonl --out runs/mine.jsonl --backend hf `
  --model Qwen/Qwen3.5-4B --adapter jay2219/FinRecon-Forge-4B `
  --adapter-revision fb33e66b2f0871849fdfc87104ec9e178cf9a660 --dtype float16 --mode plain
```

Qwen3.5 must be loaded with `AutoModelForImageTextToText`, never `AutoModelForCausalLM`; `src/assert_qwen35_lora.py` checks that the adapter really attached to the language-model weights. On a T4 (no bf16) use `--dtype float16`; prompts above about 7,000 tokens can exceed 16 GB, and `--device-map balanced` splits the model over two GPUs. `--mode harness` turns on the page filter and repair retry. Runs resume: finished question ids are skipped.

`notebooks/dev_eval_kaggle.ipynb` runs base, Round 1 and Round 2 on the dev set in both modes. It expects a Kaggle dataset containing `src/` and `data/dev_val_100.jsonl` (see `kernel-metadata.json`); create your own and update `dataset_sources`.

## Rebuild the data

The training set is not stored in this repository. It is rebuilt from public filings listed in `data/manifest.csv` (NSE results, RBI and SEBI circulars), using only documents dated before 1 October 2026; `scripts/build_train.py` never reads the evaluation folder.

```powershell
python -m venv .venv ; .venv/Scripts/python -m pip install -r requirements.txt
python scripts/organize_pdfs.py init        # folders and manifest template
python scripts/organize_pdfs.py fetch       # download rows that have a url
python scripts/organize_pdfs.py check       # dates, train/eval split, duplicates
python scripts/build_train.py               # verified seed set and 100-question dev set
python scripts/merge_adaption.py data/<export>.jsonl   # gate an adapted export through the verifier
```

`merge_adaption.py` keeps an adapted row only if it passes `verify.py`, otherwise it substitutes our verified row and records the pair for preference training, so every training row is verifier-clean. The evaluation set is built and locked with `scripts/build_eval.py` and `scripts/lock_eval.py lock`; the lock stores the SHA-256 of `data/eval_frozen_300.jsonl`.

## Limitations

The model is evaluated on text extracted from NSE, RBI and SEBI documents from one period; other formats and years are untested. Frozen-exam splits have 100 questions each, so intervals are wide. The verifier proves that numbers and spans come from the filing and that the arithmetic is right; it cannot prove the model picked the right line item.

## License

Apache-2.0, see [LICENSE](LICENSE). Filings and circulars belong to their publishers.
