# FinRecon-Forge-4B

Plan documents are in `Plan/`.

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest -q
```

## Day 1 data steps

1. `python scripts/organize_pdfs.py init`
2. Add one row per PDF to `data/manifest.csv`, then `python scripts/organize_pdfs.py fetch` (or save PDFs from the browser).
3. `python scripts/organize_pdfs.py check`, then `zip` (train split only; eval PDFs are never uploaded).
4. `.venv/Scripts/python scripts/build_eval.py`, check `data/eval_spotcheck_20.md` against the PDFs, then `python scripts/lock_eval.py lock`.

## Verify an exported dataset

`python src/verify.py data/export.jsonl --out data/adapt_verified_train.jsonl --report data/verify_report.json`

Differences from the PRD: all earnings filings come from NSE (listed as `nse`); `INR_MILLION` and `USD_MILLION` units were added, and formula operands must come from extracted values.

Training zips: `python scripts/trim_earnings.py`, then `python scripts/audit_zips.py`. The eval builder needs a local environment: `python -m venv .venv`, then `.venv/Scripts/python -m pip install -r requirements.txt`.

Training data: `.venv/Scripts/python scripts/build_train.py` (pre-1-October filings only). The shared prompt is in `src/prompting.py`.
