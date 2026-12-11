"""Validate and SHA-256 lock data/eval_frozen_300.jsonl (PRD 5.1).

    python scripts/lock_eval.py lock     # validate, then write the .sha256 file
    python scripts/lock_eval.py check    # confirm the locked file is unchanged

Row: {"id", "split": "A"|"B"|"C", "question", "context", "source_docs": [...], "gold": {FinRecon JSON}}
"""
from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from verify import read_jsonl, verify  # noqa: E402

EVAL = ROOT / "data" / "eval_frozen_300.jsonl"
LOCK = EVAL.with_suffix(".sha256")
MANIFEST = ROOT / "data" / "manifest.csv"


def digest() -> str:
    return hashlib.sha256(EVAL.read_bytes()).hexdigest()


def validate(rows: list[dict]) -> list[str]:
    problems: list[str] = []
    docs: dict[str, str] = {}
    if MANIFEST.exists():
        with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
            docs = {r["file"].strip(): r["split"].strip() for r in csv.DictReader(f)}
    else:
        problems.append("data/manifest.csv is missing, cannot prove the temporal split")

    ids = Counter(r.get("id") for r in rows)
    problems += [f"duplicate or empty id: {i!r}" for i, n in ids.items() if n > 1 or not i]
    splits = Counter(r.get("split") for r in rows)
    if splits != Counter(A=100, B=100, C=100):
        problems.append(f"need 100 rows each in A/B/C, got {dict(splits)}")
    traps = sum(r.get("split") == "B" and (r.get("gold") or {}).get("answer_status") == "unanswerable" for r in rows)
    if traps != 40:
        problems.append(f"split B needs 40 unanswerable traps, got {traps}")

    for row in rows:
        rid = row.get("id")
        if not (row.get("question") and row.get("context") and row.get("gold")):
            problems.append(f"{rid}: question, context and gold are required")
            continue
        if errors := verify(row["gold"], row["context"], require_audit=False):
            problems.append(f"{rid}: gold fails verifier {errors}")
        sources = row.get("source_docs") or []
        if not sources:
            problems.append(f"{rid}: source_docs is empty")
        problems += [f"{rid}: {d} is not an eval-split document" for d in sources if docs.get(d) != "eval"]
    return problems


def main() -> None:
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command not in ("lock", "check"):
        sys.exit(__doc__)
    if not EVAL.exists():
        sys.exit(f"{EVAL} does not exist yet")
    if command == "check":
        if not LOCK.exists():
            sys.exit("Not locked yet")
        if LOCK.read_text().split()[0] != digest():
            sys.exit("CHANGED: eval set no longer matches its lock")
        print("OK: eval set matches its lock")
        return
    if LOCK.exists():
        sys.exit(f"Already locked ({LOCK.name}); delete it by hand only if you mean to re-freeze")
    if problems := validate(read_jsonl(EVAL)):
        sys.exit("\n".join(problems[:50] + [f"{len(problems)} problem(s); not locked"]))
    LOCK.write_text(f"{digest()}  {EVAL.name}\n")
    print("Locked:", LOCK.read_text().strip())


if __name__ == "__main__":
    main()
