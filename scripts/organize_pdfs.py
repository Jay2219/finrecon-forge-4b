"""PDF organizer driven by data/manifest.csv, with a strict temporal split.

    python scripts/organize_pdfs.py init    # folders + manifest template
    python scripts/organize_pdfs.py fetch   # download rows that have a url and no file yet
    python scripts/organize_pdfs.py adopt <folder>   # take PDFs you saved from the browser
    python scripts/organize_pdfs.py check   # dates, split, duplicates, counts
    python scripts/organize_pdfs.py zip     # build the three TRAIN-ONLY zips for Adaption

BSE/NSE often block scripted downloads: save those PDFs from the browser into
data/raw/<split>/<source>/ under the file name listed in the manifest.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import urllib.request
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.csv"
FIELDS = ["file", "source", "sector", "company", "published_date", "split", "url"]
SOURCES = ("bse", "nse", "sebi", "rbi")
TRAIN_START, CUTOFF, EVAL_END = date(2025, 1, 1), date(2026, 10, 1), date(2026, 12, 10)
TARGETS = {  # PRD 2.2: (min, max). "nse" holds all earnings filings (PRD's BSE + NSE counts combined).
    ("train", "nse"): (45, 55), ("train", "sebi"): (20, 20), ("train", "rbi"): (15, 15),
    ("eval", "nse"): (26, 30), ("eval", "sebi"): (8, 10), ("eval", "rbi"): (5, 8),
}
ZIPS = {"earnings_pre_oct26.zip": ("bse", "nse"), "sebi_pre_oct26.zip": ("sebi",), "rbi_pre_oct26.zip": ("rbi",)}


def path_of(row: dict) -> Path:
    return DATA / "raw" / row["split"] / row["source"] / row["file"]


def load() -> list[dict]:
    if not MANIFEST.exists():
        sys.exit("No data/manifest.csv. Run: python scripts/organize_pdfs.py init")
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def row_problems(row: dict) -> list[str]:
    name = row["file"]
    if row["split"] not in ("train", "eval") or row["source"] not in SOURCES:
        return [f"{name}: split must be train/eval and source one of {SOURCES}"]
    if not name.lower().endswith(".pdf") or Path(name).name != name:
        return [f"{name!r}: file must be a plain .pdf file name"]
    try:
        published = date.fromisoformat(row["published_date"])
    except ValueError:
        return [f"{name}: published_date must be YYYY-MM-DD"]
    low, high = (TRAIN_START, date(2026, 9, 30)) if row["split"] == "train" else (CUTOFF, EVAL_END)
    if not low <= published <= high:
        return [f"{name}: {published} is outside the {row['split']} window {low}..{high}"]
    return []


def init() -> None:
    for split in ("train", "eval"):
        for source in SOURCES:
            (DATA / "raw" / split / source).mkdir(parents=True, exist_ok=True)
    if not MANIFEST.exists():
        with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(FIELDS)
    print(f"Folders ready under {DATA / 'raw'}; list PDFs in {MANIFEST}")


def fetch() -> None:
    failed = 0
    for row in load():
        if problems := row_problems(row):
            print("SKIP", problems[0])
            continue
        target = path_of(row)
        if target.exists() or not row["url"].startswith("https://"):
            continue
        try:
            request = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
            if not body.startswith(b"%PDF"):
                raise ValueError("not a PDF (blocked or HTML page)")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            print("OK  ", row["file"])
        except Exception as exc:  # keep going; report every failure
            failed += 1
            print("FAIL", row["file"], exc)
    print(f"{failed} download(s) failed")


def check() -> bool:
    rows = load()
    problems, hashes, counts = [], {}, Counter()
    for row in rows:
        if bad := row_problems(row):
            problems += bad
            continue
        path = path_of(row)
        if not path.exists():
            problems.append(f"{row['file']}: missing at {path.relative_to(ROOT)}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            problems.append(f"{row['file']}: same content as {hashes[digest]}")
            continue
        hashes[digest] = row["file"]
        counts[(row["split"], row["source"])] += 1

    listed = {path_of(r) for r in rows if r["split"] and r["source"] and r["file"]}
    problems += [f"{p.relative_to(ROOT)}: not in manifest" for p in DATA.glob("raw/*/*/*.pdf") if p not in listed]

    for key, (low, high) in TARGETS.items():
        have = counts[key]
        print(f"{key[0]:5} {key[1]:4} {have:3} / {low}-{high} {'ok' if have >= low else 'SHORT'}")
    for line in problems:
        print("PROBLEM", line)
    return not problems


def adopt(folder: str) -> None:
    """Copy browser-saved PDFs into place, matching them by the file name at the end of the url."""
    saved = {p.name.lower(): p for p in Path(folder).expanduser().glob("*") if p.suffix.lower() == ".pdf"}
    done = missing = 0
    for row in load():
        if row_problems(row) or path_of(row).exists():
            continue
        source = saved.get(row["url"].rsplit("/", 1)[-1].lower())
        if source is None or not source.read_bytes().startswith(b"%PDF"):
            missing += 1
            continue
        path_of(row).parent.mkdir(parents=True, exist_ok=True)
        path_of(row).write_bytes(source.read_bytes())
        done += 1
    print(f"Copied {done}; still missing {missing}")


def make_zips() -> None:
    rows = load()
    check()
    digest = {path_of(r): hashlib.sha256(path_of(r).read_bytes()).hexdigest() for r in rows if path_of(r).exists()}
    held_out = {digest[path_of(r)] for r in rows if r["split"] == "eval" and path_of(r) in digest}
    for zip_name, sources in ZIPS.items():
        chosen = [r for r in rows if r["split"] == "train" and r["source"] in sources]
        bad = [r for r in chosen
               if row_problems(r) or path_of(r) not in digest or digest[path_of(r)] in held_out]
        if bad or not chosen:
            (DATA / zip_name).unlink(missing_ok=True)
            print(f"{zip_name}: SKIPPED, {len(bad)} file(s) missing, misdated or also in eval")
            continue
        with zipfile.ZipFile(DATA / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
            for row in chosen:
                z.write(path_of(row), f"{row['source']}/{row['file']}")
        print(f"{zip_name}: {len(chosen)} PDFs, {(DATA / zip_name).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    commands = {"init": init, "fetch": fetch, "check": check, "zip": make_zips}
    if len(sys.argv) == 3 and sys.argv[1] == "adopt":
        adopt(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in commands:
        commands[sys.argv[1]]()
    else:
        sys.exit(__doc__)
