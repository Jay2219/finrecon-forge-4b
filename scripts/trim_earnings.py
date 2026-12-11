"""Trim oversized training filings to their financial pages and zip them in batches.

    python scripts/trim_earnings.py

Originals in data/raw stay untouched. Trimmed copies go to data/trimmed/.
A filing is trimmed if it is over 10 MB or 35 pages. A page is dropped only if it has
readable text that is clearly not financial; scanned pages are always kept.
"""
from __future__ import annotations

import re
import subprocess
import zipfile

from pypdf import PdfReader, PdfWriter

from organize_pdfs import DATA, load, path_of

MAX_BYTES, MAX_PAGES, BATCH_BYTES = 10 * 1024 * 1024, 35, 55 * 1000 * 1000
OUT = DATA / "trimmed"
STATEMENT = re.compile(
    r"revenue from operations|total income|interest earned|profit (before|after|for the)|balance sheet|"
    r"cash flows?|segment (revenue|results|assets)|earnings per|notes? (to|forming)|financial results|"
    r"total (assets|equity|expenses)|capital adequacy|non[- ]performing", re.I)
FIGURE = re.compile(r"\d{1,3}(?:,\d{2,3})+|\d+\.\d{2}")


def page_texts(path) -> list[str]:
    raw = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True).stdout
    return raw.decode("utf-8", "replace").split("\f")


def financial(text: str) -> bool:
    if len(text.strip()) < 200:  # probably a scanned page: cannot judge, so keep
        return True
    figures = len(FIGURE.findall(text))
    return figures >= 40 or (figures >= 8 and bool(STATEMENT.search(text)))


def trim(source, target) -> tuple[int, int]:
    reader = PdfReader(source)
    texts = page_texts(source)
    total = len(reader.pages)
    keep = [i for i in range(total) if financial(texts[i] if i < len(texts) else "")]
    if not keep or (total <= MAX_PAGES and source.stat().st_size <= MAX_BYTES):
        keep = list(range(total))
    target.parent.mkdir(parents=True, exist_ok=True)
    if len(keep) == total:
        target.write_bytes(source.read_bytes())
    else:
        writer = PdfWriter()
        for i in keep:
            writer.add_page(reader.pages[i])
        writer.compress_identical_objects(remove_identicals=True, remove_orphans=True)
        writer.write(target)
        if target.stat().st_size > source.stat().st_size:
            target.write_bytes(source.read_bytes())
            return total, total
    return total, len(keep)


def main() -> None:
    files = []
    for row in load():
        if row["split"] != "train" or row["source"] != "nse":
            continue
        source, target = path_of(row), OUT / row["file"]
        try:
            before, after = trim(source, target)
        except Exception as exc:  # damaged PDF: pass it through unchanged and say so
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            before = after = 0
            print(f"UNREADABLE {row['file']}: {exc}")
        files.append(target)
        size = source.stat().st_size
        if size > MAX_BYTES or before > MAX_PAGES:
            print(f"{row['file']:28} {size / 1e6:5.1f} MB {before:3}p -> {target.stat().st_size / 1e6:5.1f} MB {after:3}p")

    for old in DATA.glob("earnings_batch*.zip"):
        old.unlink()
    batches, used = [[]], 0
    for f in files:
        size = f.stat().st_size
        if batches[-1] and used + size > BATCH_BYTES:
            batches.append([])
            used = 0
        batches[-1].append(f)
        used += size
    for n, batch in enumerate(batches, 1):
        name = DATA / f"earnings_batch{n}.zip"
        with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
            for f in batch:
                z.write(f, f"nse/{f.name}")
        print(f"{name.name}: {len(batch)} PDFs, {name.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
