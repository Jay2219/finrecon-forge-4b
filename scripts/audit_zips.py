"""Check every PDF inside data/earnings_batch*.zip still carries its financial pages.

    python scripts/audit_zips.py
"""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

from pypdf import PdfReader

from organize_pdfs import DATA
from trim_earnings import FIGURE, STATEMENT, page_texts


def numeric_pages(path: Path) -> tuple[int, int, int]:
    """(pages with figures, statement pages, pages without readable text)."""
    texts = page_texts(path)
    if texts and not texts[-1].strip():
        texts = texts[:-1]
    counts = [(len(FIGURE.findall(t)), bool(STATEMENT.search(t)), len(t.strip()) < 200) for t in texts]
    return (sum(f >= 8 for f, _, _ in counts), sum(f >= 8 and s for f, s, _ in counts), sum(e for _, _, e in counts))


def main() -> None:
    flagged, total = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for batch in sorted(DATA.glob("earnings_batch*.zip")):
            with zipfile.ZipFile(batch) as z:
                for name in z.namelist():
                    total += 1
                    body, file = z.read(name), Path(name).name
                    try:
                        pages = len(PdfReader(io.BytesIO(body)).pages)
                    except Exception as exc:
                        flagged.append(f"{batch.name} {file}: CORRUPT ({exc})")
                        continue
                    copy = Path(tmp) / file
                    copy.write_bytes(body)
                    figures, statements, blank = numeric_pages(copy)
                    original = DATA / "raw" / "train" / "nse" / file
                    before = numeric_pages(original)[1] if original.exists() else statements
                    if statements < before:
                        flagged.append(f"{batch.name} {file}: OVER-TRIMMED, statement pages {before} -> {statements}")
                    elif statements == 0:
                        kind = "scanned, cannot check" if blank >= pages / 2 else "no statement table in text"
                        flagged.append(f"{batch.name} {file}: {kind} ({pages}p, {figures} numeric, {blank} without text)")
    print(f"{total} PDFs checked, {len(flagged)} flagged")
    print("\n".join(flagged))


if __name__ == "__main__":
    main()
