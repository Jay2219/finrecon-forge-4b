"""Build data/manifest.csv with PDF links and sizes. Reads listing pages only; downloads no PDFs.

    python scripts/collect_links.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime

from organize_pdfs import CUTOFF, EVAL_END, MANIFEST, TRAIN_START

TRAIN_END = date(2026, 9, 30)
SEBI_LIST = "https://www.sebi.gov.in/sebiweb/ajax/home/getnewslistinfo.jsp"
RBI_LIST = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx"
NSE_API = "https://www.nseindia.com/api/corporate-announcements?index=equities&"

LARGE = {  # same companies in train (Q4 FY26, Q1 FY27) and eval (Q2 FY27)
    "it": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "banking": ["HDFCBANK", "ICICIBANK", "SBIN", "BAJFINANCE", "KOTAKBANK"],
    "pharma": ["SUNPHARMA", "DRREDDY", "CIPLA", "APOLLOHOSP"],
    "auto_infra": ["TMPV", "M&M", "MARUTI", "LT"],
    "energy_telecom_fmcg": ["RELIANCE", "BHARTIARTL", "HINDUNILVR", "ITC", "NTPC"],
}
MID_TRAIN = {
    "it": ["PERSISTENT", "KPITTECH", "CYIENT"], "banking": ["FEDERALBNK", "CUB"],
    "pharma": ["AJANTPHARM", "ALKEM"], "auto_infra": ["CEATLTD", "KEI", "SUPREMEIND"],
    "energy_telecom_fmcg": ["RADICO", "DEEPAKNTR"],
}
MID_EVAL = {  # never in train: out-of-company split
    "it": ["ZENSARTECH", "SONATSOFTW"], "banking": ["KARURVYSYA", "CANFINHOME"],
    "pharma": ["NATCOPHARM", "GRANULES"], "auto_infra": ["SONACOMS", "TIMKEN"],
    "energy_telecom_fmcg": ["VGUARD", "VINATIORGA"],
}


def get(url: str, data: dict | None = None, method: str | None = None):
    body = urllib.parse.urlencode(data).encode() if data else None
    request = urllib.request.Request(
        url, data=body, method=method,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*", "Referer": url.split("?")[0]})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if method == "HEAD":
                    return response.headers
                return response.read().decode("utf-8", "replace")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)


def size_kb(url: str) -> int | None:
    try:
        return int(get(url, method="HEAD")["Content-Length"]) // 1024
    except Exception:
        return None


def parse_day(text: str, fmt: str = "%b %d, %Y") -> date:
    return datetime.strptime(text, fmt).date()


def split_of(day: date) -> str | None:
    if TRAIN_START <= day <= TRAIN_END:
        return "train"
    return "eval" if CUTOFF <= day <= EVAL_END else None


def row(source, sector, company, day, url, kb, name):
    return {"file": re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".pdf", "source": source, "sector": sector,
            "company": company, "published_date": day.isoformat(), "split": split_of(day), "url": url, "size_kb": kb}


def spread(items: list, n: int) -> list:
    """n items evenly spaced through a date-ordered list."""
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def sebi() -> list[dict]:
    found = []
    for page in range(30):
        text = get(SEBI_LIST, dict(
            nextValue=1, next="n", search="", fromDate="", toDate="", fromYear="", toYear="", deptId="", sid=1,
            ssid=7, smid=0, ssidhidden=7, intmid=-1, sText="Legal", ssText="Circulars", smText="", doDirect=page))
        items = re.findall(r"<td>(\w{3} \d\d, \d{4})</td>\s*<td><a href=['\"]([^'\"]+)['\"][^>]*?title=\"([^\"]*)\"", text)
        found += [(parse_day(d), u, html.unescape(t)) for d, u, t in items]
        if not items or parse_day(items[-1][0]) < date(2026, 1, 1):
            break
    out = []
    for split, want in (("train", 20), ("eval", 10)):
        pool = [f for f in found if split_of(f[0]) == split and f[0].year == 2026]
        for day, url, title in spread(pool, want):
            if not url.lower().endswith(".pdf"):
                match = re.search(r"file=(https://[^'\"&]+?\.pdf)", get(url), re.I)
                if not match:
                    continue
                url = match.group(1)
            out.append(row("sebi", "regulatory", "SEBI", day, url, size_kb(url), f"sebi_{day}_{title[:40]}"))
    return out


def rbi() -> list[dict]:
    day, pool = None, []
    for tr in re.findall(r"<tr.*?</tr>", get(RBI_LIST), re.S):
        if header := re.search(r'class="tableheader"[^>]*><b>(\w{3} \d\d, \d{4})</b>', tr):
            day = parse_day(header.group(1))
            continue
        title = re.search(r"id=\d+>(.*?)</a>", tr, re.S)
        link = re.search(r"href='(https://rbidocs[^']+\.pdf)'", tr, re.I)
        if not (day and title and link and split_of(day)):
            continue
        name = " ".join(html.unescape(title.group(1)).split())
        # A train document amended on/after the cutoff would leak post-cutoff text.
        updated = re.search(r"[Uu]pdated as on (\w+ \d\d?, \d{4})", name)
        if split_of(day) == "train" and updated and parse_day(updated.group(1), "%B %d, %Y") >= CUTOFF:
            continue
        pool.append((day, link.group(1), name))
    out = []
    for split, want in (("train", 15), ("eval", 8)):
        sized = [(d, u, n, size_kb(u)) for d, u, n in pool if split_of(d) == split]
        small = [s for s in sized if s[3] is None or s[3] <= 5000]
        for d, u, n, kb in spread(small, want):
            short = re.sub(r"(?i)master directions?|reserve bank of india|[()]", " ", n).strip()
            out.append(row("rbi", "regulatory", "RBI", d, u, kb, f"rbi_{d}_{short[:40]}"))
    return out


def results_filing(symbol: str, start: date, end: date):
    """The largest 'financial results' attachment a company filed in the window."""
    query = urllib.parse.urlencode(
        {"symbol": symbol, "from_date": start.strftime("%d-%m-%Y"), "to_date": end.strftime("%d-%m-%Y")})
    best = None
    for a in json.loads(get(NSE_API + query)):
        about = f"{a.get('desc', '')} {a.get('attchmntText', '')}".lower()
        url = a.get("attchmntFile") or ""
        wanted = "financial result" in about or "financial result updates" in about
        skip = any(w in about for w in ("newspaper", "transcript", "presentation", "intimation", "scheduled"))
        size = re.match(r"([\d.]+)\s*(KB|MB)", a.get("fileSize") or "")
        if not (wanted and not skip and url.lower().endswith(".pdf") and size):
            continue
        kb = int(float(size.group(1)) * (1024 if size.group(2) == "MB" else 1))
        if kb <= 30_000 and (best is None or kb > best[2]):
            best = (parse_day(a["an_dt"][:11], "%d-%b-%Y"), url, kb)
    return best


def earnings() -> tuple[list[dict], list[str]]:
    out, missing = [], []
    q4 = (date(2026, 4, 1), date(2026, 6, 30), "q4fy26")
    q1 = (date(2026, 7, 1), TRAIN_END, "q1fy27")
    q2 = (CUTOFF, EVAL_END, "q2fy27")
    for group, windows in ((LARGE, (q4, q1, q2)), (MID_TRAIN, (q1,)), (MID_EVAL, (q2,))):
        for sector, symbols in group.items():
            for symbol in symbols:
                for start, end, quarter in windows:
                    try:
                        found = results_filing(symbol, start, end)
                    except Exception as exc:
                        found = None
                        print("ERR", symbol, quarter, exc, file=sys.stderr)
                    if found:
                        day, url, kb = found
                        out.append(row("nse", sector, symbol, day, url, kb, f"{symbol}_{quarter}"))
                    else:
                        missing.append(f"{symbol} {quarter}")
                    time.sleep(0.4)
    return out, missing


def main() -> None:
    if MANIFEST.exists() and len(MANIFEST.read_text(encoding="utf-8-sig").strip().splitlines()) > 1:
        if "--force" not in sys.argv:
            sys.exit("data/manifest.csv already has rows; pass --force to overwrite")
    filings, missing = earnings()
    rows = sebi() + rbi() + filings
    MANIFEST.parent.mkdir(exist_ok=True)
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["split"], r["source"], r["file"])))
    for split in ("train", "eval"):
        for source in ("nse", "sebi", "rbi"):
            group = [r for r in rows if (r["split"], r["source"]) == (split, source)]
            mb = sum(r["size_kb"] or 0 for r in group) / 1024
            print(f"{split:5} {source:4} {len(group):3} files {mb:7.1f} MB, unknown size: {sum(r['size_kb'] is None for r in group)}")
    print("No results filing found:", missing or "none")


if __name__ == "__main__":
    main()
