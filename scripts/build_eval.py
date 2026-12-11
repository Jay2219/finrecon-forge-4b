"""Build data/eval_frozen_300.jsonl from post-cutoff filings (PRD 5.1). Deterministic: same inputs, same bytes.

    .venv/Scripts/python scripts/build_eval.py     # write the file and the spot-check sheet (refuses once locked)

A: 100 clean items. B: 60 unseen/cross-table items + 40 unanswerable traps. C: the 100 A questions with filler pages,
so A vs C measures the noise drop on identical questions (pair_id links them). Cluster bootstrap on doc_id.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter

from organize_pdfs import DATA
from tables import clean, find_tables, renderings, table_rows

sys.path.insert(0, str(DATA.parent / "src"))
from verify import verify  # noqa: E402

OUT = DATA / "eval_frozen_300.jsonl"
SPOT = DATA / "eval_spotcheck_20.md"
SEED = 20261001
CAP = 4  # questions per table within a split
FACTOR = {"INR_CRORE": 1.0, "INR_MILLION": 0.1, "INR_LAKH": 0.01}
# Pages whose heading text is too garbled to auto-detect scope or unit; checked by hand.
OVERRIDES = [("ZENSARTECH_q2fy27.pdf", 3, "standalone", "INR_MILLION")]
COMPANY = {"LT": "Larsen & Toubro", "BHARTIARTL": "Bharti Airtel", "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank",
           "BAJFINANCE": "Bajaj Finance", "TMPV": "Tata Motors Passenger Vehicles", "NTPC": "NTPC", "CIPLA": "Cipla", "WIPRO": "Wipro", "GRANULES": "Granules India",
           "TCS": "TCS", "M_M": "Mahindra & Mahindra", "TECHM": "Tech Mahindra", "RELIANCE": "Reliance Industries", "KOTAKBANK": "Kotak Mahindra Bank",
           "SUNPHARMA": "Sun Pharma", "APOLLOHOSP": "Apollo Hospitals", "TIMKEN": "Timken India", "VINATIORGA": "Vinati Organics",
           "ZENSARTECH": "Zensar Technologies", "VGUARD": "V-Guard", "NATCOPHARM": "Natco Pharma"}
CUR, PREV, YAGO, H1, H1P = ("Q2 FY27 (quarter ended 30 Sep 2026)", "Q1 FY27 (quarter ended 30 Jun 2026)",
                            "Q2 FY26 (quarter ended 30 Sep 2025)", "H1 FY27 (half year ended 30 Sep 2026)",
                            "H1 FY26 (half year ended 30 Sep 2025)")
PERIODS = (CUR, PREV, YAGO, H1, H1P)
# (document fragment, page, line pattern, printed value, unit, question)
TITLES = {  # short subject for each document, used in the question
    "Digital_Payments": "RBI document on card-based digital payment transactions", "Call_Notice": "RBI directions on call, notice and term money markets",
    "Non-resident": "RBI document on non-resident investment in debt instruments", "Margin_Framework": "SEBI circular on the margin framework for commodity derivatives",
    "Credit_Valuation": "RBI directions on Credit Valuation Adjustment (CVA) for commercial banks", "White_Label_ATM": "RBI directions for White Label ATM Operators",
    "Cash_Withdrawal": "RBI directions on cash withdrawal transactions", "Accredited": "SEBI circular on the framework for Accredited Investors",
    "periodicity_of": "SEBI circular on the periodicity of KYC review and registration of FPIs", "Know_Your_Client": "SEBI circular on the Know Your Client (KYC) process",
    "Margin_Waiver": "SEBI circular on margin treatment of Early Pay-in transactions", "Cooling_off": "SEBI circular on the cooling off period for offers for sale by private listed InvITs",
}
REGULATORY = [
 ("Digital_Payments",12,r"Small merchants Not exceeding","0.40","PERCENT","What is the maximum debit card MDR for small merchants on physical POS infrastructure or online card transactions?"),
 ("Digital_Payments",12,r"Small merchants Not exceeding","0.30","PERCENT","What is the maximum debit card MDR for small merchants on QR code-based card acceptance infrastructure?"),
 ("Digital_Payments",12,r"Other merchants Not exceeding","0.90","PERCENT","What is the maximum debit card MDR for non-small ('other') merchants on physical POS infrastructure or online card transactions?"),
 ("Digital_Payments",12,r"Other merchants Not exceeding","0.80","PERCENT","What is the maximum debit card MDR for non-small ('other') merchants on QR code-based card acceptance infrastructure?"),
 ("Call_Notice",3,r"inclusive of 14 days","14","DAYS","Notice Money covers tenors up to and including how many days (excluding overnight)?"),
 ("Call_Notice",5,r"100 per cent of capital funds","100","PERCENT","What is the call, notice and term money borrowing limit for Payments Banks and Regional Rural Banks on a daily average basis in a reporting fortnight, as a percentage of capital funds?"),
 ("Call_Notice",5,r"125 per cent of capital funds","125","PERCENT","What is the call, notice and term money borrowing limit for Payments Banks and Regional Rural Banks on any given day, as a percentage of capital funds?"),
 ("Call_Notice",5,r"2\.0 per cent of aggregate deposits","2.0","PERCENT","What is the Co-operative Banks' call and notice money borrowing limit as a percentage of aggregate deposits?"),
 ("Call_Notice",6,r"225 per cent of Net Owned","225","PERCENT","What is the Primary Dealers' call and notice money borrowing limit as a percentage of Net Owned Fund?"),
 ("Call_Notice",6,r"400 per cent of Net","400","PERCENT","Term money plus inter-corporate deposit borrowings of Primary Dealers may not exceed what percentage of Net Owned Fund?"),
 ("Call_Notice",6,r"200 per cent of NOF","200","PERCENT","What is the term money borrowing limit for the NBFC category, as a percentage of Net Owned Fund?"),
 ("Call_Notice",7,r"only after 14 days","14","DAYS","A term money transaction can be terminated only after how many days?"),
 ("Non-resident",16,r"not exceeding 10 per cent","10","PERCENT","Under the Voluntary Retention Route, repo borrowing or lending by an FPI may not exceed what percentage of its VRR investments?"),
 ("Non-resident",17,r"at least 75 per cent of its CPS","75","PERCENT","Under the VRR, what minimum percentage of its Committed Portfolio Size must an FPI invest within three months of allotment?"),
 ("Non-resident",17,r"stipulated level of 75 per cent","75","PERCENT","Under the VRR, what percentage of CPS is the stipulated minimum asset level during the retention period?"),
 ("Margin_Framework",1,r"^Low 6%","6","PERCENT","What is the minimum Initial Margin for Low volatility category commodity derivatives (non-agri)?"),
 ("Margin_Framework",1,r"^8% 8%","8","PERCENT","What is the minimum Initial Margin for Medium volatility category commodity derivatives (non-agri)?"),
 ("Margin_Framework",1,r"^10% 10%","10","PERCENT","What is the minimum Initial Margin for High volatility category commodity derivatives (non-agri)?"),
 ("Margin_Framework",1,r"^10% 10%","3","DAYS","What is the minimum Margin Period of Risk, in days, for High volatility category commodity derivatives?"),
 ("Credit_Valuation",6,r"CVA capital requirement equal to 100 per cent","100","PERCENT","Under the alternate treatment for CVA risk, a bank sets its CVA capital requirement equal to what percentage of the base amount named in the excerpt?"),
 ("Credit_Valuation",8,r"50 per cent is the supervisory correlation","50","PERCENT","What is the supervisory correlation parameter in the CVA capital formula?"),
 ("Credit_Valuation",9,r"discounting is set at 5 per cent","5","PERCENT","What interest rate is used for discounting in the CVA calculation?"),
 ("White_Label_ATM",4,r"net worth of at least","100","INR_CRORE","What minimum net worth must a non-bank entity have to be a White Label ATM operator?"),
 ("Cash_Withdrawal",6,r"shall not exceed 1%","1","PERCENT","Customer charges on cash withdrawals at Point-of-Sale (PoS) terminals shall not exceed what percentage of the transaction amount?"),
 ("Accredited",2,r"shall be INR 5 crore","5","INR_CRORE","What minimum securities market exposure applies to an individual, HUF, family trust or sole proprietorship for Manager-led accreditation?"),
 ("Accredited",2,r"INR 20 crore in the case","20","INR_CRORE","What minimum securities market exposure applies to a body corporate for Manager-led accreditation?"),
 ("periodicity_of",1,r"10 years in case of SWAGAT","10","COUNT","For how many years is a SWAGAT-FI's subsequent registration block?"),
 ("periodicity_of",2,r"15 days prior to current validity","15","DAYS","At least how many days before its registration validity expires must an FPI pay the continuance fee?"),
 ("Know_Your_Client",8,r"within 3 working days","3","DAYS","Within how many working days must an intermediary provide a PROI client's KYC information to the KRA?"),
 ("Margin_Waiver",1,r"up to 100% of such securities","100","PERCENT","Up to what percentage of the sale value of the securities (EPI value) is available to the client as margin for other positions, when shares are sold through an Early Pay-in (EPI) block?"),
 ("Cooling_off",2,r"8 weeks","8","COUNT","What is the cooling off period, in weeks, for an offer for sale by a private listed InvIT with illiquid units?"),
]
# (topic asked for, words that must be absent from the excerpt)
ABSENT_METRICS = [("EBITDA", ["ebitda"]), ("order book value", ["order book"]), ("employee headcount", ["headcount", "number of employees"]),
                  ("attrition rate", ["attrition"]), ("capital expenditure guidance", ["capital expenditure", "capex"]),
                  ("average revenue per user", ["arpu", "average revenue per user"]), ("gross NPA ratio", ["npa", "non performing", "non-performing"]),
                  ("market share", ["market share"]), ("dealer count", ["dealer"]), ("R&D spend as a share of revenue", ["research", "r&d"])]
ABSENT_PERIODS = [("Q3 FY27 (quarter ended 31 December 2026)", ["december 31, 2026", "31st december, 2026", "31.12.2026"]),
                  ("Q4 FY27 (quarter ended 31 March 2027)", ["march 31, 2027", "31st march, 2027", "31.03.2027"]),
                  ("full year FY27", ["march 31, 2027", "31.03.2027"])]




def company(ticker: str) -> str:
    return COMPANY.get(ticker, ticker.title())
def value(metric, period, raw, unit, number, doc, page, line):
    return {"metric": metric, "period": period, "raw_value": raw, "raw_unit": unit, "normalized_value": number,
            "source_doc": doc, "page_or_note": f"Page {page}", "verbatim_span": line}


def gold(scope, unit, values, operation, formula, computed, result_unit, answer):
    return {"answer_status": "answered", "scope_verified": scope, "normalized_unit": unit, "extracted_values": values,
            "reconciliation": {"operation": operation, "formula": formula, "computed_value": computed,
                               "result_unit": result_unit, "invariant_check": "pass" if operation == "sum_check" else "not_applicable"},
            "final_answer": answer, "abstention_reason": None}


def abstain(reason):
    return {"answer_status": "unanswerable", "scope_verified": "not_applicable", "normalized_unit": "NONE", "extracted_values": [],
            "reconciliation": {"operation": "none", "formula": None, "computed_value": None, "result_unit": "NONE",
                               "invariant_check": "not_applicable"},
            "final_answer": "The excerpt does not disclose this.", "abstention_reason": reason}




def manifest() -> list[dict]:
    return list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8")))


def load_tables() -> list[dict]:
    trained = {r["company"] for r in manifest() if r["split"] == "train" and r["source"] == "nse"}
    tables = []
    for row in sorted((r for r in manifest() if r["split"] == "eval" and r["source"] == "nse"), key=lambda r: r["file"]):
        doc, ticker = row["file"], row["file"].split("_q2fy27")[0]
        found = {t["scope"]: t for t in find_tables(doc)}
        for name, number, scope, unit in OVERRIDES:
            if name == doc:
                text = renderings(doc)["poppler"][number - 1]
                found[scope] = {"doc": doc, "page": number, "scope": scope, "unit": unit, "text": text, "rows": table_rows(text)}
        for t in found.values():
            tables.append({**t, "ticker": ticker, "unseen": row["company"] not in trained,
                           "key": (ticker, t["scope"])})
    return tables


def amount(table: dict, metric_row: dict, i: int, label: str | None = None) -> dict:
    raw = metric_row["raw"][i]
    number = round(float(raw.replace(",", "")) * FACTOR[table["unit"]], 4)
    return value(label or metric_row["metric"], PERIODS[i], raw, table["unit"], number, table["doc"], table["page"], metric_row["line"])


def item(table, context, question, answer, kind, subtype):
    return {"question": question, "context": context, "source_docs": [table["doc"]], "doc_id": table["doc"],
            "company_id": table["ticker"], "unseen_company": table["unseen"], "task_type": kind, "subtype": subtype,
            "gold": answer}


def single_table(table: dict) -> list[dict]:
    """Candidates ordered so that taking the first few favours year-ago comparisons."""
    context = f"[PAGE_{table['page']}]\n{table['text']}"
    intro = f"{company(table['ticker'])}, {table['scope']} results: "
    rows = {r["metric"]: r for r in table["rows"]}
    base = rows.get("Total income") or rows.get("Revenue from operations")
    kinds: dict[str, list] = {k: [] for k in ("yoy", "margin", "lookup", "qoq", "yoy_diff", "sum", "h1")}

    def add(group, kind, question, answer):
        kinds[group].append(item(table, context, intro + question, answer, kind, group))

    for row in table["rows"]:
        name, low = row["metric"], row["metric"].lower()
        v = [amount(table, row, i) for i in range(5)]
        n = [x["normalized_value"] for x in v]
        convert = "unit_conversion_lakh_crore" if table["unit"] != "INR_CRORE" else "single_table_extraction"
        for i in (2, 0):
            add("lookup", convert, f"What was {low} in Rs Crore for {PERIODS[i]}?",
                gold(table["scope"], "INR_CRORE", [v[i]], "direct_lookup", None, n[i], "INR_CRORE",
                     f"{name} for {PERIODS[i]} was Rs {n[i]} Crore."))
        for group, op, a, b, label in (("yoy", "yoy_pct_change", 0, 2, "year-on-year"), ("qoq", "qoq_pct_change", 0, 1, "quarter-on-quarter"),
                                       ("h1", "yoy_pct_change", 3, 4, "half-year on half-year")):
            result = round((n[a] - n[b]) / n[b] * 100, 4)
            add(group, "cross_table_reconciliation", f"What was the {label} percentage change in {low} for {PERIODS[a]}?",
                gold(table["scope"], "INR_CRORE", [v[a], v[b]], op, f"({n[a]} - {n[b]}) / {n[b]} * 100", result, "PERCENT",
                     f"{name} changed {result}% {label}."))
        result = round(n[0] - n[2], 4)
        add("yoy_diff", "cross_table_reconciliation", f"By how many Rs Crore did {low} differ between {CUR} and {YAGO} (first minus second)?",
            gold(table["scope"], "INR_CRORE", [v[0], v[2]], "difference", f"{n[0]} - {n[2]}", result, "INR_CRORE",
                 f"The difference was Rs {result} Crore."))
        result = round(n[0] + n[1], 4)
        add("sum", "cross_table_reconciliation", f"Add the Q1 FY27 and Q2 FY27 {low} in Rs Crore and check it against the reported half-year figure.",
            gold(table["scope"], "INR_CRORE", [v[0], v[1], v[3]], "sum_check", f"{n[0]} + {n[1]}", result, "INR_CRORE",
                 f"The two quarters add to Rs {result} Crore; the reported half-year figure is Rs {n[3]} Crore."))
        if base and row is not base and name in ("Profit before tax", "Employee benefit expense", "Total expenses", "Net profit for the period"):
            for i in (2, 0):
                a, b = amount(table, row, i), amount(table, base, i)
                result = round(a["normalized_value"] / b["normalized_value"] * 100, 4)
                add("margin", "cross_table_reconciliation",
                    f"What was {low} as a percentage of {base['metric'].lower()} for {PERIODS[i]}?",
                    gold(table["scope"], "INR_CRORE", [a, b], "margin_pct",
                         f"{a['normalized_value']} / {b['normalized_value']} * 100", result, "PERCENT", f"It was {result}%."))
    return list(kinds.values())


def cross_scope(cons: dict, stan: dict) -> list[dict]:
    """Questions that need both the consolidated and the standalone page of one filing."""
    first, second = sorted((cons, stan), key=lambda t: t["page"])
    context = f"[PAGE_{first['page']}]\n{first['text']}\n[PAGE_{second['page']}]\n{second['text']}"
    out = []
    other = {r["metric"]: r for r in stan["rows"]}
    for row in cons["rows"]:
        name = row["metric"]
        if name not in other:
            continue
        for i in (2, 0):
            c = amount(cons, row, i, f"Consolidated {name}")
            s = amount(stan, other[name], i, f"Standalone {name}")
            x, y = c["normalized_value"], s["normalized_value"]
            if not 0.02 < y / x < 3:  # guards against a mis-detected unit
                continue
            who = company(cons["ticker"])
            for subtype, op, formula, result, unit, question in (
                ("cross_diff", "difference", f"{x} - {y}", round(x - y, 4), "INR_CRORE",
                 f"What is consolidated {name.lower()} minus standalone {name.lower()} in Rs Crore (negative if standalone is larger)"),
                ("cross_share", "margin_pct", f"{y} / {x} * 100", round(y / x * 100, 4), "PERCENT",
                 f"Standalone {name.lower()} was what percentage of consolidated {name.lower()}")):
                answer = gold("not_applicable", "INR_CRORE", [c, s], op, formula, result, unit,
                              f"{'Rs ' + str(result) + ' Crore' if unit == 'INR_CRORE' else str(result) + '%'}.")
                out.append(item(cons, context, f"{who}: {question} for {PERIODS[i]}?", answer, "scope_disambiguation", subtype))
    return out


def take(groups: list, count: int, rng, used: Counter, keys_of, cap: int = CAP) -> list[dict]:
    """Round-robin over groups, one question per group per pass, never above `cap` per table."""
    picked, queues = [], [list(g) for g in groups]
    while len(picked) < count and any(queues):
        for queue in queues:
            while queue and len(picked) < count:
                candidate = queue.pop(0)
                keys = keys_of(candidate)
                if all(used[k] < cap for k in keys) and not verify(candidate["gold"], candidate["context"], require_audit=False):
                    used.update(keys)
                    picked.append(candidate)
                    break
    return picked


def interleave(kinds: list[list], rng, offset: int) -> list:
    """One table's candidates, rotating through question kinds from a per-table starting point."""
    queues = [rng.sample(g, len(g)) for g in kinds]
    queues = queues[offset % len(queues):] + queues[: offset % len(queues)]
    return [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]


def table_key(candidate: dict) -> list:
    scope = candidate["gold"]["scope_verified"]
    if scope == "not_applicable":
        return [(candidate["company_id"], "consolidated"), (candidate["company_id"], "standalone")]
    return [(candidate["company_id"], scope)]


def regulatory_items() -> list[dict]:
    items = []
    for fragment, number, pattern, raw, unit, question in REGULATORY:
        rows = [r for r in manifest() if r["split"] == "eval" and r["source"] in ("sebi", "rbi") and fragment in r["file"]]
        assert len(rows) == 1, fragment
        row = rows[0]
        path = DATA / "raw" / "eval" / row["source"] / row["file"]
        text = subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", str(path), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        page = "\n".join(" ".join(l.split()) for l in text.split("\f")[number - 1].split("\n") if l.strip())
        lines = [l for l in page.split("\n") if re.search(pattern, l, re.I)]
        if not lines:
            print("SKIP (line)", fragment, pattern)
            continue
        v = value("Regulatory threshold", row["published_date"], raw, unit, float(raw), row["file"], number, lines[0])
        answer = gold("regulatory", unit, [v], "direct_lookup", None, float(raw), unit, f"The stated value is {raw} ({unit}).")
        items.append({"question": f"In the {TITLES[fragment]}: {question}", "context": f"[PAGE_{number}]\n{page}",
                      "source_docs": [row["file"]], "doc_id": row["file"], "company_id": row["company"], "unseen_company": False,
                      "task_type": "regulatory_threshold_lookup", "subtype": "regulatory", "gold": answer})
    return items


def traps(tables: list[dict], rng) -> list[dict]:
    groups = []
    for table in sorted(tables, key=lambda t: not t["unseen"]):
        low = table["text"].lower()
        context = f"[PAGE_{table['page']}]\n{table['text']}"
        asks = [(f"What was the {m} for Q2 FY27?", w, f"The excerpt does not disclose {m}.") for m, w in ABSENT_METRICS]
        asks += [(f"What was revenue from operations for {p}?", w, f"The excerpt has no figures for {p}.") for p, w in ABSENT_PERIODS]
        rng.shuffle(asks)
        groups.append([item(table, context, f"{company(table['ticker'])}, {table['scope']} results: {q}", abstain(reason),
                            "hard_negative_abstention", "trap") for q, words, reason in asks if not any(w in low for w in words)])
    return take(groups, 40, rng, Counter(), table_key, cap=2)


def tokens(text: str) -> int:
    """Rough Qwen-style estimate: each digit is one token, other text about four characters per token."""
    digits = sum(c.isdigit() for c in text)
    return digits + (len(text) - digits) // 4


def filler_pages() -> list[tuple[str, str]]:
    """Long, number-poor pages from post-cutoff documents."""
    found = []
    for folder in ("nse", "sebi", "rbi"):
        for path in sorted((DATA / "raw" / "eval" / folder).glob("*.pdf")):
            raw = subprocess.run(["pdftotext", str(path), "-"], capture_output=True).stdout.decode("utf-8", "replace")
            for page in raw.split("\f"):
                text = "\n".join(" ".join(l.split()) for l in page.split("\n") if l.strip())
                if len(text) > 2000 and len(re.findall(r"\d{1,3}(?:,\d{2,3})+|\d+\.\d{2}", text)) < 4:
                    found.append((path.name, text))
    return found


def with_noise(clean: dict, filler, rng) -> dict:
    own_prefix = clean["doc_id"].split("_q2fy27")[0]
    usable = [t for name, t in filler if name != clean["doc_id"] and not name.startswith(own_prefix)]
    target, size, noise = rng.randint(12200, 13500), tokens(clean["context"]), []
    for text in rng.sample(usable, len(usable)):
        if size >= target:
            break
        if size + tokens(text) <= 14000:
            noise.append(text)
            size += tokens(text)
    real = re.split(r"(?m)^(?=\[PAGE_\d+\])", clean["context"])
    real = [b.strip("\n") for b in real if b.strip()]
    taken = {int(re.match(r"\[PAGE_(\d+)", b).group(1)) for b in real}
    free = (n for n in range(1, 500) if n not in taken)
    blocks = [f"[PAGE_{next(free)}]\n{t}" for t in noise]
    position = rng.randrange(len(blocks) + 1)
    blocks[position:position] = real  # real pages keep their numbers so citations stay correct
    return {**clean, "context": "\n".join(blocks)}


def build() -> list[dict]:
    rng = random.Random(SEED)
    tables = load_tables()
    candidates = {t["key"]: interleave(single_table(t), rng, n) for n, t in enumerate(tables) if t["rows"]}
    regulatory = regulatory_items()

    # B first: cross-scope items from unseen companies, then the rest.
    by_company: dict[str, dict] = {}
    for t in tables:
        by_company.setdefault(t["ticker"], {})[t["scope"]] = t
    pairs = [v for v in by_company.values() if len(v) == 2]
    pairs.sort(key=lambda v: (not v["consolidated"]["unseen"], v["consolidated"]["ticker"]))
    cross_groups = []
    for pair in pairs:
        found = cross_scope(pair["consolidated"], pair["standalone"])
        cross_groups.append(rng.sample(found, len(found)))
    used_b: Counter = Counter()
    cross = take(cross_groups, 48, rng, used_b, table_key)
    unseen_groups = [candidates[t["key"]] for t in tables if t["unseen"] and t["key"] in candidates]
    single = take(unseen_groups, 60 - len(cross), rng, used_b, table_key)
    if len(cross) + len(single) < 60:
        rest = [candidates[k] for k in candidates]
        asked = {c["question"] for c in single}
        single += take([[c for c in g if c["question"] not in asked] for g in rest], 60 - len(cross) - len(single), rng, used_b, table_key)

    asked = {c["question"] for c in single}
    groups = [[c for c in candidates[k] if c["question"] not in asked] for k in rng.sample(sorted(candidates), len(candidates))]
    earnings = take(groups, 100 - len(regulatory), rng, Counter(), table_key)
    split_a = [{**c, "pair_id": f"P{n:03}"} for n, c in enumerate(earnings + regulatory, 1)]
    split_b = cross + single + traps(tables, rng)
    filler = filler_pages()
    split_c = [with_noise(c, filler, rng) for c in split_a]
    print("tables:", len(tables), "| companies:", len(by_company), "| both scopes:", len(pairs), "| filler pages:", len(filler))
    return [{"id": f"{split}-{n:03}", "split": split, **c}
            for split, items in (("A", split_a), ("B", split_b), ("C", split_c)) for n, c in enumerate(items, 1)]


def spotcheck(rows: list[dict]) -> None:
    rng = random.Random(SEED + 1)

    def uses_year_ago(r):
        return any(v["period"] == YAGO for v in r["gold"]["extracted_values"])

    a = [r for r in rows if r["split"] == "A" and r["subtype"] != "regulatory" and uses_year_ago(r)]
    b = [r for r in rows if r["split"] == "B" and r["subtype"].startswith("cross")]
    reg = [r for r in rows if r["split"] == "A" and r["subtype"] == "regulatory"]
    chosen = rng.sample(a, 7) + rng.sample(b, 8) + rng.sample(reg, 5)
    lines = ["# Eval spot-check (20 items)", "", "Open each PDF at the page shown and compare. Mark each one OK or WRONG.", ""]
    for n, r in enumerate(chosen, 1):
        g = r["gold"]
        folder = "nse" if r["doc_id"].endswith("_q2fy27.pdf") else r["doc_id"].split("_")[0]
        lines += [f"## {n}. {r['id']} ({r['subtype']})  [ ] OK  [ ] WRONG", "", f"**Question:** {r['question']}", "",
                  f"**Gold answer:** {g['final_answer']}  ", f"**Formula:** `{g['reconciliation']['formula'] or 'direct lookup'}`  ",
                  f"**PDF:** `data/raw/eval/{folder}/{r['doc_id']}`", ""]
        lines += [f"- {v['page_or_note']}, {v['metric']}, {v['period']}: `{v['raw_value']}` {v['raw_unit']} in `{v['verbatim_span']}`"
                  for v in g["extracted_values"]] + [""]
    SPOT.write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if OUT.with_suffix(".sha256").exists():
        sys.exit("Eval set is locked; not rebuilding.")
    rows = clean(build())
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    spotcheck(rows)
    bad = [r["id"] for r in rows if verify(r["gold"], r["context"], require_audit=False)]
    print("gold pass:", len(rows) - len(bad), "/", len(rows))
    for s in "ABC":
        g = [r for r in rows if r["split"] == s]
        size = sorted(tokens(r["context"]) for r in g)
        print(s, len(g), "docs", len({r["doc_id"] for r in g}), dict(Counter(r["subtype"] for r in g)),
              "unseen", sum(r["unseen_company"] for r in g), "tokens", size[0], size[len(size) // 2], size[-1])
    print("earnings companies:", len({r["company_id"] for r in rows if r["doc_id"].endswith("_q2fy27.pdf")}))
    print("max per company:", Counter(r["company_id"] for r in rows if r["split"] != "C").most_common(4))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
