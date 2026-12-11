"""Build the training and dev sets from pre-1-October-2026 filings only.

    .venv/Scripts/python scripts/build_train.py

Writes data/train_seed_verified.jsonl, data/dev_val_100.jsonl and data/train_canary_100.{parquet,csv}.
Never reads data/raw/eval. The dev set holds out whole companies and documents.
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

from organize_pdfs import CUTOFF, DATA, path_of
from phrasings import phrase
from tables import AMOUNT, METRICS, clean, renderings, scope_and_unit

sys.path.insert(0, str(DATA.parent / "src"))
from prompting import SYSTEM, user_message  # noqa: E402
from verify import verify  # noqa: E402

SEED = 20260930
QUOTA = {"single_table_extraction": 300, "unit_conversion_lakh_crore": 300, "cross_table_reconciliation": 500,
         "scope_disambiguation": 200, "regulatory_threshold_lookup": 200, "hard_negative_abstention": 500}
DEV_DOCS = {"KOTAKBANK_q1fy27.pdf"}  # only one bank has tables, so it is split by filing
DEV_COMPANIES = {"HCLTECH", "ITC", "CIPLA", "CYIENT", "AJANTPHARM", "KPITTECH"}
TRAIN_METRICS = METRICS + [("Profit before exceptional items and tax", r"profit[^0-9]{0,30}before exceptional items[^0-9]{0,30}tax")]
FACTOR = {"INR_CRORE": 1.0, "INR_MILLION": 0.1, "INR_LAKH": 0.01}
DIVIDE = {"INR_MILLION": 10, "INR_LAKH": 100}
UNIT_WORD = {"INR_CRORE": "Crore", "INR_MILLION": "Million", "INR_LAKH": "Lakhs", "PERCENT": "per cent", "DAYS": "days"}
PERIODS = {
    "q1fy27": ["Q1 FY27 (quarter ended 30.06.2026)", "Q4 FY26 (quarter ended 31.03.2026)", "Q1 FY26 (quarter ended 30.06.2025)"],
    "q4fy26": ["Q4 FY26 (quarter ended 31.03.2026)", "Q3 FY26 (quarter ended 31.12.2025)", "Q4 FY25 (quarter ended 31.03.2025)"],
}
COLUMNS = {"q1fy27": 4, "q4fy26": 5}
ABSENT = [("EBITDA", ["ebitda"]), ("order book value", ["order book"]), ("employee headcount", ["headcount", "number of employees"]),
          ("attrition rate", ["attrition"]), ("capital expenditure guidance", ["capital expenditure", "capex"]),
          ("average revenue per user", ["arpu", "average revenue per user"]), ("gross NPA ratio", ["npa", "non performing", "non-performing"]),
          ("market share", ["market share"]), ("dealer count", ["dealer"]), ("research and development spend", ["research", "r&d"]),
          ("store count", ["stores"]), ("installed capacity", ["capacity"]), ("subscriber base", ["subscriber"]),
          ("free cash flow", ["free cash flow"])]
LATER = [("Q2 FY27 (quarter ended 30.09.2026)", ["30.09.2026", "september 30, 2026", "30th september, 2026", "30 september 2026"]),
         ("Q3 FY27 (quarter ended 31.12.2026)", ["31.12.2026", "december 31, 2026"]),
         ("Q4 FY27 (quarter ended 31.03.2027)", ["31.03.2027", "march 31, 2027"])]


def manifest() -> list[dict]:
    rows = [r for r in csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8")) if r["split"] == "train"]
    assert all(r["published_date"] < CUTOFF.isoformat() for r in rows), "post-cutoff document in the train split"
    return rows


# ---------- tables ----------
def parse_rows(text: str, ncol: int) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for line in text.split("\n"):
        for metric, pattern in TRAIN_METRICS:
            match = re.search(pattern, line, re.I)
            if not match or metric in found:
                continue
            tail = re.sub(r"\([^)]*[+\-][^)]*\)|\([ivxa-h]+\)", " ", line[match.end():], flags=re.I)
            tokens = [t for t in tail.split() if any(c.isdigit() for c in t)]
            while len(tokens) > ncol and re.fullmatch(r"\d{1,2}|\(?\d+[)\.]?", tokens[0]):
                tokens.pop(0)
            if len(tokens) == ncol and all(AMOUNT.fullmatch(t) for t in tokens):
                numbers = [float(t.replace(",", "")) for t in tokens]
                if min(numbers) > 0:
                    found[metric] = {"metric": metric, "line": line, "raw": tokens, "n": numbers}
    return found


def consistent_rows(text: str, ncol: int) -> list[dict]:
    """Rows from a table where an accounting identity holds in every column."""
    rows = parse_rows(text, ncol)
    revenue = rows.get("Revenue from operations") or rows.get("Total revenue from operations")
    income, other = rows.get("Total income"), rows.get("Other income")
    expenses, profit = rows.get("Total expenses"), rows.get("Profit before tax")

    def holds(a, b, c, sign):
        return all(abs(x + sign * y - z) / z <= 0.001 for x, y, z in zip(a["n"], b["n"], c["n"]))

    identity = []
    if revenue and income and other and holds(revenue, other, income, 1):
        identity += [revenue, other, income]
    if income and expenses and profit and holds(income, expenses, profit, -1):
        identity += [income, expenses, profit]
    before = rows.get("Profit before exceptional items and tax")
    if income and expenses and before and holds(income, expenses, before, -1):
        identity += [income, expenses, before]
    interest = rows.get("Interest earned")  # banks
    if interest and income and other and holds(interest, other, income, 1):
        identity += [interest, other, income]
    anchor = income or revenue
    if not identity or not anchor or not 2.8 < anchor["n"][3] / anchor["n"][0] < 5.5:  # column 4 is the full year
        return []
    names = {r["metric"] for r in identity}
    return [r for r in rows.values()
            if r["metric"] in names or (0.2 < r["n"][0] / r["n"][2] < 5 and 2 < r["n"][3] / r["n"][0] < 7)]


def load_tables() -> list[dict]:
    tables = []
    for row in sorted((r for r in manifest() if r["source"] == "nse"), key=lambda r: r["file"]):
        doc = row["file"]
        quarter = doc.rsplit("_", 1)[1][:-4]
        best: dict[str, dict] = {}
        for pages in renderings(doc, "train").values():
            for index, text in enumerate(pages):
                rows = consistent_rows(text, COLUMNS[quarter])
                if not rows or "segment" in text[: text.find(rows[0]["line"])].lower():
                    continue
                scope, unit = scope_and_unit(pages, index, rows)
                if scope and unit and (scope not in best or len(rows) > len(best[scope]["rows"])):
                    best[scope] = {"doc": doc, "company": row["company"], "sector": row["sector"], "quarter": quarter,
                                   "page": index + 1, "scope": scope, "unit": unit, "rows": rows, "text": text}
        tables += best.values()
    return tables


# ---------- answers ----------
def value(table, row, i, label=None):
    number = round(row["n"][i] * FACTOR[table["unit"]], 4)
    return {"metric": label or row["metric"], "period": PERIODS[table["quarter"]][i], "raw_value": row["raw"][i],
            "raw_unit": table["unit"], "normalized_value": number, "source_doc": table["doc"],
            "page_or_note": f"Page {table['page']}", "verbatim_span": row["line"]}


def gold(scope, unit, values, operation, formula, computed, result_unit, answer):
    return {"answer_status": "answered", "scope_verified": scope, "normalized_unit": unit, "extracted_values": values,
            "reconciliation": {"operation": operation, "formula": formula, "computed_value": computed, "result_unit": result_unit,
                               "invariant_check": "pass" if operation == "sum_check" else "not_applicable"},
            "final_answer": answer, "abstention_reason": None}


def abstain(reason):
    return {"answer_status": "unanswerable", "scope_verified": "not_applicable", "normalized_unit": "NONE", "extracted_values": [],
            "reconciliation": {"operation": "none", "formula": None, "computed_value": None, "result_unit": "NONE",
                               "invariant_check": "not_applicable"},
            "final_answer": "The context does not disclose this.", "abstention_reason": reason}


def render(g: dict) -> str:
    """Dual-block completion built only from the gold JSON."""
    lines = ["### Financial Reconciliation Audit"]
    if g["answer_status"] == "unanswerable":
        lines += ["- **Scope Verified:** not applicable", f"- **Abstention Reason:** {g['abstention_reason']}"]
    else:
        values, rec = g["extracted_values"], g["reconciliation"]
        cite = "; ".join(dict.fromkeys(f"{v['source_doc']}, {v['page_or_note']}" for v in values))
        spans = "; ".join(dict.fromkeys(f'"{v["verbatim_span"]}"' for v in values))
        units = "; ".join(
            f"{v['raw_value']} Crore * 100 = {v['normalized_value']} Lakh" if g["normalized_unit"] == "INR_LAKH" else
            f"{v['raw_value']} {UNIT_WORD[v['raw_unit']]} / {DIVIDE[v['raw_unit']]} = {v['normalized_value']} Crore"
            if v["raw_unit"] in DIVIDE else f"{v['raw_value']} {UNIT_WORD[v['raw_unit']]} (no conversion)" for v in values)
        math = f"{rec['formula']} = {rec['computed_value']}" if rec["formula"] else "direct lookup"
        lines += [f"- **Scope Verified:** {g['scope_verified']}", f"- **Source & Citation:** {cite}",
                  f"- **Verbatim Evidence:** {spans}", f"- **Unit Normalization:** {units}",
                  f"- **Reconciliation Math:** {math}", f"- **Conclusion:** {g['final_answer']}"]
    return "\n".join(lines) + "\n\n```json\n" + json.dumps(g, ensure_ascii=False) + "\n```"


def item(source, context, question, answer, task):
    return {"doc_id": source["doc"], "company_id": source["company"], "sector": source["sector"], "task_type": task,
            "context": context, "question": question, "gold": answer}


def block(table):
    return f"[PAGE_{table['page']}]\n{table['text']}"


def earnings_items(tables) -> list[dict]:
    items = []
    by_doc: dict[str, dict] = {}
    for t in tables:
        by_doc.setdefault(t["doc"], {})[t["scope"]] = t
        who = dict(who=t["company"], scope=t["scope"])
        periods, context = PERIODS[t["quarter"]], block(t)
        convert = t["unit"] != "INR_CRORE"
        lookup_task = "unit_conversion_lakh_crore" if convert else "single_table_extraction"
        rows = {r["metric"]: r for r in t["rows"]}
        base = rows.get("Total income") or rows.get("Revenue from operations")
        for row in t["rows"]:
            low = row["metric"].lower()
            v = [value(t, row, i) for i in range(3)]
            n = [x["normalized_value"] for x in v]
            for i in range(3):
                op = ("unit_conversion", f"{row['n'][i]} / {DIVIDE[t['unit']]}") if convert else ("direct_lookup", None)
                items.append(item(t, context, phrase("lookup", t["doc"], m=low, p=periods[i], **who),
                                  gold(t["scope"], "INR_CRORE", [v[i]], *op, n[i], "INR_CRORE",
                                       f"{row['metric']} was Rs {n[i]} Crore."), lookup_task))
            if not convert:
                for i in range(3):
                    lakh = round(row["n"][i] * 100, 2)
                    entry = {**v[i], "normalized_value": lakh}
                    items.append(item(t, context, phrase("lakh", t["doc"], m=low, p=periods[i], **who),
                                      gold(t["scope"], "INR_LAKH", [entry], "unit_conversion", f"{row['n'][i]} * 100", lakh, "INR_LAKH",
                                           f"{row['metric']} was Rs {lakh} Lakh."), "unit_conversion_lakh_crore"))
            for kind, b, label in (("qoq_pct_change", 1, "quarter-on-quarter"), ("yoy_pct_change", 2, "year-on-year")):
                result = round((n[0] - n[b]) / n[b] * 100, 4)
                items.append(item(t, context, phrase("change", t["doc"], m=low, p=periods[0], basis=label, **who),
                                  gold(t["scope"], "INR_CRORE", [v[0], v[b]], kind, f"({n[0]} - {n[b]}) / {n[b]} * 100", result,
                                       "PERCENT", f"{row['metric']} changed {result}% {label}."), "cross_table_reconciliation"))
            if base and row is not base:
                for i in range(3):
                    a, b = value(t, row, i), value(t, base, i)
                    result = round(a["normalized_value"] / b["normalized_value"] * 100, 4)
                    items.append(item(t, context, phrase("share", t["doc"], m=low, p=periods[i], base=base["metric"].lower(), **who),
                                      gold(t["scope"], "INR_CRORE", [a, b], "margin_pct",
                                           f"{a['normalized_value']} / {b['normalized_value']} * 100", result, "PERCENT",
                                           f"It was {result}%."), "cross_table_reconciliation"))
        # Scope trap: ask for the other scope when this page does not mention it.
        other = "standalone" if t["scope"] == "consolidated" else "consolidated"
        if other not in t["text"].lower():
            for row in t["rows"]:
                items.append(item(t, context, phrase("missing_scope", t["doc"], who=t["company"], scope=other, m=row["metric"].lower(), p=periods[0]),
                                  abstain(f"The context has no {other} figures."), "hard_negative_abstention"))
        low_text = t["text"].lower()
        for metric, words in ABSENT:
            if not any(w in low_text for w in words):
                items.append(item(t, context, phrase("missing", t["doc"], m=metric, p=periods[0], **who),
                                  abstain(f"The context does not disclose {metric}."), "hard_negative_abstention"))
        for period, words in LATER:
            if not any(w in low_text for w in words):
                items.append(item(t, context, phrase("missing", t["doc"], m="revenue from operations", p=period, **who),
                                  abstain(f"The context has no figures for {period}."), "hard_negative_abstention"))

    for scopes in by_doc.values():
        if len(scopes) != 2:
            continue
        cons, stan = scopes["consolidated"], scopes["standalone"]
        first, second = sorted((cons, stan), key=lambda t: t["page"])
        context = block(first) + "\n" + block(second)
        theirs = {r["metric"]: r for r in stan["rows"]}
        for row in cons["rows"]:
            if row["metric"] not in theirs:
                continue
            low = row["metric"].lower()
            for i in range(3):
                period = PERIODS[cons["quarter"]][i]
                c = value(cons, row, i, f"Consolidated {row['metric']}")
                s = value(stan, theirs[row["metric"]], i, f"Standalone {row['metric']}")
                x, y = c["normalized_value"], s["normalized_value"]
                if not 0.02 < y / x < 3:
                    continue
                for scope, chosen in (("consolidated", c), ("standalone", s)):
                    items.append(item(cons, context, phrase("scope", cons["doc"], who=cons["company"], scope=scope, m=low, p=period),
                                      gold(scope, "INR_CRORE", [chosen], "direct_lookup", None, chosen["normalized_value"], "INR_CRORE",
                                           f"The {scope} figure was Rs {chosen['normalized_value']} Crore."), "scope_disambiguation"))
                diff = round(x - y, 4)
                items.append(item(cons, context, phrase("gap", cons["doc"], who=cons["company"], m=low, p=period),
                                  gold("not_applicable", "INR_CRORE", [c, s], "difference", f"{x} - {y}", diff, "INR_CRORE",
                                       f"Rs {diff} Crore."), "cross_table_reconciliation"))
    return items


# ---------- regulatory ----------
THRESHOLD = re.compile(r"(?<![\d.,/])(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?)\s*(per cent|%|working days|calendar days|days|crore|lakh)(?![a-z])", re.I)
UNIT_OF = {"per cent": "PERCENT", "%": "PERCENT", "days": "DAYS", "working days": "DAYS", "calendar days": "DAYS",
           "crore": "INR_CRORE", "lakh": "INR_LAKH"}


def title_of(row, pages) -> str | None:
    flat = " ".join(" ".join(pages[:3]).split())
    if row["source"] == "sebi":
        found = re.search(r"Sub(?:ject)?\s*:\s*[-–]?\s*(.{15,220}?)(?=\s1\.\s|\sMadam|\sSir|\s1 )", flat)
        return f"SEBI circular on '{found.group(1).strip(' .')}'" if found else None
    found = re.search(r"Reserve Bank of India \([^)]{3,90}\)[^.]{0,90}?Directions, 20\d\d", flat)
    return found.group(0) if found else None


REG_FILE = DATA.parent / "scripts" / "reg_questions.json"
QUESTIONS = json.loads(REG_FILE.read_text(encoding="utf-8")) if REG_FILE.exists() else {}
blanks: dict[str, tuple[str, str]] = {}


def regulatory_items() -> list[dict]:
    items = []
    for row in sorted((r for r in manifest() if r["source"] in ("sebi", "rbi")), key=lambda r: r["file"]):
        raw = subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", str(path_of(row)), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        pages = ["\n".join(" ".join(l.split()) for l in p.split("\n") if l.strip()) for p in raw.split("\f")]
        title = title_of(row, pages)
        if not title:
            continue
        source = {"doc": row["file"], "company": row["company"], "sector": "regulatory"}
        for number, page in enumerate(pages, 1):
            flat = " ".join(page.split())
            for sentence in re.split(r"(?<=[.;:])\s+(?=[A-Z(\"'\d])", flat):
                sentence = re.sub(r"^(\(?[0-9a-zivx]{1,4}[).]|\d+(\.\d+)+\.?)\s+", "", sentence.strip())
                if not 50 <= len(sentence) <= 400:
                    continue
                for hit in THRESHOLD.finditer(sentence):
                    printed, word = hit.group(1), hit.group(2).lower()
                    if re.match(r"\s*(crore|lakh)", sentence[hit.end():], re.I):
                        continue  # "lakh crore"
                    unit, number_value = UNIT_OF[word], float(printed.replace(",", ""))
                    blank = sentence[: hit.start(1)] + "____" + sentence[hit.end(1):]
                    entry = {"metric": "Stated threshold", "period": row["published_date"], "raw_value": printed, "raw_unit": unit,
                             "normalized_value": number_value, "source_doc": row["file"], "page_or_note": f"Page {number}",
                             "verbatim_span": sentence}
                    context = f"[PAGE_{number}]\n{page}"
                    key = hashlib.sha256(f"{row['file']}|{blank}".encode()).hexdigest()[:8]
                    blanks[key] = (title, blank)
                    if QUESTIONS.get(key, "-") == "-":
                        continue
                    question = f"In the {title}: {QUESTIONS[key]}"
                    if unit == "INR_LAKH":
                        entry["normalized_value"] = crore = round(number_value / 100, 4)
                        answer = gold("regulatory", "INR_CRORE", [entry], "unit_conversion", f"{number_value} / 100", crore, "INR_CRORE",
                                      f"The value is {printed} lakh, that is Rs {crore} Crore.")
                        items.append(item(source, context, question + " Give the amount in Rs Crore.", answer, "unit_conversion_lakh_crore"))
                    else:
                        answer = gold("regulatory", unit, [entry], "direct_lookup", None, number_value, unit,
                                      f"The value is {printed} {UNIT_WORD.get(unit, 'Crore')}.")
                        items.append(item(source, context, question, answer, "regulatory_threshold_lookup"))
    return items


# ---------- assembly ----------
def finish(candidate: dict) -> dict:
    completion = render(candidate["gold"])
    values = candidate["gold"]["extracted_values"]
    return {**{k: v for k, v in candidate.items() if k != "gold"},
            "unit": values[0]["raw_unit"] if values else "NONE",
            "prompt": f"{SYSTEM}\n\nQuestion: {candidate['question']}",
            "user": user_message(candidate["context"], candidate["question"]), "system": SYSTEM,
            "completion": completion, "gold": candidate["gold"], "errors": verify(completion, candidate["context"])}


def pick(pool: list[dict], count: int, rng) -> list[dict]:
    """Round-robin over documents so no filing dominates."""
    by_doc: dict[str, list] = {}
    for c in rng.sample(pool, len(pool)):
        by_doc.setdefault(c["doc_id"], []).append(c)
    queues, picked = list(by_doc.values()), []
    while len(picked) < count and any(queues):
        for q in queues:
            if q and len(picked) < count:
                picked.append(q.pop())
    return picked


def filler_pages() -> list[tuple[str, str]]:
    found = []
    for row in sorted(manifest(), key=lambda r: r["file"]):
        raw = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path_of(row)), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        for page in raw.split("\f"):
            text = "\n".join(" ".join(l.split()) for l in page.split("\n") if l.strip())
            if 1200 < len(text) < 4500 and len(re.findall(r"\d{1,3}(?:,\d{2,3})+|\d+\.\d{2}", text)) < 4:
                found.append((row["company"], text))
    return found


def add_noise(row: dict, filler, rng) -> dict:
    usable = [t for company, t in filler if company != row["company_id"]]
    real = [b.strip("\n") for b in re.split(r"(?m)^(?=\[PAGE_\d+\])", row["context"]) if b.strip()]
    taken = {int(re.match(r"\[PAGE_(\d+)", b).group(1)) for b in real}
    free = (n for n in range(1, 500) if n not in taken)
    blocks = [f"[PAGE_{next(free)}]\n{t}" for t in rng.sample(usable, rng.randint(4, 6))]
    position = rng.randrange(len(blocks) + 1)
    blocks[position:position] = real
    context = "\n".join(blocks)
    return {**row, "context": context, "user": user_message(context, row["question"]), "noisy": True,
            "errors": verify(row["completion"], context)}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "errors"}, ensure_ascii=False) + "\n" for r in rows)


def main() -> None:
    rng = random.Random(SEED)
    tables = load_tables()
    candidates = earnings_items(tables) + regulatory_items()
    unique = list({(c["doc_id"], c["context"][:2000], c["question"]): c for c in candidates}.values())
    finished = [finish(c) for c in unique]
    rejected = Counter(e for r in finished for e in set(r["errors"]))
    good = [r for r in finished if not r["errors"]]

    reg_docs = sorted({r["doc_id"] for r in good if r["sector"] == "regulatory"})
    dev_docs, held = set(), 0
    for doc in rng.sample(reg_docs, len(reg_docs)):  # hold out whole documents until dev has enough thresholds
        if held >= 10:
            break
        n = sum(r["doc_id"] == doc and r["task_type"] == "regulatory_threshold_lookup" for r in good)
        if n <= 20:
            dev_docs.add(doc)
            held += n
    have = {r["company_id"]: r["sector"] for r in good if r["sector"] != "regulatory"}
    dev_companies = set(DEV_COMPANIES)
    for sector in sorted(set(have.values()) - {have[c] for c in DEV_COMPANIES if c in have}):
        members = sorted(c for c, s in have.items() if s == sector)
        if len(members) > 1:  # never leave training without a sector
            dev_companies.add(members[-1])
    is_dev = lambda r: r["company_id"] in dev_companies or r["doc_id"] in dev_docs or r["doc_id"] in DEV_DOCS
    train, dev = [], []
    for task, count in QUOTA.items():
        train += pick([r for r in good if r["task_type"] == task and not is_dev(r)], count, rng)
        dev += pick([r for r in good if r["task_type"] == task and is_dev(r)], count // 20, rng)
    spare = [r for r in good if is_dev(r) and r not in dev and r["task_type"] != "regulatory_threshold_lookup"]
    dev += pick(spare, 100 - len(dev), rng)

    filler = filler_pages()
    for rows in (train, dev):
        noisy = set(rng.sample(range(len(rows)), len(rows) // 4))
        rows[:] = [add_noise(r, filler, rng) if i in noisy else {**r, "noisy": False} for i, r in enumerate(rows)]
        assert not any(r["errors"] for r in rows)
        rng.shuffle(rows)
    for prefix, rows in (("TR", train), ("DV", dev)):
        for n, r in enumerate(rows, 1):
            r["id"] = f"{prefix}-{n:04}"

    train, dev = clean(train), clean(dev)
    assert not any(verify(r["completion"], r["context"]) for r in train + dev)
    write(DATA / "train_seed_verified.jsonl", train)
    write(DATA / "dev_val_100.jsonl", dev)

    import pyarrow as pa
    import pyarrow.parquet as pq
    share = {t: round(100 * sum(r["task_type"] == t for r in train) / len(train)) for t in QUOTA}
    canary = []
    for task in QUOTA:
        pool = [r for r in train if r["task_type"] == task and not r["noisy"]]
        canary += rng.sample(pool, min(len(pool), share[task]))
    canary += rng.sample([r for r in train if r not in canary and not r["noisy"]], max(0, 100 - len(canary)))
    columns = ["prompt", "context", "completion", "task_type", "sector"]
    canary = [{k: r[k] for k in columns} for r in canary[:100]]
    pq.write_table(pa.Table.from_pylist([{k: r[k] for k in columns} for r in train]), DATA / "train_for_adaption.parquet")
    if not (DATA / "train_canary_100.csv").exists():  # keep the canary that was already uploaded
        pq.write_table(pa.Table.from_pylist(canary), DATA / "train_canary_100.parquet")
        with open(DATA / "train_canary_100.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(canary)

    print("tables", len(tables), "companies", len({t["company"] for t in tables}), "units", dict(Counter(t["unit"] for t in tables)))
    print("candidates", len(unique), "rejected", len(unique) - len(good), dict(rejected.most_common(5)))
    print("available", dict(Counter(r["task_type"] for r in good)), "filler", len(filler))
    for name, rows in (("train", train), ("dev", dev)):
        print(f"== {name} {len(rows)} rows, {len({r['doc_id'] for r in rows})} docs, {len({r['company_id'] for r in rows})} companies, noisy {sum(r['noisy'] for r in rows)}")
        for key in ("task_type", "sector", "unit"):
            print(key, dict(Counter(r[key] for r in rows)))
    print("canary", len(canary), dict(Counter(r["task_type"] for r in canary)))


if __name__ == "__main__":
    main()
