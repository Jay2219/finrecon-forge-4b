"""Varied analyst phrasings. The variant is picked by a stable hash, so rebuilds are identical."""
from __future__ import annotations

import hashlib

S = {"consolidated": "consolidated", "standalone": "standalone"}
PHRASES = {
    "lookup": [
        "{who}, {scope} results: What was {m} in Rs Crore for {p}?",
        "What did {who} report as {scope} {m} for {p}? Answer in Rs Crore.",
        "Give me {who}'s {scope} {m} for {p}, in Rs Crore.",
        "I need the {scope} {m} of {who} for {p}. State it in Rs Crore.",
        "From {who}'s {scope} statement, how much was {m} in {p} (Rs Crore)?",
        "For {p}, what is the {scope} {m} figure for {who} in Rs Crore?",
    ],
    "lakh": [
        "{who}, {scope} results: What was {m} for {p}, expressed in Rs Lakh?",
        "Restate {who}'s {scope} {m} for {p} in Rs Lakh.",
        "Our ledger is in Rs Lakh. What is {who}'s {scope} {m} for {p}?",
        "Convert the {scope} {m} that {who} reported for {p} into Rs Lakh.",
        "How many Rs Lakh was {who}'s {scope} {m} in {p}?",
        "For {p}, give {who}'s {scope} {m} in lakhs of rupees.",
    ],
    "change": [
        "{who}, {scope} results: What was the {basis} percentage change in {m} for {p}?",
        "By what percentage did {who}'s {scope} {m} move {basis} in {p}?",
        "Compute the {basis} growth in {scope} {m} for {who} in {p}.",
        "How fast did {who} grow {scope} {m} {basis} as of {p}? Give the percentage (negative if it fell).",
        "Work out the {basis} % change in {who}'s {scope} {m} for {p}.",
        "I am tracking {who}: what is the {basis} change, in per cent, of {scope} {m} for {p}?",
    ],
    "share": [
        "{who}, {scope} results: What was {m} as a percentage of {base} for {p}?",
        "What share of {base} did {m} represent in {who}'s {scope} results for {p}?",
        "Express {who}'s {scope} {m} as a percent of {base} for {p}.",
        "For {p}, how large was {m} relative to {base} (in %) in {who}'s {scope} accounts?",
        "Calculate the ratio of {m} to {base}, as a percentage, for {who} ({scope}, {p}).",
        "In {who}'s {scope} P&L for {p}, {m} equals what percentage of {base}?",
    ],
    "scope": [
        "{who}: What was the {scope} {m} in Rs Crore for {p}?",
        "Both statements are given. What is {who}'s {scope} (not the other) {m} for {p}, in Rs Crore?",
        "Using only the {scope} table, state {who}'s {m} for {p} in Rs Crore.",
        "Which figure is {who}'s {scope} {m} for {p}? Answer in Rs Crore.",
        "Pick out the {scope} {m} of {who} for {p} (Rs Crore).",
        "For {who}'s {scope} entity view, how much was {m} in {p}, in Rs Crore?",
    ],
    "gap": [
        "{who}: What is consolidated {m} minus standalone {m} in Rs Crore for {p} (negative if standalone is larger)?",
        "Reconcile {who}'s two statements: consolidated less standalone {m} for {p}, in Rs Crore.",
        "How far apart are consolidated and standalone {m} for {who} in {p}? Report consolidated minus standalone in Rs Crore.",
        "For {p}, subtract {who}'s standalone {m} from the consolidated figure and give the result in Rs Crore.",
        "What amount in Rs Crore separates consolidated from standalone {m} at {who} for {p} (consolidated minus standalone)?",
        "Compute the consolidated-minus-standalone gap in {m} for {who}, {p}, in Rs Crore.",
    ],
    "missing_scope": [
        "{who}: What was the {scope} {m} for {p}?",
        "What {scope} {m} did {who} report for {p}?",
        "Can you give me the {scope} {m} of {who} for {p}?",
        "I need {who}'s {scope} {m} for {p}.",
        "For {p}, how much was {scope} {m} at {who}?",
        "Please extract the {scope} {m} for {who}, {p}.",
    ],
    "missing": [
        "{who}, {scope} results: What was the {m} for {p}?",
        "What {m} did {who} report for {p}?",
        "Can you give me {who}'s {m} for {p}?",
        "I need {who}'s {scope} {m} for {p}.",
        "How much was the {m} of {who} in {p}?",
        "Please extract {who}'s {m} for {p} from these results.",
    ],
}


def phrase(kind: str, key: str, **parts) -> str:
    options = PHRASES[kind]
    pick = int(hashlib.sha256(f"{kind}|{key}|{sorted(parts.items())}".encode()).hexdigest(), 16) % len(options)
    return options[pick].format(**parts)
