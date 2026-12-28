"""Check the author-side trading-feedback extraction and print descriptive counts.

Frame fixed before passage coding: take every included evidence.csv parent with
primary eval B (54), X (5) or I (4), joined by id to full_text_screen.csv's
parent pool (85). Exclude all other primary codes, regardless of title, use of
agents or secondary activities. Unit: one parent report, no recoding of eval.
The source binding is id -> parent screen row -> text_sha256 of <id>.txt.

Author-side targeted reading of methods, results and appendices in the supplied
extracts, not a second independent screen. Search leads included order size,
cost, impact, slippage, depth, fill, matching, replay, intervention and portfolio
metrics. Count only a mechanism used in a reported evaluation. For simulator
tests, the focal order can be generated or injected: generator fidelity does
not imply a downstream policy was tested interactively. No isolated ablation
is required for own_cost_fill or market_state. Discussion, planned features
and training-only mechanisms do not qualify. Code the three axes independently:

* own_cost_fill: focal quantity changes per-unit cost, price or fill fraction
  via depth, partial execution or modeled impact. Exclude linear fees, fixed
  slippage, portfolio constraints and merely scaling notional or P&L.
* market_state: actions change a quote, shared book, price or other market
  state accessible to later orders/traders. Own cash, inventory, outstanding
  target, agent memory and an immediate execution adjustment alone do not count.
* other_execution: matched intervention present vs absent, measuring a
  different trader's execution (e.g., fill, delay or cost). Aggregate price
  impact, own execution and comparisons between policies alone do not count.

positive = qualifying evidence located; unclear = specific ambiguity about
the mechanism or evaluation link; not_located = no qualifying evidence found,
not proof of absence. Generic transaction costs or optional platform features
alone are not evidence of a tested response. Locators identify passages, not proofs of a
negative. p:first-last uses 1-based physical PDF pages and inclusive 1-based
lines within each form-feed-delimited page of the hashed UTF-8 text, counting
blank lines (split on LF). Multiple spans are separated by semicolons.
Run with --cache PATH_TO_TEXT to verify bytes and passage bounds as well.
"""

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
FRAME = {"B": 54, "X": 5, "I": 4}
AXES = ("own_cost_fill", "market_state", "other_execution")
CODES = ("positive", "unclear", "not_located")
FIELDS = ("id", "eval", *AXES, "locators", "rationale", "uncertainty", "human_adjudication")
SOURCE_SHA256 = "fd91e105a90ff732013c4080ae3d42a03e8a4f00ed3ef78f18b5140d7ec8f555"

# Author snapshot, not eligibility criteria. Rows follow AXES, columns follow CODES.
EXPECTED = {
    "B": ((0, 2, 52), (0, 0, 54), (0, 0, 54)),
    "X": ((3, 2, 0), (0, 1, 4), (0, 0, 5)),
    "I": ((3, 1, 0), (4, 0, 0), (0, 0, 4)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(name, delimiter=","):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if delimiter == "|":
            require(reader.fieldnames == list(FIELDS), "Unexpected audit columns")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed {name}:{reader.line_num}")
            yield row


def by_id(rows, source):
    result = {}
    for row in rows:
        key = row["id"]
        require(re.fullmatch("[1-9][0-9]*", key) and key not in result, f"Bad or duplicate {source} ID {key}")
        result[key] = row
    return result


def frame():
    evidence = by_id(records("evidence.csv"), "evidence")
    screen = by_id((r for r in records("full_text_screen.csv") if r["pool"] == "parent"), "screen")
    require(len(evidence) == 85 and evidence.keys() == screen.keys(), "Parent IDs must match (85)")
    require(all(r["status"] == "included" for r in evidence.values()), "Unexpected parent status")
    selected = {key: r["eval"] for key, r in evidence.items() if r["eval"] in FRAME}
    require(Counter(selected.values()) == FRAME, "Unexpected B/X/I denominators")
    bindings = "".join(
        f"{key}|{selected[key]}|{screen[key]['pages']}|{screen[key]['text_sha256']}\n"
        for key in sorted(selected, key=int)
    )
    require(hashlib.sha256(bindings.encode()).hexdigest() == SOURCE_SHA256, "Source frame changed")
    return selected, screen


def check_passages(row, source, cache):
    key = row["id"]
    pages = int(source["pages"])
    digest = source["text_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", digest), f"{key}: malformed text digest")
    text = None
    if cache is not None:
        raw = (cache / f"{key}.txt").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"{key}: text digest mismatch")
        text = raw.decode("utf-8").removesuffix("\f").split("\f")
        require(len(text) == pages, f"{key}: page count mismatch")
    spans = row["locators"].split(";")
    require(len(spans) == len(set(spans)), f"{key}: repeated locator")
    for span in spans:
        match = re.fullmatch(r"([1-9][0-9]*):([1-9][0-9]*)-([1-9][0-9]*)", span)
        require(match, f"{key}: malformed locator {span}")
        page, first, last = map(int, match.groups())
        require(page <= pages and first <= last, f"{key}: invalid range {span}")
        if text is not None:
            lines = text[page - 1].split("\n")
            require(last <= len(lines) and lines[first - 1].strip() and lines[last - 1].strip(),
                    f"{key}: missing or empty passage {span}")


def margins(rows):
    for axis in AXES:
        counts = Counter(row[axis] for row in rows)
        yield tuple(counts[code] for code in CODES)


def validate(cache=None):
    selected, screen = frame()
    audit = by_id(records("feedback_audit.psv", "|"), "audit")
    require(selected.keys() == audit.keys(), f"Audit ID difference: {sorted(selected.keys() ^ audit.keys())}")
    for key, row in audit.items():
        require(row["eval"] == selected[key], f"{key}: primary label mismatch")
        require(all(row[axis] in CODES for axis in AXES), f"{key}: unknown endpoint code")
        require(row["rationale"].strip() and row["uncertainty"].strip(), f"{key}: missing explanation")
        require(row["human_adjudication"] == "pending", f"{key}: unexpected adjudication status")
        check_passages(row, screen[key], cache)
    rows = list(audit.values())
    for label, expected in EXPECTED.items():
        group = [row for row in rows if row["eval"] == label]
        require(tuple(margins(group)) == expected, f"{label}: endpoint counts differ from author snapshot")
    return rows


def summarize(rows):
    print("eval\tN\tendpoint\t" + "\t".join(CODES))
    for label in (*FRAME, "all"):
        group = [row for row in rows if label == "all" or row["eval"] == label]
        for axis, counts in zip(AXES, margins(group)):
            print(label, len(group), axis, *counts, sep="\t")
    patterns = Counter(tuple(row[axis] for axis in AXES) for row in rows)
    print(*AXES, *FRAME, "all", sep="\t")
    for pattern in sorted(patterns):
        counts = Counter(row["eval"] for row in rows if tuple(row[a] for a in AXES) == pattern)
        print(*pattern, *(counts[label] for label in FRAME), patterns[pattern], sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, help="Local directory containing <id>.txt extracts")
    args = parser.parse_args()
    try:
        rows = validate(args.cache)
        print(f"Validated {len(rows)}/85 parent reports; pending human adjudication.")
        print("Digests and line bounds verified." if args.cache else "No cache: page bounds and locator syntax only.")
        summarize(rows)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
