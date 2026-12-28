"""Check the separate author-side AI audit of the 49 any_page=0 reports.

Join data/unmarked_audit.psv to full_text_screen.csv by report id. The page
fields are space-separated, one-based PDF positions (other_pp is optional).
They locate the tested mechanism, endpoint and any extra context, not every
mention. Names beyond the screen (e.g. GPT-2, BERT, PALM), agent/communication,
prompt, language and foundation-model cues aided navigation. The assessment
depends on who acted and what was evaluated, not the presence of those words.

Include an evaluated LLM choosing an action/tool, revising from feedback or
making a substantive handoff. An encoder/feature, one-pass generation followed
by a fixed rule, or non-language control alone does not qualify. near_miss is
outside that rule but flagged for scrutiny; possible and unclear are unresolved.
No decisions here replace the original screens or human adjudication.

Usage: python3 scripts/unmarked_audit.py [--cache PATH_TO_FILES]
Offline checks establish coverage and page bounds. --cache also checks the
archived extract bytes, form-feed boundaries and presence of text on cited
pages. Neither mode verifies interpretation, PDF extraction completeness or
recall outside this retrieved subset. This is not a sensitivity estimate
against a human reference standard.
"""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FROZEN = "e679a9df6aafc4744e38db968d0fe2e012e08a29c21b19f011a545409a6915df"
FIELDS = "id task_pp actor evaluation_pp outcome other_pp decision rationale human_adjudication".split()
DECISIONS = ("outside", "near_miss", "possible", "unclear")


def population():
    with (DATA / "full_text_screen.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["id"] for r in rows}) != 93 or Counter(r["any_page"] for r in rows) != {
        "0": 49, "1": 44
    }:
        raise ValueError("Expected the original 93-report any-page screen")
    subset = sorted((r for r in rows if r["any_page"] == "0"), key=lambda r: int(r["id"]))
    keys = ("id", "pool", "pages", "pdf_sha256", "text_sha256")
    frozen = "\n".join("|".join(r[k] for k in keys) for r in subset)
    if hashlib.sha256(frozen.encode()).hexdigest() != FROZEN:
        raise ValueError("The unmarked reports or versions changed; reassess the audit")
    return {r["id"]: r for r in subset}


def extract(cache, source):
    key = source["id"]
    folder = {"parent": "text", "recovery": "supplement"}[source["pool"]]
    raw = (cache / folder / f"{key}.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["text_sha256"]:
        raise ValueError(f"{key}: extract SHA-256 mismatch")
    pages = [" ".join(s.split()) for s in raw.decode().split("\f")]
    if not pages[-1]:
        pages.pop()
    if len(pages) != int(source["pages"]):
        raise ValueError(f"{key}: PDF page count mismatch")
    return pages


def check(cache=None):
    sources = population()
    with (DATA / "unmarked_audit.psv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="|", strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected audit header")
        rows = list(reader)
    if Counter(r["id"] for r in rows) != Counter(sources.keys()):
        raise ValueError("Audit must cover each unmarked report exactly once and no others")
    for row in rows:
        key = row["id"]
        if None in row or any(not (row[k] or "").strip() for k in FIELDS if k != "other_pp"):
            raise ValueError(f"{key}: malformed or incomplete evidence")
        if row["decision"] not in DECISIONS or row["human_adjudication"] != "pending":
            raise ValueError(f"{key}: invalid decision or human status")
        source = sources[key]
        pages = extract(cache, source) if cache is not None else None
        for field in ("task_pp", "evaluation_pp", "other_pp"):
            refs = [int(p) for p in row[field].split()]
            if row[field] != " ".join(map(str, sorted(set(refs)))):
                raise ValueError(f"{key}: invalid {field} list")
            for page in refs:
                if not 1 <= page <= int(source["pages"]) or (pages is not None and not pages[page - 1]):
                    raise ValueError(f"{key}: invalid or empty PDF page {page} in {field}")
    print("Author-side AI audit: 49/49 unmarked of 93 reports;",
          sum(int(r["pages"]) for r in sources.values()), "PDF pages in scope;",
          "metadata only" if cache is None else "extracts and page locators checked")
    for decision in DECISIONS:
        ids = [r["id"] for r in rows if r["decision"] == decision]
        print(f"{decision}: {len(ids)}", " ".join(ids) if decision != "outside" else "")
    print("Human adjudication pending. Counts describe this subset, not screen recall.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Local root containing text/ and supplement/")
    check(parser.parse_args().cache)
