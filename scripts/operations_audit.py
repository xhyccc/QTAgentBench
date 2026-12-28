"""Validate and count the targeted, machine-only operations extraction.

One row per report. *_pp are 1-based physical PDF pages (inclusive ranges),
including the passages checked for unresolved claims. execution_pp covers
other_runs; incident_pp also covers live_incident_chain. Unknown/not_located
means unresolved in the inspected extract, not proof of absence. Unassessed
means out of scope for that field. Hash checks do not reproduce judgments.

Execution describes the focal test, not data freshness or interface support.
Historical_inferred marks replay inferred from dated partitions. Other_runs
separates historical and real-time simulated stages in live-claim reports.
Funds concern the tested setting, not research expenses or underlying users.
Cost evidence distinguishes applied rates, illustrative rates, and modelling
without a rate; none alone verifies paid fees. Outcomes describe what was
measured, so a simulator used to grade answers need not yield strategy P&L.

Only reported own live trades or real-account trading trigger both live tests.
A net ledger must bridge opening and closing cash and marked positions using
dated fills, charges including funding, and external flows (or explicit zero).
A complete incident chain needs a specific live operational event, an applied
remedy and a linked retest with its outcome, not examples or generic controls.

Overlap audit: separate AI-assisted readings of the 15 nested reports, not
independent human coding or counts of independent systems. No role, endpoint
or operations code enters these judgments. A yes requires an evaluated run
in this report (including a reused harness), not a citation or capability.
Not_located is bounded to inspected passages; unclear marks ambiguous evidence.

Control includes direct decisions, delegated order parameters and generated
standing rules. Fixed allocation of model-generated factors is coded separately
on the same control pages. Shared matching requires competing simulated orders
that can change others' market state. Returns include policy, factor portfolio
and participant-group outcomes, not prediction targets or code accuracy. A
matched fill requires varying a focal order in otherwise matched conditions
and comparing a different trader's execution. Flags support definition changes;
excluding prior harnesses is a stress test, not deduplication.
"""

import argparse
import csv
import hashlib
import re
from collections import Counter
from itertools import combinations
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
NESTED = set("152 158 161 172 213 217 221 225 226 228 233 249 252 255 261".split())
COMPARATOR = "66"
FIELDS = """id scope pdf_pages text_sha256 execution other_runs execution_pp
execution_note funds funds_pp cost_evidence cost_pp outcome outcome_pp economics_note
live_net_ledger ledger_pp incident_context incident_pp live_incident_chain
incident_note human_adjudication""".split()
OVERLAP_FIELDS = """id pdf_pages text_sha256 llm_control fixed_allocator control_pp
control_note shared_matching matching_pp matching_note economic_return return_pp
return_note matched_fill fill_pp fill_note sensitivity_flags human_adjudication""".split()
QUESTIONS = ("llm_control", "shared_matching", "economic_return", "matched_fill")
STATES = ("yes", "not_located", "unclear")
FLAGS = {"direct_action", "delegated_execution", "generated_rule", "translated_code",
         "prior_harness", "group_only", "rescaled_only"}
OUTCOMES = {
    "unknown": {"research_metric"},
    "historical_inferred": {"historical_return"},
    "historical_simulation": {"historical_return", "research_metric"},
    "paper_simulation": {"paper_return"},
    "book_simulation": {"book_return", "research_metric"},
    "live_order_claim": {"live_metric_claim"},
    "live_account_claim": {"live_relative_claim"},
}
LIVE = {"live_order_claim", "live_account_claim"}
CONTEXTS = {"baseline_error", "model_error", "control_only", "research_error",
            "stress_test", "simulation_case", "live_event", "not_located"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def records(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as src:
        table = csv.DictReader(src, delimiter="|" if name.endswith(".psv") else ",")
        if name == "operations_audit.psv":
            require(table.fieldnames == FIELDS, "Unexpected audit schema")
        if name == "overlap_audit.psv":
            require(table.fieldnames == OVERLAP_FIELDS, "Unexpected overlap schema")
        return list(table)


def index(rows, expected, name):
    by_id = {row["id"]: row for row in rows}
    require(len(rows) == len(by_id) and set(by_id) == expected,
            f"{name}: duplicate, missing or out-of-scope ID")
    return by_id


def check_pages(value, total, label):
    previous = 0
    for item in value.split(","):
        require(re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)?", item), label)
        bounds = item.split("-")
        start, end = int(bounds[0]), int(bounds[-1])
        require(previous < start <= end <= total, label)
        previous = end


def validate_source(row, screen, fields):
    rid = row["id"]
    require(set(row) == set(fields) and all(v is not None for v in row.values()),
            f"{rid}: malformed row")
    require(row["pdf_pages"] == screen["pages"] and
            re.fullmatch(r"[0-9a-f]{64}", row["text_sha256"]) and
            row["text_sha256"] == screen["text_sha256"], f"{rid}: screen mismatch")
    require(row["human_adjudication"] == "pending", f"{rid}: invalid review state")


def validate(row, screen):
    validate_source(row, screen, FIELDS)
    rid = row["id"]
    require(row["scope"] == ("comparator" if rid == COMPARATOR else "nested"),
            f"{rid}: wrong cohort")
    for field in ("execution_note", "economics_note", "incident_note"):
        require(row[field].strip(), f"{rid}: missing {field}")

    execution = row["execution"]
    live = execution in LIVE
    research = execution == "unknown"
    require(row["outcome"] in OUTCOMES.get(execution, set()), f"{rid}: execution/outcome")
    require(row["other_runs"] in ({"historical", "historical+paper"} if live else
                                  {"unassessed"}), f"{rid}: other runs")
    funds = {"unknown", "notional", "example_state", "simulated_cash"}
    if execution == "live_account_claim":
        funds = {"real_account_claim"}
    elif live:
        funds = {"unknown", "real_account_claim"}
    elif research:
        funds = {"unassessed"}
    require(row["funds"] in funds, f"{rid}: funds scope")
    costs = {"unknown", "model_no_rate", "model_rate", "model_example",
             "explicit_zero", "prompt_only", "metric_label"}
    if research:
        costs = {"future_only", "nontrading_only"}
    require(row["cost_evidence"] in costs, f"{rid}: trading cost scope")
    require(row["incident_context"] in CONTEXTS, f"{rid}: incident context")
    ledgers = {"not_located"} if live else {"unassessed"}
    if row["funds"] == "real_account_claim":
        ledgers.add("reconciled")
    chains = {"event_not_located", "event_only", "remedy_no_retest",
              "remedy_retested"} if live else {"unassessed"}
    require(row["live_net_ledger"] in ledgers, f"{rid}: live ledger scope")
    require(row["live_incident_chain"] in chains and
            (row["incident_context"] == "live_event") ==
            (row["live_incident_chain"] in {"event_only", "remedy_no_retest", "remedy_retested"}),
            f"{rid}: live incident scope")
    for field in ("execution_pp", "funds_pp", "cost_pp", "outcome_pp", "ledger_pp", "incident_pp"):
        if (field == "ledger_pp" and not live) or (field == "funds_pp" and research):
            require(row[field] == "", f"{rid}: locator for unassessed {field}")
        else:
            check_pages(row[field], int(row["pdf_pages"]), f"{rid}: bad {field}")


def validate_overlap(row, screen):
    validate_source(row, screen, OVERLAP_FIELDS)
    rid = row["id"]
    for field in (*QUESTIONS, "fixed_allocator"):
        require(row[field] in STATES, f"{rid}: invalid {field}")
    for topic in ("control", "matching", "return", "fill"):
        check_pages(row[f"{topic}_pp"], int(row["pdf_pages"]), f"{rid}: bad {topic}_pp")
        require(row[f"{topic}_note"].strip(), f"{rid}: missing {topic} rationale")
    flags = row["sensitivity_flags"].split(",") if row["sensitivity_flags"] else []
    require(set(flags) <= FLAGS and len(set(flags)) == len(flags), f"{rid}: invalid flags")


def count_overlap(rows):
    print(f"Non-exclusive nested reports n={len(rows)}; AI-assisted, human adjudication pending")
    yes = {}
    for field in (*QUESTIONS, "fixed_allocator"):
        ids = {state: {rid for rid, row in rows.items() if row[field] == state}
               for state in STATES}
        yes[field] = ids["yes"]
        print(f"  {field}:", ", ".join(f"{s}={len(ids[s])}" for s in STATES))
        for s in ("yes", "unclear"):
            if ids[s]:
                print(f"    {s} IDs:", ", ".join(sorted(ids[s], key=int)))
    print("Intersections (affirmative evidence only):")
    for size in range(2, len(QUESTIONS) + 1):
        for fields in combinations(QUESTIONS, size):
            common = set.intersection(*(yes[field] for field in fields))
            print(f"  {' & '.join(fields)}: {len(common)}", ", ".join(sorted(common, key=int)))

    def flagged(flag):
        return {rid for rid, row in rows.items() if flag in row["sensitivity_flags"].split(",")}

    control, shared, returns, fill = (yes[field] for field in QUESTIONS)
    ambiguous = {rid for rid, row in rows.items() if row["llm_control"] == "unclear"}
    print("Sensitivity: C=control S=shared R=return F=matched fill")
    print("  scenario: n C S R F CS CR SR CSR CSRF")
    scenarios = [
        ("as coded", control, returns, set()),
        ("direct actions only", control & flagged("direct_action"), returns, set()),
        ("include unclear control", control | ambiguous, returns, set()),
        ("include fixed allocators", control | yes["fixed_allocator"], returns, set()),
        ("exclude group-only outcomes", control, returns - flagged("group_only"), set()),
        ("exclude rescaled-only outcomes", control, returns - flagged("rescaled_only"), set()),
        ("omit prior-harness reports", control, returns, flagged("prior_harness")),
    ]
    for label, c, r, drop in scenarios:
        cohort = rows.keys() - drop
        cells = (cohort, c, shared, r, fill, c & shared, c & r, shared & r,
                 c & shared & r, c & shared & r & fill)
        print(f"  {label}:", *(len(cell & cohort) for cell in cells))


def compare_readings(overlap):
    second = index(records("agent_crosscode.psv"), NESTED, "crosscode")
    changes = []
    for rid, row in second.items():
        first = overlap[rid]
        require(row["text_sha256"] == first["text_sha256"], f"{rid}: crosscode text mismatch")
        require(row["human_adjudication"] == "pending" and row["rationale"].strip(),
                f"{rid}: invalid crosscode provenance")
        check_pages(row["pages"], int(first["pdf_pages"]), f"{rid}: crosscode pages")
        for k in QUESTIONS:
            require(row[k] in STATES, f"{rid}: invalid crosscode {k}")
            if row[k] != first[k]:
                changes.append((rid, k, first[k], row[k]))
    total = len(QUESTIONS) * len(second)
    print(f"AI extractions: {total-len(changes)}/{total} exact labels; differences: {changes}")


def verify_extract(root, row):
    rid = row["id"]
    folder = "supplement" if rid in {"249", "255"} else "text"
    path = root / folder / f"{rid}.txt"
    require(path.resolve(strict=True) == path and path.is_file() and
            path.stat().st_size <= 1_048_576, f"{rid}: invalid cache file")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["text_sha256"], f"{rid}: text hash")
    require(raw.count(b"\f") == int(row["pdf_pages"]) and not raw.rsplit(b"\f", 1)[-1].strip(),
            f"{rid}: form-feed page count")


def main():
    parser = argparse.ArgumentParser(description="Check the operations audit and count each cohort.")
    parser.add_argument("--cache", type=Path,
                        help="Local parent of text/ and supplement/; verify the selected extracts")
    parser.add_argument("--overlap-only", action="store_true",
                        help="Check only the 15 nested overlap rows, excluding the comparator")
    args = parser.parse_args()
    index(records("agent_evidence.csv"), NESTED, "nested reports")
    ids = NESTED if args.overlap_only else NESTED | {COMPARATOR}
    screen = index([r for r in records("full_text_screen.csv") if r["id"] in ids],
                   ids, "screen")
    overlap = index(records("overlap_audit.psv"), NESTED, "overlap")
    for rid, row in overlap.items():
        validate_overlap(row, screen[rid])
    audit = {} if args.overlap_only else index(records("operations_audit.psv"), ids, "audit")
    for rid, row in audit.items():
        validate(row, screen[rid])
    if args.cache:
        root = args.cache.resolve(strict=True)
        for row in (audit or overlap).values():
            verify_extract(root, row)
        print(f"Local extract hashes and form-feed counts matched: {len(ids)}")
    else:
        print("Checked against frozen metadata only; local extracts not read.")
    for scope in ("nested", "comparator") if audit else ():
        rows = [r for r in audit.values() if r["scope"] == scope]
        print(f"{scope} n={len(rows)}; human adjudication pending")
        for field in ("execution", "other_runs", "funds", "cost_evidence", "outcome",
                      "live_net_ledger", "incident_context", "live_incident_chain"):
            counts = Counter(r[field] for r in rows)
            print(f"  {field}:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    count_overlap(overlap)
    compare_readings(overlap)


if __name__ == "__main__":
    main()
