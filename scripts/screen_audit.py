"""Extend the original lexical screen to all pages. Never distribute the source texts."""

import argparse
import csv
import hashlib
import random
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PATTERN = r"\b(?:LLMs?|GPT-?4\w*|large language models?|language model agents?|ChatGPT|Llama|DeepSeek|Claude)\b"
LATE = {
    "23": "bibliography",
    "78": "alternative or future work",
    "83": "bibliography",
    "178": "bibliography",
    "194": "time-series baselines, not delegated trading actions",
    "195": "boundary: GPT-generated retrieval feeds scenario simulation; execution policy is RL",
    "205": "references and related methods",
    "207": "bibliography",
    "218": "related methods and references",
    "227": "bibliography",
    "250": "references and writing support",
    "259": "references and checklist",
    "260": "checklist and writing support",
    "263": "checklist",
    "266": "checklist",
}


def records(name):
    with (DATA / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan(cache):
    sources = {r["id"]: r for name in ("retrieval", "recovered") for r in records(name) if r["sha256"]}
    rows = []
    for item in records("agent_screen"):
        key = item["id"]
        source = sources[key]
        path = cache / ("text" if item["pool"] == "parent" else "supplement") / (key + ".txt")
        raw = path.read_bytes()
        pages = [" ".join(s.split()) for s in raw.decode().split("\f")]
        if not pages[-1]:
            pages.pop()
        if len(pages) != int(source["pages"]):
            raise ValueError(f"Mismatch in PDF page boundaries: {key}")
        hits = [i for i, s in enumerate(pages, 1) if re.search(PATTERN, s, re.I)]
        early = int(bool(re.search(PATTERN, " ".join(pages[:4]), re.I)))
        if str(early) != item["lexical_hit"]:
            raise ValueError(f"First-four-page result changed: {key}")
        rows.append(
            dict(
                id=key,
                pool=item["pool"],
                pages=len(pages),
                pdf_sha256=source["sha256"],
                text_sha256=hashlib.sha256(raw).hexdigest(),
                early=early,
                any_page=int(bool(hits)),
                hit_pages=" ".join(map(str, hits)),
                late_context=LATE.get(key, ""),
                human_adjudication="pending",
            )
        )
    late = {r["id"] for r in rows if r["any_page"] and not r["early"]}
    if late != set(LATE):
        raise ValueError("New late-only markers require passage review")
    return rows


def check(rows):
    ids = {r["id"] for r in records("agent_screen")}
    if {r["id"] for r in rows} != ids or len(rows) != len(ids):
        raise ValueError("Unexpected nested population")
    categories = Counter((int(r["early"]), int(r["any_page"])) for r in rows)
    if categories != {(1, 1): 29, (0, 1): 15, (0, 0): 49}:
        raise ValueError("Screen count mismatch")
    print(
        len(rows),
        "reports;",
        sum(int(r["pages"]) for r in rows),
        "pages; early / late only / neither:",
        categories[1, 1],
        categories[0, 1],
        categories[0, 0],
    )


def handoff(directory):
    """Blank decision fields only. Do not copy previous judgments or imply a human sign-off."""
    directory.mkdir(exist_ok=False)
    titles = []
    for i, (hit, report) in enumerate(zip(records("hits"), records("screening"), strict=True), 1):
        if hit["title"] != report["title"] or str(i) != report["id"]:
            raise ValueError("Title identifiers no longer align")
        titles.append(
            dict(
                record=f"T{i:03}",
                title=hit["title"],
                year=hit["year"],
                venue=hit["venue"],
                publication=hit["url"],
                doi=hit["doi"],
                title_decision="",
                retrieval="",
                version_url="",
                eligibility="",
                exclusion_reason="",
                role="",
                step="",
                form="",
                endpoint="",
                quantity_changes_unit_cost_or_fill="",
                later_market_state="",
                matched_other_execution="",
                feedback_evidence_pages="",
                llm_control="",
                fixed_allocator="",
                shared_matching="",
                economic_return="",
                matched_other_fill="",
                overlap_pages_and_rationale="",
                capital="",
                net_cash_pnl="",
                incident_retest="",
                pages="",
                team="",
                prior_finance="",
                identity_evidence="",
                reviewer_code="",
                review_date="",
            )
        )
    random.Random(18122642).shuffle(titles)
    write(directory / "screen.csv", titles)
    checks = []
    for source in ("nlp_evidence", "venue_evidence", "rescan_hits"):
        prefix = {"nlp_evidence": "N", "venue_evidence": "V", "rescan_hits": "U"}[source]
        for i, r in enumerate(records(source), 1):
            if source == "rescan_hits" and r["original_id"]:
                continue
            checks.append(
                dict(
                    group=source,
                    record=prefix + "-" + (r.get("key") or f"{i:03}"),
                    title=r["title"],
                    publication=r.get("publication_record") or r["url"],
                    doi=r.get("doi", ""),
                    evidence_depth="",
                    decision="",
                    page_locator="",
                    reason="",
                    reviewer_code="",
                    review_date="",
                )
            )
    write(directory / "context.csv", checks)
    tasks = [
        (
            "Paired window construction",
            "../data/stress_design.json, ../stress.py, ../stress_controls.py",
            "Reconstruct all candidate windows, feasible routes, shortcut failures and reference rival differences without looking at model outcomes.",
        ),
        (
            "Market calibration",
            "../data/stream_design.json, ../stream.py",
            "Recompute development-only Desk service and check that both the selection and sensitivity bands exclude floors and ceilings.",
        ),
        (
            "Limit book",
            "book",
            "Independently match FIFO queues and revalue residuals; resample whole paired years.",
        ),
        (
            "Scenario handoff",
            "high-k/prefix.jsonl, high-k/trials.jsonl, orders-20261221/trials.jsonl",
            "Derive valid notices, sizes, splits, post-shock fills, rescue costs and rival loss from the raw records.",
        ),
        (
            "Paired scenario reliability",
            "high-k/prefix.jsonl, high-k/trials.jsonl, orders-20261221/trials.jsonl",
            "Check both flow assignments and the nested plan, private and full outcomes. Identify gate rejections and unobserved messages separately.",
        ),
        (
            "Hidden market variation",
            "../data/stress_roots.jsonl, ../stress_controls.py",
            "Freeze the plan, vary delivery and flow separately, and enumerate distinct reports and blind coverage per window.",
        ),
        (
            "Long matched repeats",
            "high-k, orders-20261221, ../data/model_comparison.json",
            "Verify disjoint keys, inputs, effort and draws. Reconstruct per-start subsets, tails, missing bounds, paired whole-window differences and overlapping blocks in session start order.",
        ),
        (
            "Event-time tape",
            "../data/stream_design.json, ../stream.py",
            "Replay delayed receipts and public liquidity. Compare first rejection, zero-rejection survival, timed fill ratios and the rival with this slice withheld.",
        ),
        (
            "Controller compilation",
            "dispatch, controllers-20261221, ../data/dispatch.txt, ../data/model_comparison.json",
            "Decode programs independently, separate invalid and unknown replies, and verify subset tails. Keep paths 0-15 distinct from the 16-1023 sensitivity and from boundary probes.",
        ),
        (
            "Matched order windows and abstention",
            "transfer, ../data/transfer_design.json, ../data/pilot_overlap.json",
            "Verify complementary windows, one flow per window, one-scalar changes and both commitments per pair. Reconstruct all six contrasts with year and missingness sensitivity.",
        ),
        (
            "Receipt identifiability",
            "../data/stress_design.json, ../data/stress_roots.jsonl",
            "Enumerate supply states with identical receipts and compute all rival losses. Compare disclosing A only, B only, pooled and venue-specific rival fills. Distinguish realized records from the full grid; retain excluded windows for sensitivity.",
        ),
        (
            "Evidence and effort",
            "disclosure, ../data/disclosure_design.json, disclosure-grok-high-900s",
            "Rebuild matched pairs, compare disclosure and effort and bound unreturned outcomes. Separate uniqueness, exact bounds and delivery. Check the follow-up prompts and timing cutoffs separately; do not substitute fresh replies for original timeouts.",
        ),
        (
            "Controller support and aggregation",
            "../data/dispatch.txt, ../data/stream_design.json, ../controller_audit.py",
            "Vary both urgent limits, derive the supports and test minimal probes. Check worst-parent completion at expiry and first disagreements versus lost service under urgent volume changes on fresh tapes.",
        ),
        (
            "Ledger factorial",
            "../stream.py, ../data/stream_design.json",
            "On tapes 5120-6143 vary deduplication, reservation and public depletion independently. Check preview against an inactive trader, service and timely fills and the paired change in gain for all four regimes.",
        ),
        (
            "Provider supply and residual marking",
            "../data/book_design.json, ../book_sensitivity.py",
            "Recreate paired quote shifts and the deep control. Separate lost volume, improved volume and price-only changes; compare the two residual marks and resample matched years.",
        ),
        (
            "Observed quote forecasts",
            "../data/display_design.json, ../data/display_sources.json, ../data/display_holdout_design.json",
            "Reconstruct both sets of public samples. Check direction, row alignment, exclusion of all hourly blocks from the complement, clock cutoffs, update count, ties, disjoint intervals, alternative weightings and stock exclusions.",
        ),
        (
            "Event attribution",
            "linkage, ../data/linkage_design.json",
            "From the recorded prompts alone reconcile both feeds and compute conditional minima and maxima. Check optimal inquiries, paired scores, omission bounds, annual resampling and hypothetical value of the delivered choice separately.",
        ),
        (
            "Minimum controller test",
            "../data/dispatch.txt, ../stream.py, ../controller_audit.py",
            "Enumerate all one- and two-field alternatives. Verify the disjoint witnesses, coverage by the selected records, and the incremental effect of off-support observations. Keep decision agreement separate from service.",
        ),
        (
            "Paired service decisions",
            "dispatch, controllers-20261221, ../data/response_design.json",
            "Replay original proposals on disjoint innovations. Check private preview against inactivity and compare actual gate-clean decisions in both directions at all three thresholds. Keep proposal multiplicities and one missing proposal together.",
        ),
        (
            "Cross-resolution capacity",
            "../data/depth_design.json, ../data/display_sources.json, ../data/depth_sources.json",
            "Join the same execution across resolutions; check both pre-event quotes. Reconstruct mechanical losses at the stated tolerances by sweeping the book twice and group identical snapshots. Distinguish this from a realized market response.",
        ),
    ]
    write(
        directory / "metrics.csv",
        [
            dict(
                check=title,
                inputs=source,
                task=task,
                independent_result="",
                unit="",
                denominator="",
                method_or_script="",
                discrepancy="",
                reviewer_code="",
                review_date="",
            )
            for title, source, task in tasks
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Local text/ and supplement/ directories; not distributed"
    )
    parser.add_argument(
        "--handoff", type=Path, help="Create an unused folder with blank independent-coding forms"
    )
    options = parser.parse_args()
    dest = DATA / "full_text_screen.csv"
    if options.cache:
        rows = scan(options.cache)
        check(rows)
        if dest.exists():
            if [{k: str(v) for k, v in row.items()} for row in rows] != records("full_text_screen"):
                raise ValueError("Rescan differs from the archived screen")
        else:
            write(dest, rows)
    else:
        check(records("full_text_screen"))
    if options.handoff:
        handoff(options.handoff)
