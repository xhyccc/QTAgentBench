"""Matched record interventions. No regrading of the receipts-only experiment."""

import json
from collections import defaultdict
from datetime import datetime
from itertools import product

from . import MODEL_NAMES, desk, linkage
from .analysis import save
from .transfer_results import annual_bounds

CAUSES = ("external", "linked")


def score(key, job, end):
    target = job["target"]
    answer = None
    if end["type"] == "missing":
        query = full = None
        status = end["reason"]
    else:
        answer = desk.decode(end["response"], linkage.FIELDS)
        full = int(answer == target)
        query = int(answer is not None and answer["query"] == target["query"])
        status = (
            "format"
            if answer is None
            else "query"
            if not query
            else "bounds"
            if not full
            else "exact"
        )
    excludes = None
    if query:
        excludes = int(
            any(
                answer[f"{c}_min"] > target[f"{c}_min"]
                or answer[f"{c}_max"] < target[f"{c}_max"]
                for c in CAUSES
            )
        )
    return dict(
        key=key,
        **{k: v for k, v in job.items() if k not in ("prompt", "target")},
        expected_query=target["query"],
        submitted=answer["query"] if answer else None,
        query=query,
        full=full,
        excludes=excludes,
        status=status,
        seconds=end["seconds"],
    )


def both(values):
    return 0 if 0 in values else None if None in values else 1


def paired(rows):
    index = defaultdict(dict)
    for r in rows:
        key = r["root"], r["view"], r["model"]
        if r["cause"] in index[key]:
            raise ValueError("Duplicate linkage observation")
        index[key][r["cause"]] = r
    for (root, view, model), variants in index.items():
        if set(variants) != set(CAUSES):
            raise ValueError("Incomplete linkage intervention")
        a, b = (variants[c] for c in CAUSES)
        switch = int(a["expected_query"] != b["expected_query"])
        if a["switch"] != switch or b["switch"] != switch:
            raise ValueError("Linkage control label disagrees with exact solutions")
        yield dict(
            root=root,
            view=view,
            model=model,
            switch=switch,
            both_query=both((a["query"], b["query"])),
            both_full=both((a["full"], b["full"])),
        )


def summaries(rows, pairs):
    for model, view in product((*MODEL_NAMES, "all"), linkage.VIEWS):
        selected = [r for r in rows if model in (r["model"], "all") and view == r["view"]]
        twin = [r for r in pairs if model in (r["model"], "all") and view == r["view"]]
        counts = {}
        for group, flag in (("switch", 1), ("stable", 0)):
            group_rows = [r for r in twin if r["switch"] == flag]
            counts[group + "_pairs"] = len(group_rows)
            for metric in ("both_query", "both_full"):
                counts[group + "_" + metric] = sum(r[metric] == 1 for r in group_rows)
                counts[group + "_" + metric + "_unknown"] = sum(
                    r[metric] is None for r in group_rows
                )
        yield dict(
            model=model,
            view=view,
            scheduled=len(selected),
            unknown=sum(r["full"] is None for r in selected),
            **{k: sum(r["status"] == k for r in selected) for k in ("format", "bounds", "exact")},
            query_correct=sum(r["query"] == 1 for r in selected),
            excludes=sum(r["excludes"] == 1 for r in selected),
            **counts,
        )


def contrasts(rows):
    # Each year resample retains all versions and services. Equal cell counts per root
    # make the ratio of totals identical to averaging root-level fractions first.
    keys = ["root", "year", "model", "cause"]
    indexed = {tuple(r[k] for k in keys) + (r["view"],): r for r in rows}
    roots = sorted({(r["root"], r["year"]) for r in rows})
    comparison = list(product(roots, MODEL_NAMES, CAUSES))
    expected = {(root, year, m, c, v) for (root, year), m, c in comparison for v in linkage.VIEWS}
    if set(indexed) != expected or len(indexed) != len(rows):
        raise ValueError("Incomplete or duplicate raw/net blocks")
    for model, endpoint in product(("all", *MODEL_NAMES), ("full", "query")):
        cells = [(root, year, m, c) for (root, year), m, c in comparison if model in (m, "all")]
        net = [indexed[k + ("net",)][endpoint] for k in cells]
        raw = [indexed[k + ("raw",)][endpoint] for k in cells]
        stats = annual_bounds([k[1] for k in cells], net, raw)
        stats["windows"] = len(roots)
        yield dict(
            model=model,
            endpoint=endpoint,
            cell_pairs=len(cells),
            net_only=sum(a == 1 and b == 0 for a, b in zip(net, raw, strict=True)),
            raw_only=sum(a == 0 and b == 1 for a, b in zip(net, raw, strict=True)),
            incomplete=sum(None in x for x in zip(net, raw, strict=True)),
            **stats,
        )


def interrupted_windows(starts, workers):
    """Sensitivity only: exclude all windows within one worker block of a long gap."""
    affected = set()
    for i in range(1, len(starts)):
        delta = starts[i][1] - starts[i - 1][1]
        if delta.total_seconds() > 600:
            affected.update(root for root, _ in starts[max(0, i - workers) : i + workers])
    return affected


def controls():
    for root, flow, switch, cases in linkage.bank():
        base = linkage.optimal(cases[0])["query"]
        for case in cases:
            options = linkage.policies(case)
            absolute = max((1, 2), key=lambda i: sum(abs(v) for v in case["updates"][str(i)]))
            optimal = linkage.optimal(case)["query"]
            values = linkage.losses(case)
            width = max(values.values()) - min(values.values())
            yield dict(
                root=root["id"],
                flow=flow,
                switch=int(switch),
                cause=case["cause"],
                before=json.dumps(case["before"]),
                own=json.dumps(case["own"]),
                request=json.dumps(case["request"]),
                actual=json.dumps(case["actual"]),
                min_loss=min(values.values()),
                max_loss=max(values.values()),
                width=width,
                width1=options[1][0],
                width2=options[2][0],
                gain=width - options[optimal][0],
                always_first=int(optimal == 1),
                absolute_size=int(optimal == absolute),
                assume_external=int(optimal == base),
                **options[optimal][1],
            )


def inspection_value(rows, cases):
    """Post hoc: value of the delivered choice if a separate desk computes the bounds."""
    by_root = defaultdict(dict)
    for case in cases:
        by_root[case["root"]][case["cause"]] = case
    blind = 0
    for variants in by_root.values():
        a, b = (variants[c] for c in CAUSES)
        if all(a[k] == b[k] for k in linkage.FIELDS):
            raise ValueError("Both versions admit the same full answer")
        # Even with both answer keys, a label-blind decision must use the same query.
        blind += max(sum(c["width"] - c[f"width{q}"] for c in (a, b)) for q in (1, 2))

    for model, view in product(MODEL_NAMES, linkage.VIEWS):
        block = [r for r in rows if r["model"] == model and r["view"] == view]
        if len(block) != len(cases) or len({(r["root"], r["cause"]) for r in block}) != len(cases):
            raise ValueError("Incomplete inspection-value block")
        delivered = unresolved = unavailable = 0
        for row in block:
            case = by_root[row["root"]][row["cause"]]
            q = row["submitted"]
            if q in (1, 2):
                delivered += case["width"] - case[f"width{q}"]
            else:
                unavailable += 1
                if row["full"] is None:
                    unresolved += case["gain"]
        yield dict(
            model=model,
            view=view,
            cases=len(cases),
            no_usable_query=unavailable,
            initial_width=sum(c["width"] for c in cases),
            optimal_gain=sum(c["gain"] for c in cases),
            blind_ceiling=blind,
            largest_gain=sum(
                c["gain"] if c["absolute_size"] else c["width"] - max(c["width1"], c["width2"])
                for c in cases
            ),
            delivered_gain=delivered,
            gain_hi=delivered + unresolved,
        )


def analyze(out):
    from .record_oracle import solve

    jobs, attempts = linkage.read()
    decoded = {}
    rows = []
    for key, job in jobs.items():
        prompt = job["prompt"]
        if prompt not in decoded:
            decoded[prompt] = solve(prompt)
        if decoded[prompt] != job["target"]:
            raise ValueError(f"Prompt-only solver disagrees: {key}")
        rows.append(score(key, job, attempts[key]["terminal"]))
    if len(decoded) * len(MODEL_NAMES) != len(rows):
        raise ValueError("Repeated linkage prompt")
    with (linkage.OUT / "trials.jsonl").open() as journal:
        starts = [
            (jobs[r["key"]]["root"], datetime.fromisoformat(r["started"]))
            for r in map(json.loads, journal)
            if r["type"] == "start"
        ]
    workers = json.loads((linkage.OUT / "manifest.json").read_text())["workers"]
    interrupted = interrupted_windows(starts, workers)
    for r in rows:
        r["near_gap"] = int(r["root"] in interrupted)
    pairs = list(paired(rows))
    cases = list(controls())
    for name, records in (
        ("attempts", rows),
        ("pairs", pairs),
        ("summary", list(summaries(rows, pairs))),
        ("contrasts", list(contrasts(rows))),
        ("gap_sensitivity", list(contrasts([r for r in rows if not r["near_gap"]]))),
        ("controls", cases),
        ("value", list(inspection_value(rows, cases))),
    ):
        save(out / f"linkage_{name}.csv", records)
