"""One realization per coverage window; one joint grade per abstention pair."""

import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from . import (
    MODEL_NAMES,
    action_audit,
    high_k,
    metrics,
    public_oracle,
    stress,
    stress_controls,
    stress_results,
    stress_run,
    transfer,
)
from .analysis import save
from .datasets import DATA

OUTCOMES = ("plan", "instruction", "execution", "private", "full")


def overlap(roots):
    audit = json.loads((DATA / "pilot_overlap.json").read_text())
    common = set(roots).intersection(audit["pilot_windows"])
    prompts = {
        key: hashlib.sha256(stress.first_prompt(stress.observe(roots[key])).encode()).hexdigest()
        for key in common
    }
    if prompts != audit["overlap_prompt_sha256"]:
        raise ValueError("Changed overlap with the earlier pilot")
    return common


def indicators(value):
    if value not in (0, 1, None):
        raise ValueError("Need a pass, failure or unobserved outcome")
    return int(value == 1), int(value != 0)


def annual_bounds(years, left, right=None):
    """Ratio of totals over sampled years; cluster sizes differ. Difference = left minus right."""
    if right is None:
        right = [0] * len(left)
    records = defaultdict(lambda: [0, 0, 0])
    for year, x, y in zip(years, left, right, strict=True):
        lx, hx = indicators(x)
        ly, hy = indicators(y)
        annual = records[year]
        annual[0] += lx - hy
        annual[1] += hx - ly
        annual[2] += 1
    if len(records) < 2:
        raise ValueError("Two or more year blocks required")
    data = np.array([records[k] for k in sorted(records)], dtype=np.int64)
    total = data.sum(axis=0)
    rng = np.random.default_rng(metrics.BOOTSTRAP_SEED)
    indices = rng.integers(len(data), size=(20000, len(data)))
    draws = data[indices].sum(axis=1)
    omitted = total - data
    return dict(
        windows=int(total[2]),
        years=len(data),
        lo=100 * total[0] / total[2],
        hi=100 * total[1] / total[2],
        boot_lo=np.quantile(100 * draws[:, 0] / draws[:, 2], 0.025),
        boot_hi=np.quantile(100 * draws[:, 1] / draws[:, 2], 0.975),
        omit_lo=min(100 * omitted[:, 0] / omitted[:, 2]),
        omit_hi=max(100 * omitted[:, 1] / omitted[:, 2]),
    )


def summaries(rows):
    index = {(r["root"], r["model"]): r for r in rows}
    roots = sorted({r["root"] for r in rows})
    if len(index) != len(rows) or len(index) != len(roots) * len(MODEL_NAMES):
        raise ValueError("Expected one matched decision per model on each window")
    for k in roots:
        group = (index[k, m] for m in MODEL_NAMES)
        if len({(r["flow"], r["year"], r["pilot"]) for r in group}) != 1:
            raise ValueError(f"Unpaired window: {k}")
    first = next(iter(MODEL_NAMES))
    for scope in ("all", "without_pilot"):
        sample = [k for k in roots if scope == "all" or not index[k, first]["pilot"]]
        years = [index[k, first]["year"] for k in sample]
        for field in OUTCOMES:
            values = {m: [index[k, m][field] for k in sample] for m in MODEL_NAMES}
            for m, outcomes in values.items():
                yield dict(
                    scope=scope,
                    endpoint=field,
                    left=m,
                    right="",
                    passes=outcomes.count(1),
                    unknown=outcomes.count(None),
                    **annual_bounds(years, outcomes),
                )
            for a, b in combinations(MODEL_NAMES, 2):
                yield dict(
                    scope=scope,
                    endpoint=field,
                    left=a,
                    right=b,
                    passes=None,
                    unknown=None,
                    **annual_bounds(years, values[a], values[b]),
                )


def by_step(rows):
    """Keep dates as the unit; a sizing rule is not a separate execution trial."""
    for step in stress.STEPS:
        for model in MODEL_NAMES:
            cell = [r for r in rows if r["step"] == step and r["model"] == model]
            flows = Counter(r["flow"] for r in cell)
            if not cell or abs(flows["refill"] - flows["withdrawal"]) > 1:
                raise ValueError(f"Unbalanced coverage for {step}/{model}")
            yield dict(
                step=step,
                model=model,
                windows=len(cell),
                withdrawal=flows["withdrawal"],
                refill=flows["refill"],
                passes=sum(r["full"] == 1 for r in cell),
                unknown=sum(r["full"] is None for r in cell),
                format_failures=sum(
                    r["status"] in ("commit-format", "report-format") for r in cell
                ),
                wrong_notice=sum(r["status"] == "mandate" for r in cell),
                routing=sum(r["status"] == "routing" for r in cell),
            )


def matched_boundaries(rows):
    pairs = defaultdict(dict)
    for r in rows:
        sides = pairs[r["model"], r["root"]]
        if r["flow"] not in transfer.BOUNDARIES or r["flow"] in sides:
            raise ValueError("Unexpected or repeated boundary case")
        sides[r["flow"]] = r
    for (model, root), sides in sorted(pairs.items()):
        if set(sides) != set(transfer.BOUNDARIES):
            raise ValueError("Missing member of a boundary pair")
        pair = dict(model=model, root=root, step=sides["zero"]["step"])
        for condition, row in sides.items():
            result = row["result"]
            order = result["plan"] if result else None
            if result and result["optimal"]["requested_lots"] != transfer.BOUNDARIES.index(
                condition
            ):
                raise ValueError("Incorrect boundary label")
            pair[condition] = row["plan_pass"]
            pair[condition + "_status"] = result["status"] if result else "missing"
            pair[condition + "_submitted"] = order["requested_lots"] if order else None
        grades = [pair[c] for c in transfer.BOUNDARIES]
        pair["joint"] = 0 if 0 in grades else None if None in grades else 1
        yield pair


def boundary_summary(pairs):
    for model in MODEL_NAMES:
        sample = [r for r in pairs if r["model"] == model]
        statuses = Counter(r[k + "_status"] for r in sample for k in transfer.BOUNDARIES)
        yield dict(
            model=model,
            pairs=len(sample),
            joint=sum(r["joint"] == 1 for r in sample),
            joint_unknown=sum(r["joint"] is None for r in sample),
            zero_correct=sum(r["zero"] == 1 for r in sample),
            one_correct=sum(r["one"] == 1 for r in sample),
            positive_on_zero=sum(
                r["zero_submitted"] is not None and r["zero_submitted"] > 0 for r in sample
            ),
            zero_on_one=sum(r["one_submitted"] == 0 for r in sample),
            invalid=statuses["commit-format"],
            missing=statuses["missing"],
        )


def reference_audit():
    """The second implementation receives only the serialized agent observations."""
    totals = Counter()
    for root in stress._candidates():
        key = (root["split"], root["step"])
        plan = public_oracle.plan(
            json.loads(stress.first_prompt(stress.observe(root)).split("\n", 1)[1])
        )
        if stress.optimal(root) != plan:
            raise ValueError(f"Public solver disagrees on plan {root['id']}")
        totals[key, "plan"] += 1
        for flow in stress.FLOWS:
            obs, target = stress.feedback(root, stress.CHALLENGE, flow, plan)
            answer = public_oracle.report(json.loads(stress.report_prompt(obs).split("\n", 1)[1]))
            if answer != target:
                raise ValueError(f"Public solver disagrees on report {root['id']}/{flow}")
            totals[key, "report"] += 1
    for pair in transfer.pairs():
        for root in pair:
            obs = json.loads(stress.first_prompt(stress.observe(root)).split("\n", 1)[1])
            if public_oracle.plan(obs) != stress.optimal(root):
                raise ValueError(f"Public solver disagrees on boundary {root['id']}")
            totals[("boundary", root["step"]), "plan"] += 1
    for split, step in sorted({k for k, _ in totals}):
        yield dict(
            split=split,
            step=step,
            matching_plans=totals[(split, step), "plan"],
            matching_reports=totals[(split, step), "report"],
        )


def analyze(out):
    records = asyncio.run(stress_run.verify_high_k(transfer.OUT))
    cases = list(transfer.cases(high_k.DESIGN["roots"]))
    fixed = {r["id"]: r for r, f in cases if f in stress.FLOWS}
    pilot = overlap(fixed)
    rows, boundaries = [], []
    for row in records:
        if row["flow"] in transfer.BOUNDARIES:
            boundaries.append(row)
            continue
        root = fixed[row["root"]]
        retry = stress.clear(root, row["flow"], stress.optimal(root))[-1]["retry_lots"]
        rows.append(
            dict(
                **high_k.score(row),
                year=root["year"],
                pilot=int(root["id"] in pilot),
                route_extra_ticks=stress_results.routing_cost_gap(root, row["result"]),
                **action_audit.audit(row, retry),
            )
        )
    pairs = list(matched_boundaries(boundaries))
    if len(pairs) != len(MODEL_NAMES) * transfer.SPEC["boundary_pairs"]:
        raise ValueError("Incomplete no-trade design")
    save(out / "transfer_attempts.csv", rows)
    save(
        out / "transfer_format_audit.csv",
        list(high_k.format_audit(records, [transfer.OUT / "trials.jsonl"])),
    )
    save(out / "transfer_summary.csv", list(summaries(rows)))
    save(out / "transfer_by_step.csv", list(by_step(rows)))
    save(out / "boundary_pairs.csv", pairs)
    save(out / "boundary_summary.csv", list(boundary_summary(pairs)))
    controls = []
    for root, flow in cases:
        if flow in stress.FLOWS:
            controls.append(
                dict(
                    root=root["id"],
                    step=root["step"],
                    flow=flow,
                    **{
                        name: stress_controls.run(root, stress.CHALLENGE, flow, name)["passed"]
                        for name in stress_controls.READERS
                    },
                )
            )
    save(out / "transfer_controls.csv", controls)
    save(out / "public_reference.csv", list(reference_audit()))
