"""Deep, case-matched model repeats. Market innovations and within-path time are separate axes."""

import asyncio
import json
import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from . import MODEL_NAMES, action_audit, metrics, stress, stress_results, stress_run
from .analysis import save

DESIGN = stress_run.LONG
HORIZONS = (1, 5, 10, 20, 32, 50, 64, 100, 128)
ENDPOINTS = ("admitted", "plan", "private", "full")


def score(row):
    result = row["result"]
    # The only way to reach a missing second message is through a valid first order.
    admitted = int(result["due"] is not None) if result else (1 if row["replies"] else None)
    return dict(
        key=row["key"],
        schedule=row["schedule"],
        model=row["model"],
        root=row["root"],
        step=row["step"],
        flow=row["flow"],
        draw=row["draw"],
        replies=row["replies"],
        status=stress_results.status(row),
        missing=row["missing"],
        admitted=admitted,
        plan=row["plan_pass"],
        private=stress_results.private(row),
        full=stress_results.terminal(row),
    )


def case_curves(values):
    """Keep small tails directly, not by subtracting a nearly rounded 100% from 100%."""
    if not values or any(v not in (0, 1, None) for v in values):
        raise ValueError("Expected explicit binary or missing terminal slots")
    low = [int(v == 1) for v in values]
    high = [int(v != 0) for v in values]
    return np.stack(
        [
            metrics.success_curve(outcomes)
            for outcomes in (low, high, [1 - v for v in high], [1 - v for v in low])
        ],
        axis=1,
    )


def consecutive(sequences):
    """Slide over the recorded session starts for each case, not shuffled draw IDs."""
    outcomes = np.array(sequences, dtype=object)
    if outcomes.ndim != 2 or not outcomes.size or any(v not in (0, 1, None) for v in outcomes.flat):
        raise ValueError("Expected equal nonempty series of binary or missing outcomes")
    starts, n = outcomes.shape
    cumulative = {
        bound: np.pad(values.cumsum(axis=1), ((0, 0), (1, 0)))
        for bound, values in (("lo", outcomes == 1), ("hi", outcomes != 0))
    }
    for k in range(1, n + 1):
        row = dict(starts=starts, n=n, k=k, blocks=starts * (n - k + 1))
        for bound, prefix in cumulative.items():
            successes = prefix[:, k:] - prefix[:, :-k]
            row["at_" + bound] = 100 * (successes > 0).mean()
            row["every_" + bound] = 100 * (successes == k).mean()
        yield row


def failure_counts(samples, n, k):
    """Exact mixture over fixed starts, not a binomial with a pooled failure rate."""
    counts = Counter((slots.count(0), slots.count(None)) for pair in samples for slots in pair)
    denominator = sum(counts.values()) * math.comb(n, k)
    point = {}
    for suffix in ("lo", "hi"):
        mass = [0] * (k + 1)
        for (failed, unknown), weight in counts.items():
            f = failed if suffix == "lo" else failed + unknown
            for j in range(max(0, k - (n - f)), min(k, f) + 1):
                mass[j] += weight * math.comb(f, j) * math.comb(n - f, k - j)
        if sum(mass) != denominator:
            raise ValueError("Failure-count mixture does not sum to one")
        point[f"mean_failures_{suffix}"] = sum(i * v for i, v in enumerate(mass)) / denominator
        cumulative = 0
        for j, weight in enumerate(mass):
            cumulative += weight
            if 20 * cumulative >= 19 * denominator:
                point[f"p95_failures_{suffix}"] = j
                break
        bound = "hi" if suffix == "lo" else "lo"
        point[f"within_five_pct_{bound}"] = 100 * sum(mass[: k // 20 + 1]) / denominator
    return point


def aggregate(samples, *, uncertainty=False):
    """Input is root x flow x attempts, with equal weight per root and no synchronized draw seeds."""
    if not samples or any(len(pair) != 2 for pair in samples):
        raise ValueError("Both flows are required at every root")
    n = len(samples[0][0])
    if any(len(values) != n for pair in samples for values in pair):
        raise ValueError("Unequal draw count")
    values = np.array([[case_curves(v) for v in pair] for pair in samples])
    by_root = 100 * values.mean(axis=1)
    pooled = by_root.mean(axis=0)
    both = 100 * values[:, :, :, :2, :].prod(axis=1).mean(axis=0)
    for i in range(n):
        point = dict(
            roots=len(samples),
            starts=2 * len(samples),
            n=n,
            k=i + 1,
            **failure_counts(samples, n, i + 1),
        )
        for j, metric in enumerate(("at", "every")):
            for bound, suffix in enumerate(("lo", "hi")):
                point[f"{metric}_{suffix}"] = float(pooled[i, bound, j])
                point[f"both_{metric}_{suffix}"] = float(both[i, bound, j])
                point[f"fail_{metric}_{suffix}"] = float(pooled[i, 2 + bound, j])
            if uncertainty and i + 1 in HORIZONS:
                point[f"{metric}_boot_lo"] = metrics.interval(by_root[:, i, 0, j])[0]
                point[f"{metric}_boot_hi"] = metrics.interval(by_root[:, i, 1, j])[1]
            else:
                point[f"{metric}_boot_lo"] = point[f"{metric}_boot_hi"] = None
        yield point


def sensitivity():
    for n in (5, 32, 100, 128, 256, 512, 1024, 4096):
        for failure in (0.05, 0.01, 0.005, 0.001):
            yield dict(
                n=n,
                assumed_failure=failure,
                detect_any=-math.expm1(n * math.log1p(-failure)),
                n_for_95=math.ceil(math.log(0.05) / math.log1p(-failure)),
                zero_failure_upper95=-math.expm1(math.log(0.05) / n),
            )


def order_rows(summary):
    by_group = {(r["model"], r["step"]): r for r in summary}
    yield ["Function / check", "$n$", *MODEL_NAMES.values()]
    labels = ("Data", "Signals", "Portfolio", "Risk", "Execution", "Validation", "Operations")
    checks = [
        (f"{step}. {label}", step, "full") for step, label in zip(stress.STEPS, labels, strict=True)
    ]
    checks.extend(
        [(r"\midrule Plan", "all", "plan"), ("Private", "all", "private"), ("Full", "all", "full")]
    )
    for label, step, metric in checks:
        group = [by_group[model, step] for model in MODEL_NAMES]
        (n,) = {r["slots"] for r in group}
        cells = []
        for r in group:
            passed = r[metric]
            unknown = r["unknown" if metric == "full" else f"{metric}_unknown"]
            cells.append(f"{passed}--{passed + unknown}" if unknown else passed)
        yield [(r"\midrule " if step == "D" else "") + label, n, *cells]


def paired_differences(profiles):
    """Difference in full success, retaining both flows and all resets per window."""
    cells = {}
    for r in profiles:
        if r["endpoint"] == "full":
            key = r["model"], r["root"], r["flow"]
            if key in cells:
                raise ValueError("Duplicate model/window/flow")
            cells[key] = np.array([r["passes"], r["passes"] + r["unknown"]]) / r["n"]
    rates = {
        m: 100
        * np.mean([[cells[m, root, f] for f in stress.FLOWS] for root in DESIGN["roots"]], axis=1)
        for m in MODEL_NAMES
    }
    for left, right in combinations(rates, 2):
        diff = rates[left] - rates[right][:, ::-1]
        omit = (diff.sum(axis=0) - diff) / (len(diff) - 1)
        yield dict(
            left=left,
            right=right,
            windows=len(diff),
            delta_lo=diff[:, 0].mean(),
            delta_hi=diff[:, 1].mean(),
            boot_lo=metrics.interval(diff[:, 0])[0],
            boot_hi=metrics.interval(diff[:, 1])[1],
            omit_one_min=omit[:, 0].min(),
            omit_one_max=omit[:, 1].max(),
        )


def format_audit(rows, journals=None):
    failures = {
        r["key"]: r["result"]
        for r in rows
        if stress_results.status(r) in ("commit-format", "report-format")
    }
    if journals is None:
        journals = (
            stress_run.LONG_OUT / "prefix.jsonl",
            stress_run.LONG_OUT / "trials.jsonl",
            stress_run.MATCHED_OUT / "trials.jsonl",
        )
    for path in journals:
        with path.open() as journal:
            for line in journal:
                event = json.loads(line)
                result = failures.get(event["key"])
                if not result or event["type"] != "reply":
                    continue
                phase = "commit" if result["status"] == "commit-format" else "recover"
                if event["phase"] == phase:
                    target = result["optimal" if phase == "commit" else "due"]
                    yield dict(
                        key=event["key"],
                        model=event["model"],
                        phase=phase,
                        **stress_results.inspect_format(event["response"], target),
                    )
                    del failures[event["key"]]
    if failures:
        raise ValueError("Unmatched format failures")


def analyze(out, tex):
    rows = []
    for source in (stress_run.LONG_OUT, stress_run.MATCHED_OUT):
        rows.extend(asyncio.run(stress_run.verify_high_k(source)))
    if {r["model"] for r in rows} != MODEL_NAMES.keys():
        raise ValueError("Missing or unexpected model in the matched order panel")
    trials = [score(row) for row in rows]
    save(out / "order_format_audit.csv", list(format_audit(rows)))
    roots = {root["id"]: root for root in stress.load()}
    audit = []
    for row, grade in zip(rows, trials, strict=True):
        result = row["result"]
        extra = stress_results.routing_cost_gap(roots[row["root"]], result)
        if extra is not None:
            audit.append(
                dict(
                    key=grade["key"],
                    model=grade["model"],
                    route_extra_ticks=extra,
                    tie_only=int(extra == 0 and result["report"] == result["due"]),
                )
            )
    save(out / "challenge_routing.csv", audit)
    summary = []
    for model in MODEL_NAMES:
        for step in (*stress.STEPS, "all"):
            group = [r for r in trials if r["model"] == model and step in ("all", r["step"])]
            summary.append(
                dict(
                    model=model,
                    step=step,
                    starts=len({(r["root"], r["flow"]) for r in group}),
                    slots=len(group),
                    missing_terminal=sum(bool(r["missing"]) for r in group),
                    **{k: sum(r[k] == 1 for r in group) for k in ENDPOINTS},
                    unknown=sum(r["full"] is None for r in group),
                    **{
                        k + "_unknown": sum(r[k] is None for r in group)
                        for k in ENDPOINTS
                        if k != "full"
                    },
                )
            )
    save(out / "challenge_scores.csv", summary)
    tex("challenge_scores.tex", order_rows(summary))
    cases = defaultdict(dict)
    for row in trials:
        group = cases[row["model"], row["root"], row["flow"]]
        if row["draw"] in group:
            raise ValueError(f"Duplicate high-k attempt {row['key']}")
        group[row["draw"]] = row
    save(out / "high_k_attempts.csv", trials)
    save(out / "high_k_precision.csv", list(sensitivity()))
    profiles, curves = [], []
    table = {model: {} for model in MODEL_NAMES}
    for model in MODEL_NAMES:
        for endpoint in ENDPOINTS:
            for scope, first in (("all", 1), ("suffix", stress.SPEC["prefix_draws"] + 1)):
                samples = []
                for root in DESIGN["roots"]:
                    pair = []
                    for flow in stress.FLOWS:
                        group = cases[model, root, flow]
                        values = [group[k][endpoint] for k in range(first, DESIGN["draws"] + 1)]
                        pair.append(values)
                        if scope == "all":
                            profiles.append(
                                dict(
                                    model=model,
                                    root=root,
                                    flow=flow,
                                    endpoint=endpoint,
                                    n=len(values),
                                    passes=values.count(1),
                                    failures=values.count(0),
                                    unknown=values.count(None),
                                    outcomes="".join("?" if v is None else str(v) for v in values),
                                )
                            )
                    samples.append(pair)
                for point in aggregate(samples, uncertainty=endpoint == "full"):
                    curves.append(dict(model=model, endpoint=endpoint, scope=scope, **point))
                    if scope == "all" and endpoint == "full":
                        table[model][point["k"]] = point
    save(out / "high_k_starts.csv", profiles)
    save(out / "high_k_curves.csv", curves)
    # verify_high_k preserves journal insertion order (the prefix precedes the extension).
    runs = []
    for model in MODEL_NAMES:
        sequences = [
            [r["full"] for r in cases[model, root, flow].values()]
            for root in DESIGN["roots"]
            for flow in stress.FLOWS
        ]
        runs.extend(dict(model=model, **point) for point in consecutive(sequences))
    save(out / "high_k_consecutive.csv", runs)
    save(out / "paired_order_differences.csv", list(paired_differences(profiles)))
    tex("high_k.tex", repeat_rows(table))
    action_audit.analyze(out, rows)


def repeat_rows(table):
    horizons = (1, 5, 32, 64, 100, 128)
    yield ["Measure", "Model", *horizons]
    for metric, label in (
        ("at", r"\midrule At least one pass"),
        ("every", r"\addlinespace All $k$ pass"),
        ("within_five_pct", r"\addlinespace At least 95\% pass"),
        ("p95_failures", r"\addlinespace Failures, 95th pct."),
    ):
        fmt = count_span if metric == "p95_failures" else percent
        for i, model in enumerate(MODEL_NAMES):
            values = [fmt(table[model][k], metric) for k in horizons]
            yield [label if i == 0 else "", MODEL_NAMES[model], *values]


def count_span(point, name):
    lo, hi = point[name + "_lo"], point[name + "_hi"]
    return str(lo) if lo == hi else f"{lo}--{hi}"


def percent(point, name):
    def fmt(value, bound):
        if 0 < value < 0.05:
            return "$<0.05$"
        complement = point["fail_every_" + ("hi" if bound == "lo" else "lo")]
        if 99.95 <= value < 100 or (name in ("at", "both_at") and value == 100 and complement > 0):
            return "$>99.9$"
        return f"{value:.1f}"

    lo, hi = [fmt(point[name + "_" + bound], bound) for bound in ("lo", "hi")]
    return lo if lo == hi else f"{lo}--{hi}"
