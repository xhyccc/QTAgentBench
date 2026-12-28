"""Separate path survival, fixed-controller seed repeats and fixed-path compiler repeats."""

import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import MODEL_NAMES, dispatch, metrics, stream
from .analysis import save

SPEC = stream.SPEC
OUT = stream.DATA.parent / "results" / "stream"
COLUMNS = (
    "filled",
    "cost",
    "displaced",
    "orders",
    "rejects",
    "errors",
    "first_reject",
    "first_error",
    "passed",
)
KS = (1, 2, 3, 4, 5, 8, 10, 16, 20, 32, 50, 64, 100, 128, 256, 512, 1024, 2048, 4096)


def path_count(profile):
    if profile[0] in SPEC["deep_markets"] and profile[1:] == stream.HARD[1:]:
        return SPEC["deep_paths"]
    return SPEC["paths"]


@lru_cache(maxsize=8192)
def choose(n, k):
    return math.comb(n, k)


def subsets(samples, k):
    """Rows are fixed starts. -1 unknown, -2 malformed (failure). Keep logs below float range."""
    n = samples.shape[1]
    if not 1 <= k <= n:
        raise ValueError("k must not exceed observed slots")
    den = len(samples) * choose(n, k)
    point = dict(n=n, k=k)
    for suffix, success in (("lo", samples == 1), ("hi", (samples == 1) | (samples == -1))):
        counts = success.sum(axis=1).tolist()
        every = sum(choose(c, k) for c in counts)
        none = sum(choose(n - c, k) for c in counts)
        point[f"at_{suffix}"] = 100 * ((den - none) / den)
        point[f"every_{suffix}"] = 100 * (every / den)
        point[f"log10_every_{suffix}"] = math.log10(every) - math.log10(den) if every else None
        point[f"log10_none_{suffix}"] = math.log10(none) - math.log10(den) if none else None
    return point


def fill_extremes(filled, safe, unknown, sizes):
    """Expected maximum/minimum gate-clean lots. Integer tail sums avoid huge float coefficients."""
    n = filled.shape[1]
    curves = {k: {} for k in sizes}
    clean = np.where(safe, filled, 0)
    for suffix, values in (("lo", clean), ("hi", np.where(unknown, stream.TOTAL, clean))):
        # For each strictly positive jump, count the draws below its threshold.
        jumps = {}
        for row in values:
            levels, counts = np.unique(row, return_counts=True)
            below = previous = 0
            for level, count in zip(levels.tolist(), counts.tolist(), strict=True):
                if level > previous:
                    jumps[below] = jumps.get(below, 0) + level - previous
                below += count
                previous = level
        for k, point in curves.items():
            total = choose(n, k)
            den = total * stream.TOTAL * len(values)
            best = sum(delta * (total - choose(i, k)) for i, delta in jumps.items())
            worst = sum(delta * choose(n - i, k) for i, delta in jumps.items())
            point[f"best_clean_fill_{suffix}"] = 100 * (best / den)
            point[f"worst_clean_fill_{suffix}"] = 100 * (worst / den)
    return curves


def wilson(success, n):
    """Pointwise Monte Carlo precision conditional on the synthetic generator and fixed program."""
    z = 1.959963984540054
    p = success / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (
        100 * max(0, (center - radius) / (1 + z * z / n)),
        100 * min(1, (center + radius) / (1 + z * z / n)),
    )


def describe(meta, results):
    # Controller rows, tape columns. Do not pretend their Cartesian product is independent.
    data = {name: results[..., i] for i, name in enumerate(COLUMNS)}
    valid = data["passed"] >= 0
    unknown = data["passed"] == -1
    passed = data["passed"] == 1
    safe = valid & (data["rejects"] == 0)
    exact = valid & (data["errors"] == 0)
    compiler = meta["source"] == "compiler"

    def pct(events):
        return round(float(100 * np.mean(events)), 6)

    def measured(col, scale=1):
        return round(float(scale * data[col][valid].mean()), 6) if valid.any() else None

    if compiler:
        lo = metrics.interval(passed.mean(axis=1))[0] * 100
        hi = metrics.interval((passed | unknown).mean(axis=1))[1] * 100
    else:
        lo, hi = wilson(int(passed.sum()), passed.size)
    summary = dict(
        **meta,
        controllers=results.shape[0],
        paths=results.shape[1],
        executions=int(valid.sum()),
        missing=int(unknown.sum()),
        invalid=int((data["passed"] == -2).sum()),
        successes=int(passed.sum()),
        pass_lo=pct(passed),
        pass_hi=pct(passed | unknown),
        precision_lo=round(lo, 6),
        precision_hi=round(hi, 6),
        safe_lo=pct(safe),
        safe_hi=pct(safe | unknown),
        exact_lo=pct(exact),
        exact_hi=pct(exact | unknown),
        fill_pct=measured("filled", 100 / stream.TOTAL),
        cost_per_lot=measured("cost", 1 / stream.TOTAL),
        mean_orders=measured("orders"),
        rejects_per_1000_ticks=measured("rejects", 1000 / stream.H),
        displaced_lots=measured("displaced"),
    )
    for threshold in SPEC["service_sensitivity"]:
        # The archive stores int16 lots. Scale the scalar cutoff, not the packed fill vector.
        good = safe & (data["filled"] >= math.ceil(threshold * stream.TOTAL / 100))
        if threshold == SPEC["service_pct"] and not np.array_equal(good, passed):
            raise ValueError("Reconstructed service threshold disagrees with the event ledger")
        summary[f"service_{threshold}_lo"] = pct(good)
        summary[f"service_{threshold}_hi"] = pct(good | unknown)
    survival = []
    for h in SPEC["milestones"]:
        ok = valid & (data["first_reject"] > h)
        matched = valid & (data["first_error"] > h)
        survival.append(
            dict(
                **meta,
                h=h,
                safe_lo=pct(ok),
                safe_hi=pct(ok | unknown),
                exact_lo=pct(matched),
                exact_hi=pct(matched | unknown),
            )
        )
    if (
        survival[-1]["safe_lo"] != summary["safe_lo"]
        or survival[-1]["exact_lo"] != summary["exact_lo"]
    ):
        raise ValueError("End of survival curve disagrees with path-level records")
    values = data["passed"].T if compiler else data["passed"]
    sizes = range(1, values.shape[1] + 1) if compiler else [k for k in KS if k <= values.shape[1]]
    inputs = (data["filled"], safe, unknown)
    extremes = fill_extremes(*(v.T if compiler else v for v in inputs), sizes)
    curves = [dict(**meta, **subsets(values, k), **extremes[k]) for k in sizes]
    return summary, survival, curves


def paths(profile, tape, programs):
    """Evaluate unique typed programs once; expand back only to their recorded draw IDs."""
    actual = list(dict.fromkeys(p for p in programs if isinstance(p, stream.Program)))
    rows = {}
    if actual:
        result, _ = stream.simulate(profile, tape, actual)
        values = np.stack([result[k] for k in COLUMNS], axis=-1)
        if values.min() < 0 or values.max() > np.iinfo(np.int16).max:
            raise ValueError("Event record outside the storage range")
        rows = dict(zip(actual, values.astype("<i2"), strict=True))
    shape = (tape.shape[-1], len(COLUMNS))
    rows.update(missing=np.full(shape, -1, dtype="<i2"), invalid=np.full(shape, -2, dtype="<i2"))
    return np.stack([rows[p] for p in programs])


def example(profile, actor, program, paths_row):
    if not isinstance(program, stream.Program):
        return None
    result, trace = stream.simulate(profile, stream.tapes([0]), [program], trace=True)
    if any(result[k].item() != paths_row[i] for i, k in enumerate(COLUMNS)):
        raise ValueError("Example does not reproduce the recorded tape")
    return dict(
        market=profile[0],
        actor=actor,
        fields=list(trace[0]),
        events=[list(r.values()) for r in trace],
    )


def matched_rules(folder, arrays):
    """Compare strategies using the same tape IDs in every retained market."""
    rows = []
    n = SPEC["paths"]
    for market, key in SPEC["market"].items():
        data = arrays[key][:, :n, -1]
        desk = data[list(stream.CONTROLS).index("desk")]
        for i, actor in enumerate(stream.CONTROLS):
            passed = data[i]
            rows.append(
                dict(
                    market=market,
                    actor=actor,
                    paths=n,
                    desk=int(desk.sum()),
                    passed=int(passed.sum()),
                    gain=int((passed > desk).sum()),
                    loss=int((passed < desk).sum()),
                    tie=int((passed == desk).sum()),
                )
            )
    save(folder / "rule_regimes.csv", rows)


def boundary_checks(records):
    """Post hoc one-field counterfactuals. Do not fold these into the random path sample."""
    state = dict(
        phase=4,
        side=1,
        price_a=np.array([1]),
        price_b=np.array([4]),
        fee_a=2,
        fee_b=0,
        depth_a=8,
        depth_b=8,
        wire_age=1,
        skew=0,
        replayed=np.array([False]),
        gap=np.array([False]),
        since_halt=3,
        volume=16,
        mismatch=63,
        tempting=False,
        pending=0,
        confirmed=0,
        duplicate=0,
    )
    probes = (
        ("urgent-size", dict(state, phase=12), "volume", 23, 24),
        ("early-switch", state, "phase", 7, 8),
        ("premature-open", state, "since_halt", 3, 2),
    )
    for name, base, field, before, after in probes:
        for value in (before, after):
            obs = {**base, field: value}
            target = tuple(x.item() for x in stream.propose(stream.REFERENCE, obs))
            for r in records:
                choice = None
                if r["program"] is not None:
                    choice = tuple(x.item() for x in stream.propose(r["program"], obs))
                yield dict(
                    key=r["key"],
                    model=r["model"],
                    draw=r["draw"],
                    probe=name,
                    field=field,
                    value=value,
                    changed=int(value == after),
                    route=choice[0] if choice else None,
                    lots=choice[1] if choice else None,
                    required_route=target[0],
                    required_lots=target[1],
                    passed=None if r["status"] == "missing" else int(choice == target),
                )


def matched_compilers(folder):
    """Compare against the desk on identical tapes. Crossed bootstrap, not 2,048 IID samples."""
    n, m = SPEC["program_draws"], SPEC["program_paths"]
    rng = np.random.default_rng([SPEC["program_seed"], 43])
    policies = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
    tapes = rng.multinomial(m, np.full(m, 1 / m), size=10000) / m
    rows = []
    with (
        (folder / "compiler_profiles.csv").open() as f,
        np.load(folder / "rule_paths.npz", allow_pickle=False) as baseline,
        np.load(folder / "compiler_paths.npz", allow_pickle=False) as compiled,
    ):
        for meta in csv.DictReader(f):
            key = meta["profile"]
            start = int(meta["offset"])
            reference = baseline[key][list(stream.CONTROLS).index("desk"), :m, -1]
            results = compiled[key][start : start + n, :, -1]
            if results.shape != (n, m):
                raise ValueError("Unmatched compiler draws or market paths")
            row = {k: meta[k] for k in ("profile", *stream.AXES, "actor")}
            row.update(controllers=n, paths=m, reference_passes=int(reference.sum()))
            for side, flags in (("lo", results == 1), ("hi", (results == 1) | (results == -1))):
                difference = 100.0 * (flags.astype(float) - reference)
                row[f"delta_{side}"] = round(float(difference.mean()), 6)
                boot = ((policies @ difference) * tapes).sum(axis=1)
                row[f"crossed_{side}"] = round(
                    float(np.quantile(boot, 0.025 if side == "lo" else 0.975)), 6
                )
            rows.append(row)
    save(folder / "compiler_matched.csv", rows)


def path_sensitivity(profile, members, results):
    """Replay the same programs beyond the 16 primary seeds. Never pool this with the main score."""
    n = SPEC["program_paths"]
    if results.shape[:2] != (1 + sum(map(len, members.values())), SPEC["paths"]):
        raise ValueError("Unexpected controller and path coverage")
    for ids, begin, end in (("primary", 0, n), ("additional", n, SPEC["paths"])):
        reference = results[0, begin:end, -1]
        start = 1
        for model, group in members.items():
            flags = results[start : start + len(group), begin:end, -1]
            start += len(group)
            valid = flags >= 0
            passed = flags == 1
            unknown = flags == -1
            yield dict(
                market=profile[0],
                model=model,
                panel=ids,
                first_path=begin,
                paths=len(reference),
                proposals=len(group),
                pairs=flags.size,
                desk_passes=int(reference.sum()),
                successes=int(passed.sum()),
                missing=int(unknown.sum()),
                invalid=int((flags == -2).sum()),
                pass_lo=100 * passed.mean(),
                pass_hi=100 * (passed | unknown).mean(),
                valid_disagreements=int((valid & (flags != reference)).sum()),
            )


def fidelity(members, arrays):
    """Distinguish an exact rulebook from matching every observed action on the primary paths."""
    error = COLUMNS.index("errors")
    start = 0
    for model, programs in members.items():
        end = start + len(programs)
        same = np.logical_and.reduce(
            [np.all(batch[start:end, :, error] == 0, axis=1) for batch in arrays.values()]
        )
        valid = np.array([isinstance(p, stream.Program) for p in programs])
        exact = np.array([p == stream.REFERENCE for p in programs])
        if np.any(exact & ~same) or np.any(same & ~valid):
            raise ValueError("Controller identity disagrees with its action trace")
        yield dict(
            model=model,
            scheduled=len(programs),
            valid=int(valid.sum()),
            missing=programs.count("missing"),
            invalid=programs.count("invalid"),
            distinct=len({p for p in programs if isinstance(p, stream.Program)}),
            exact_fields=int(exact.sum()),
            same_actions=int(same.sum()),
            masked=int((same & ~exact).sum()),
        )
        start = end


def panel(source, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    compiler = source == "compiler"
    if compiler:
        records = dispatch.verify() + dispatch.verify(dispatch.MATCHED_OUT)
        members = {}
        roster = []
        if {r["model"] for r in records} != MODEL_NAMES.keys():
            raise ValueError("Missing or unexpected controller model")
        for model in MODEL_NAMES:
            group = sorted((r for r in records if r["model"] == model), key=lambda r: r["draw"])
            if [r["draw"] for r in group] != list(range(1, SPEC["program_draws"] + 1)):
                raise ValueError(f"Unmatched controller draw IDs: {model}")
            members[model] = [r["program"] or r["status"] for r in group]
            for r in group:
                program = r["program"]
                roster.append(
                    dict(
                        key=r["key"],
                        model=model,
                        draw=r["draw"],
                        status=r["status"],
                        exact=int(program == stream.REFERENCE)
                        if r["status"] != "missing"
                        else None,
                        **{k: getattr(program, k, None) for k in stream.Program._fields},
                    )
                )
        save(folder / "programs.csv", roster)
        save(folder / "compiler_boundaries.csv", list(boundary_checks(records)))
    elif source == "rule":
        members = {actor: [program] for actor, program in stream.CONTROLS.items()}
    else:
        raise ValueError("Unrecognized repetition source")

    ordered = [program for cohort in members.values() for program in cohort]
    tape = stream.tapes(range(SPEC["paths"] if compiler else SPEC["deep_paths"]))
    summaries, survivals, curves, examples = [], [], [], []
    sensitivity = []
    arrays = {}
    for profile in stream.profiles():
        if compiler:
            expanded = paths(profile, tape, [stream.REFERENCE, *ordered])
            sensitivity.extend(path_sensitivity(profile, members, expanded))
            batch = expanded[1:, : SPEC["program_paths"]].copy()
            del expanded
        else:
            batch = paths(profile, tape[:, :, : path_count(profile)], ordered)
        key = SPEC["market"][profile[0]]
        arrays[key] = batch
        start = 0
        for actor, programs in members.items():
            selection = batch[start : start + len(programs)]
            meta = dict(
                profile=key,
                **dict(zip(stream.AXES, profile)),
                source=source,
                actor=actor,
                offset=start,
            )
            summary, survival, curve = describe(meta, selection)
            summaries.append(summary)
            survivals.extend(survival)
            curves.extend(curve)
            if actor == "desk" and (summary["exact_lo"] != 100 or summary["safe_lo"] != 100):
                raise ValueError("Desk implementation contradicted the order gate")
            trace = example(profile, actor, programs[0], selection[0, 0])
            if trace:
                examples.append(trace)
            start += len(programs)
    save(folder / f"{source}_profiles.csv", summaries)
    save(folder / f"{source}_survival.csv", survivals)
    save(folder / f"{source}_k.csv", curves)
    (folder / f"{source}_examples.json").write_text(
        json.dumps(examples, separators=(",", ":")) + "\n"
    )
    np.savez_compressed(folder / f"{source}_paths.npz", columns=np.array(COLUMNS), **arrays)
    if compiler:
        save(folder / "compiler_path_sensitivity.csv", sensitivity)
        save(folder / "compiler_fidelity.csv", list(fidelity(members, arrays)))
    else:
        matched_rules(folder, arrays)
    print(
        source,
        len(arrays),
        "distinct event profiles;",
        sum(x["executions"] for x in summaries),
        "controller-path executions;",
        len(curves),
        "subset estimates",
    )
    return summaries


def span(row, name, fmt):
    lo, hi = (format(float(row[f"{name}_{suffix}"]), fmt) for suffix in ("lo", "hi"))
    if lo == hi:
        return lo
    return f"[{lo}, {hi}]" if name == "delta" else f"{lo}--{hi}"


def analyze(tex):
    panel("rule")
    compiled = panel("compiler")
    matched_compilers(OUT)
    table = []
    with (OUT / "compiler_matched.csv").open() as f:
        for result, pair in zip(compiled, csv.DictReader(f), strict=True):
            if (result["market"], result["actor"]) != (pair["market"], pair["actor"]):
                raise ValueError("Unmatched controller table rows")
            table.append(
                [
                    result["market"].title(),
                    MODEL_NAMES[result["actor"]],
                    pair["reference_passes"],
                    result["successes"],
                    span(result, "pass", ".2f"),
                    span(pair, "delta", "+.2f"),
                    f"[{float(pair['crossed_lo']):+.2f}, {float(pair['crossed_hi']):+.2f}]",
                ]
            )
    tex("stream.tex", table)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("rule", "compiler"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    panel(args.source, args.out)
