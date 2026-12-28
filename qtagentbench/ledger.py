"""Matched accounting ablations and public response, separate from all model scores."""

from itertools import product

import numpy as np

from . import metrics, stream
from .analysis import save

TAPES = range(5120, 6144)
RULES = {
    "neither": stream.CONTROLS["credit"],
    "unique": stream.REFERENCE._replace(reserve=0),
    "reserve": stream.REFERENCE._replace(unique=0),
    "both": stream.REFERENCE,
}
WORLDS = ("preview", "shared")


class _Preview(stream.EventGym):
    """Record the private execution but let the next buyer see the untouched supply."""

    def _public_depth(self, a, b):
        return a, b


def paired(profile, innovations, rules=RULES):
    """Include an inactive controller as a negative control in both books."""
    programs = [*rules.values(), stream.REFERENCE._replace(clip=0, late_clip=0)]
    handler = stream.controller(programs)
    preview = _Preview(profile, innovations, len(programs))
    shared = stream.EventGym(profile, innovations, len(programs))
    left, _ = preview.reset()
    right, _ = shared.reset()
    for _ in range(stream.H):
        for field in ("depth_a", "depth_b"):
            if np.any(left[field] != right[field][-1]):
                raise ValueError("Private fills affected subsequent public supply in preview")
        left, *_ = preview.step(stream.propose(handler, left))
        right, *_ = shared.step(stream.propose(handler, right))
        if np.any(preview._last_event["rival"] != shared._last_event["rival"][-1]):
            raise ValueError("Private fills changed the next buyer's fill in preview")
    results = {}
    for world, env in zip(WORLDS, (preview, shared), strict=True):
        summary = env.summary()
        if summary["filled"][-1].any() or summary["rejects"][-1].any():
            raise ValueError("The inactive order changed the control")
        for i, rule in enumerate(rules):
            results[world, rule] = {
                k: summary[k][i].astype(int) for k in ("filled", "rejects", "passed", "displaced")
            }
    return results


def contrasts(cells):
    """Separate complementarity within a book from its change between books."""
    by_world = {}
    for w in WORLDS:
        fills = {k: cells[w, k]["filled"] for k in RULES}
        both, neither = fills["both"], fills["neither"]
        by_world[w] = {
            "both_vs_neither": both - neither,
            "reserve_given_unique": both - fills["unique"],
            "unique_given_reserve": both - fills["reserve"],
            "interaction": both - fills["unique"] - fills["reserve"] + neither,
        }
    for key, preview in by_world["preview"].items():
        shared = by_world["shared"][key]
        yield key, (preview, shared, shared - preview)


def analyze(out):
    tape = stream.tapes(TAPES)
    paths, means, effects = [], [], []
    for profile in stream.profiles():
        market = profile[0]
        cells = paired(profile, tape)
        for i, key in enumerate(TAPES):
            row = dict(market=market, tape=key)
            for (world, rule), values in cells.items():
                row.update({f"{world}_{rule}_{k}": int(x[i]) for k, x in values.items()})
            paths.append(row)
        for world, rule in product(WORLDS, RULES):
            sample = cells[world, rule]
            means.append(
                dict(
                    market=market,
                    world=world,
                    rule=rule,
                    paths=len(TAPES),
                    fill_pct=100 * sample["filled"].mean() / stream.TOTAL,
                    service_passes=sample["passed"].sum(),
                    mean_rejects=sample["rejects"].mean(),
                    mean_displaced=sample["displaced"].mean(),
                )
            )
        for label, (preview, shared, delta) in contrasts(cells):
            values = 100 * delta / stream.TOTAL
            lo, hi = metrics.interval(values)
            row = dict(
                market=market,
                contrast=label,
                paths=len(TAPES),
                shared_minus_preview_pp=values.mean(),
                lo95_pp=lo,
                hi95_pp=hi,
            )
            for world, lots in zip(WORLDS, (preview, shared), strict=True):
                pp = 100 * lots / stream.TOTAL
                row[world + "_pp"] = pp.mean()
                row[world + "_lo95_pp"], row[world + "_hi95_pp"] = metrics.interval(pp)
            effects.append(row)
    for name, rows in (("paths", paths), ("cells", means), ("contrasts", effects)):
        save(out / f"ledger_{name}.csv", rows)
