"""Exploratory falsification of the queue mechanism, not a model or market estimate.

Design fixed before computing this sweep. Use all 125 book.windows(), both
parent sides, Touch and Memory, and shadow / fixed / response / coupled.
Generate the original innovations once per window. Add k = -1, 0, +1, +6 lots
to each new provider order (both opening quotes and both closing maker quotes).
Zero lots means no post. Do not change lifetimes, rival orders, references, the
nine-tick reserve or the 96-lot mandate. The fresh supply range per quote is
0–2, 1–3 (original), 2–4 or 7–9. At +6 even the minimum fresh supply exceeds
the two-lot slice plus the largest rival (four): a structural negative control,
not another calibration. At every k freeze orders and/or maker centres to the
shadow of that same k, side and policy, never to another liquidity condition.

Each cell has 250 side-paths, 24,000 target lots and 12,000 decisions. Count
every decision. Rival change means a different (lots, tick-notional) versus
omitting just this slice at the same history, or the whole stream (shadow).
Report both percentages, their signed stream-minus-slice gap (not a carryover
count), and rival lots per decision, actual minus omitted. Shadow fills are
previews. Record both shortfalls in bp of target notional (residual marked at
terminal or arrival), and signed world differences including coupled minus
fixed. Touch minus Memory shortfall is the Memory benefit; its world-minus-
shadow difference is the interaction. Compare each k to k=0 on the same paths.

Use the original 20,000-draw pointwise percentile bootstrap over the 25
paired annual means (five windows and both sides together). No selection,
multiple-testing claims or inference about actual trading. World contrasts
are path effects conditional on this simulator and order of adaptation.
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from . import book
from .analysis import save

DEPTHS = (-1, 0, 1, 6)
POLICIES = ("touch", "memory")
WORLDS = tuple(book.SPEC["worlds"])
LIQ_TICKS = 2
SHORTFALLS = ("terminal_bp", "arrival_bp", "terminal_liq_bp", "arrival_liq_bp")


def liquidation_shortfall(rows, side, trace, *, mark_terminal=True, liq_ticks=LIQ_TICKS):
    """Shortfall charging unfilled residual lots a realistic liquidation friction (spread + fee)."""
    if liq_ticks < 0:
        raise ValueError("Liquidation friction must be nonnegative")
    arrival = rows[1][1]
    target = book.SPEC["parent_lots"]
    cost = filled = 0
    for (_, px), event in zip(rows[1:-1], trace, strict=True):
        qty, limit = event["order"]
        got, paid = book.execution(event["trades"])
        if (got, paid) != (event["filled"], event["paid"]) or not 0 <= got <= qty:
            raise ValueError("Fill ledger does not reconcile")
        if any(side * (p - limit) > 0 or q <= 0 for _, p, q in event["trades"]):
            raise ValueError("Trade outside limit or nonpositive fill")
        cost += side * ((px - arrival) * got + paid) + book.SPEC["fee_ticks"] * got
        filled += got
    unfilled = target - filled
    if unfilled < 0:
        raise ValueError("Filled lots exceed mandate")
    if mark_terminal:
        cost += side * (rows[-1][1] - arrival) * unfilled
    cost += liq_ticks * unfilled
    return 10000 * cost / (arrival * target)


def provider_depth(shocks, k):
    """Change only fresh supply. Book.submit with zero lots neither trades nor posts."""
    if type(k) is not int or k not in DEPTHS:
        raise ValueError("Unknown provider depth shift")
    return tuple(
        (bid + k, ask + k, taker, flow, mb + k, ma + k, life)
        for bid, ask, taker, flow, mb, ma, life in shocks
    )


def paired_worlds(rows, shocks, side, policy):
    """Freeze orders and then release makers and the parent against this exact shadow."""
    shadow = book.simulate(rows, shocks, side, policy, "shadow")
    worlds = {"shadow": shadow}
    for world in WORLDS[1:]:
        worlds[world] = book.simulate(rows, shocks, side, policy, world, shadow)
    return worlds


def rival_effects(trace, shadow):
    """All-decision rates and rival lots/decision, actual minus omitted (not side-scaled)."""
    actual = [e["rival"] for e in trace]
    effects = {}
    for name, omitted in (
        ("slice", [e["rival_without"] for e in trace]),
        ("stream", [e["rival"] for e in shadow]),
    ):
        pairs = list(zip(actual, omitted, strict=True))
        delta = [a[0] - b[0] for a, b in pairs]
        effects[f"{name}_changed_pct"] = 100 * mean(a != b for a, b in pairs)
        effects[f"{name}_rival_lots_delta"] = mean(delta)
        effects[f"{name}_fewer_pct"] = 100 * mean(q < 0 for q in delta)
        effects[f"{name}_more_pct"] = 100 * mean(q > 0 for q in delta)
        effects[f"{name}_price_only_pct"] = 100 * mean(a[0] == b[0] and a != b for a, b in pairs)
    effects["stream_minus_slice_pp"] = effects["stream_changed_pct"] - effects["slice_changed_pct"]
    return effects


def path_metrics(rows, side, trace, shadow):
    return dict(
        terminal_bp=book.shortfall(rows, side, trace),
        arrival_bp=book.shortfall(rows, side, trace, mark_terminal=False),
        terminal_liq_bp=liquidation_shortfall(rows, side, trace),
        arrival_liq_bp=liquidation_shortfall(rows, side, trace, mark_terminal=False),
        fill_pct=100 * sum(e["filled"] for e in trace) / book.SPEC["parent_lots"],
        immediate_ticks=mean(side * (sum(e["after"]) - sum(e["before"])) / 2 for e in trace),
        mid_changed_pct=100
        * mean(sum(e["close"]) != sum(s["close"]) for e, s in zip(trace, shadow, strict=True)),
        **rival_effects(trace, shadow),
    )


def paired_window(year, block, rows):
    """Yield one complete depth × policy × world panel for each mirrored parent."""
    shocks = tuple(book.innovations(year, block, rows))
    depths = {k: provider_depth(shocks, k) for k in DEPTHS}
    for side in (1, -1):
        panel = {}
        for k, noise in depths.items():
            for policy in POLICIES:
                worlds = paired_worlds(rows, noise, side, policy)
                for world, trace in worlds.items():
                    panel[k, policy, world] = path_metrics(rows, side, trace, worlds["shadow"])
        path = dict(
            year=year,
            block=block,
            start=rows[0][0],
            end=rows[-1][0],
            side=side,
            decisions=len(shocks),
            target_lots=book.SPEC["parent_lots"],
        )
        yield path, panel


def comparisons(panel, k):
    """Construct every signed shortfall contrast on one path before aggregation."""

    def difference(left, right):
        return {metric: left[metric] - right[metric] for metric in SHORTFALLS}

    values = {}
    for policy in POLICIES:
        for world in WORLDS:
            values["level", policy, world, ""] = panel[k, policy, world]
        for earlier, later in combinations(WORLDS, 2):
            values["world_difference", policy, later, earlier] = difference(
                panel[k, policy, later], panel[k, policy, earlier]
            )
    benefit = {w: difference(panel[k, "touch", w], panel[k, "memory", w]) for w in WORLDS}
    for world in WORLDS:
        values["memory_benefit", "touch-minus-memory", world, ""] = benefit[world]
        values["interaction", "touch-minus-memory", world, "shadow"] = difference(
            benefit[world], benefit["shadow"]
        )
    return values


def summarize(panels):
    """Pointwise intervals for each estimand and its paired change from original depth."""
    cells = defaultdict(list)
    for path, panel in panels:
        base = comparisons(panel, 0)
        for k in DEPTHS:
            for key, scores in comparisons(panel, k).items():
                for metric, score in scores.items():
                    cells[k, *key, metric].append(
                        dict(year=path["year"], value=score, vs_k0=score - base[key][metric])
                    )
    for (k, kind, policy, world, minus_world, metric), records in cells.items():
        value, lo, hi = book.estimate(records, "value")
        delta, dlo, dhi = book.estimate(records, "vs_k0")
        yield dict(
            k=k,
            kind=kind,
            policy=policy,
            world=world,
            minus_world=minus_world,
            metric=metric,
            years=len({r["year"] for r in records}),
            paths=len(records),
            decisions=len(records) * (book.SPEC["fixings"] - 2),
            target_lots=len(records) * book.SPEC["parent_lots"],
            estimate=value,
            lo95=lo,
            hi95=hi,
            vs_k0=delta,
            vs_k0_lo95=dlo,
            vs_k0_hi95=dhi,
        )


def analyze(out):
    """Write path-level measurements and signed, paired annual-cluster summaries."""
    panels = [pair for window in book.windows() for pair in paired_window(*window)]
    first, last = book.SPEC["years"]
    expected = [
        (year, block, side)
        for year in range(first, last + 1)
        for block in range(book.SPEC["windows_per_year"])
        for side in (1, -1)
    ]
    if [(p["year"], p["block"], p["side"]) for p, _ in panels] != expected:
        raise ValueError("Incomplete or misordered paired annual panels")
    paths = [
        dict(**path, k=k, policy=policy, world=world, **scores)
        for path, panel in panels
        for (k, policy, world), scores in panel.items()
    ]
    summary = list(summarize(panels))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "book_sensitivity_paths.csv", paths)
    save(out / "book_sensitivity_summary.csv", summary)
