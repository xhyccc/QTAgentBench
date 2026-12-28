"""Which rival outcomes can coexist with the same private execution record?

Post hoc, finite intervention grid. Hold the mandate, submitted split, demand,
branch, rescue terms and message noise fixed. Vary only the two supply draws
within the branch, after bank selection. These are not model trials.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from typing import NamedTuple

from . import desk, stress
from .analysis import save


class World(NamedTuple):
    supply: tuple
    fills: tuple
    depth: tuple
    rival: tuple
    loss: int


def rival_loss(fills, requests, completed):
    """Sufficient evidence under common, exhaustive crossing at both venues."""
    if not all(
        0 <= done <= asked and own >= 0
        for own, asked, done in zip(fills, requests, completed, strict=True)
    ):
        raise ValueError("Invalid execution quantities")
    return sum(
        min(own, asked - done) for own, asked, done in zip(fills, requests, completed, strict=True)
    )


def sweep(levels, quantity):
    """Direct array sweep, keeping distinct same-price orders in arrival order."""
    trades, rest = [], []
    for price, lots in levels:
        taken = min(quantity, lots)
        if taken:
            trades.append((price, taken))
        if lots > taken:
            rest.append((price, lots - taken))
        quantity -= taken
    return tuple(trades), rest


def worlds(ticket):
    obs, branch = ticket["execution"], ticket["branch"]
    if branch not in stress.FLOWS:
        raise ValueError("Unknown supply branch")
    for shocks in product(ticket["shock_sizes"], repeat=2):
        own, depth, rival = [], [], []
        for v, shift, requested in zip("AB", shocks, ticket["rival_requests"], strict=True):
            levels = [tuple(row) for row in ticket["asks"][v]]
            if branch == "refill":
                levels.append((obs["arrival"] + 1, shift))
            levels.sort(key=lambda x: x[0])
            if any(not 0 < px - obs["arrival"] <= 10 or size <= 0 for px, size in levels):
                raise ValueError("Offers must all be inside the common crossing limit")
            if branch == "withdrawal":
                _, levels = sweep(levels, shift)
            depth.append(sum(q for _, q in levels))
            filled, remaining = sweep(levels, obs["submitted"][v.lower() + "_lots"])
            own.append(filled)
            rival.append(min(requested, sum(q for _, q in remaining)))
        requests = ticket["rival_requests"]
        lost = sum(min(b, r) - g for b, r, g in zip(depth, requests, rival, strict=True))
        sizes = [sum(q for _, q in per_venue) for per_venue in own]
        if lost != rival_loss(sizes, requests, rival):
            raise ValueError("Fill-based identity violated")
        yield World(shocks, tuple(own), tuple(depth), tuple(rival), lost)


def ticket_for(root, branch, *, public=False):
    """Expose even the shock family and the rival's order; never expose the RNG seed."""
    order = stress.optimal(root)
    obs, _ = stress.feedback(root, stress.CHALLENGE, branch, order)
    queues = obs.pop("queues")
    if public:
        obs["rival_filled"] = [q["rival_filled"] for q in queues]
    s = root["stress"]
    return dict(
        branch=branch,
        shock_sizes=list(range(2 + s, 6 + s)) if branch == "withdrawal" else [1, 2, 3],
        asks={v: root["venues"][v]["asks"] for v in "AB"},
        rival_requests=[q["rival_requested"] for q in queues],
        execution=obs,
    )


def receipt_key(obs):
    unique = {}
    for r in obs["receipts"]:
        if r["parent"] != obs["parent"] or r["status"] != "FILL":
            continue
        if unique.setdefault(r["receipt"], r) != r:
            raise ValueError("Conflicting redelivery")
    return tuple(
        tuple(sorted((r["price"], r["lots"]) for r in unique.values() if r["venue"] == v))
        for v in "AB"
    )


def compatible(ticket):
    obs = ticket["execution"]
    fills = receipt_key(obs)
    available = [
        w
        for w in worlds(ticket)
        if tuple(tuple(sorted(leg)) for leg in w.fills) == fills
        and ("rival_filled" not in obs or list(w.rival) == obs["rival_filled"])
    ]
    if not available:
        raise ValueError("No allowed supply state explains the observations")
    return available


def prompt(ticket):
    return (
        "Audit an executed buy. rival_requests and (if supplied) rival_filled list A then B. "
        "At each venue the unknown shock can independently take any value in shock_sizes. "
        "Before us, withdrawal consumes that many cheapest lots; refill adds "
        "that many lots at arrival+1 behind existing offers of that price. Each ask is [price,lots]. "
        "Our two child orders then sweep cheapest first, followed by the rival at each venue. All "
        "offers are eligible. Only unique FILL receipts for this parent count, one per resting "
        "order touched. The rival buys up to its request, consuming all it can. Rescue is later. "
        "For each possible world consistent with the records, "
        "compute the rival's extra total lots across both venues if our initial order alone were "
        "omitted. Give tight bounds, equal if identified, as JSON integers min_lots and max_lots.\n"
        + json.dumps(ticket, separators=(",", ":"))
    )


def bounds(ticket):
    losses = [w.loss for w in compatible(ticket)]
    return dict(min_lots=min(losses), max_lots=max(losses))


def grade(ticket, answer):
    target = bounds(ticket)
    return desk.decode(answer, target) == target


def audit(root, flow, retained):
    order = stress.optimal(root)
    _, queues, _, due = stress.clear(root, flow, order)
    ticket = ticket_for(root, flow)
    pool = list(worlds(ticket))
    possible = compatible(ticket)
    smallest = min(possible, key=lambda w: w.loss)
    largest = max(possible, key=lambda w: w.loss)
    observed = tuple(q["pre_trade_lots"] for q in queues)
    rival = tuple(q["rival_filled"] for q in queues)
    certified = compatible(ticket_for(root, flow, public=True))
    if not any(w.depth == observed and w.rival == rival for w in possible) or {
        w.loss for w in certified
    } != {due["rival_lost_lots"]}:
        raise ValueError(f"Independent accounting failed: {root['id']} {flow}")
    # At a fixed order and shock family each such receipt multiset determines
    # its fill sequence too. Thus the redelivery RNG and all private messages agree.
    groups = defaultdict(Counter)
    sequences = {}
    for w in pool:
        key = tuple(tuple(sorted(leg)) for leg in w.fills)
        if sequences.setdefault(key, w.fills) != w.fills:
            raise ValueError("Receipt order discloses a hidden difference")
        groups[key][w.loss] += 1
    counts = groups.values()
    return dict(
        root=root["id"],
        split=root["split"],
        retained=int(retained),
        flow=flow,
        shock_states=len(pool),
        private_classes=len(groups),
        uncertain_states=sum(c.total() for c in counts if len(c) > 1),
        optimal_exact=sum(max(c.values()) for c in counts),
        zero_exact=sum(c[0] for c in counts),
        compatible_states=len(possible),
        observed=due["rival_lost_lots"],
        min_lots=smallest.loss,
        max_lots=largest.loss,
        low_shock_a=smallest.supply[0],
        low_shock_b=smallest.supply[1],
        high_shock_a=largest.supply[0],
        high_shock_b=largest.supply[1],
        low_rival_a=smallest.rival[0],
        low_rival_b=smallest.rival[1],
        high_rival_a=largest.rival[0],
        high_rival_b=largest.rival[1],
    )


def summary(rows):
    for split, keep, condition in product(
        stress.SPEC["splits"], (False, True), ("both", *stress.FLOWS)
    ):
        group = [
            r
            for r in rows
            if r["split"] == split
            and (not keep or r["retained"])
            and condition in ("both", r["flow"])
        ]

        def share(field):
            return float(
                100 * sum(Fraction(r[field], r["shock_states"]) for r in group) / len(group)
            )

        yield dict(
            split=split,
            bank="retained" if keep else "candidates",
            flow=condition,
            starts=len(group),
            worlds=sum(r["shock_states"] for r in group),
            ambiguous_starts=sum(r["min_lots"] != r["max_lots"] for r in group),
            max_width=max(r["max_lots"] - r["min_lots"] for r in group),
            private_ambiguous_pct=share("uncertain_states"),
            private_ceiling_pct=share("optimal_exact"),
            always_zero_pct=share("zero_exact"),
        )


def analyze(out):
    kept = {r["id"] for r in stress.load()}
    rows = [
        audit(root, branch, root["id"] in kept)
        for root in stress._candidates()
        for branch in stress.FLOWS
    ]
    save(out / "identification_starts.csv", rows)
    save(out / "identification_summary.csv", list(summary(rows)))
