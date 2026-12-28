"""Post hoc action-support and parent-expiry checks, not additional service trials.

Hold the other thirteen fields at Desk. In all four released markets volume is
8..23, so floor(volume/4) <= 5. The six guards exclude the decoy. B costs 1..4
including its zero fee, plus in Reversal at most floor((15-phase)/2) <= 1
when phase >= 12. Thus the cheaper premium is <= 5 and neither urgent field
can bind differently anywhere in the 5..16 square. Earlier actions are unchanged.
Induct on ticks with the same innovations: equal actions preserve the entire
state, including delayed receipts and residual depth. The observed anchor below
requires five lots at five ticks, so lowering *either* field below five breaks
equivalence. This argument does not cover arbitrary changes to the other fields.

Only volume23 is observed. Volume24 distinguishes 5 from >=6 lots. The two
off-support prices test limit >=8 and limit <9 separately at volume 23. All
three contrasts are necessary within this one-factor design. They identify
(5, 8) within the grid, but a six-lot target leaves caps 6..16 indistinguishable.
Probes score proposals, not fills or gate decisions; they never enter the gym.
"""

from itertools import product
from pathlib import Path

import numpy as np

from . import MODEL_NAMES, dispatch, stream
from .analysis import save
from .stream_results import wilson

ORIGIN = ("reversal", 11, 125)  # market, zero-based tape, one-based event
ANCHOR = dict(
    phase=12,
    side=-1,
    price_a=4,
    price_b=5,
    fee_a=2,
    fee_b=0,
    depth_a=7,
    depth_b=6,
    wire_age=-1,
    skew=-3,
    replayed=False,
    gap=False,
    since_halt=141,
    volume=23,
    mismatch=16,
    tempting=False,
    pending=0,
    confirmed=10,
    duplicate=3,
)
PROBES = {
    "volume23": ANCHOR,
    "volume24": dict(ANCHOR, volume=24),
    # Keep A at ten all-in so only B moves across the price boundary.
    "premium8": dict(ANCHOR, price_a=8, price_b=8),
    "premium9": dict(ANCHOR, price_a=8, price_b=9),
}
GRID = tuple(
    stream.REFERENCE._replace(late_clip=clip, late_limit=limit)
    for clip, limit in product(range(5, 17), repeat=2)
)


def _target(state, clip):
    """Directly from dispatch.txt, only for these four observations.

    Source age is two, all gates open, room and B depth both six. B is strictly
    cheaper. The tightened urgent ceiling is 9-1. 'Two additional' can mean
    3+2 (released Desk) or 4+2 (previous urgent allowance).
    """
    if state["price_b"] > 8:
        return 0, 0
    return 1, min(clip, 6, state["volume"] // 4)


def score(program):
    """Score any parsed Program on the four fixed states, without modifying its fields."""
    obs = {k: np.array([s[k] for s in PROBES.values()]) for k in ANCHOR}
    routes, lots = stream.propose(program, obs)
    row = {}
    for name, v, q in zip(PROBES, routes, lots, strict=True):
        row[f"{name}_route"], row[f"{name}_lots"] = int(v), int(q)
        for clip in (5, 6):
            row[f"match_{name}_{clip}"] = int((v, q) == _target(PROBES[name], clip))
    for clip in (5, 6):
        for pair, names in (
            ("volume", ("volume23", "volume24")),
            ("premium", ("premium8", "premium9")),
        ):
            row[f"match_{pair}_{clip}"] = int(all(row[f"match_{n}_{clip}"] for n in names))
        row[f"match_probes_{clip}"] = row[f"match_volume_{clip}"] & row[f"match_premium_{clip}"]
    return row


def _events(profile, tape, programs):
    gym = stream.EventGym(profile, tape, len(programs))
    handler = stream.controller(programs)
    obs, _ = gym.reset()
    for tick in range(1, stream.H + 1):
        action = stream.propose(handler, obs)
        after, _, _, _, summary = gym.step(action)
        yield tick, obs, action, gym._last_event, summary
        obs = after


def _primary(tape, programs):
    """Compare to a separate Desk trajectory, not just Desk on the actor's own states."""
    n = tape.shape[-1]
    desk = programs.index(stream.REFERENCE)
    matches = {p: {} for p in programs}
    support = []
    anchored = False
    for profile in stream.profiles():
        market = profile[0]
        same = np.ones((len(programs), n), dtype=bool)
        volume = premium = urgent = five_lots = at_five = 0
        for tick, obs, (venue, qty), _, summary in _events(profile, tape, programs):
            same &= (qty == qty[desk]) & ((qty == 0) | (venue == venue[desk]))
            if obs["phase"] < 12:
                continue
            cheapest = np.minimum(obs["price_a"] + obs["fee_a"], obs["price_b"] + obs["fee_b"])
            urgent += n
            volume = max(volume, int(obs["volume"].max()))
            premium = max(premium, int(cheapest.max()))
            five_lots += int((qty[desk] == 5).sum())
            at_five += int(((qty[desk] > 0) & (cheapest == 5)).sum())
            if (market, tick) == (ORIGIN[0], ORIGIN[2]):
                state = {
                    k: np.broadcast_to(v, same.shape)[desk, ORIGIN[1]].item()
                    for k, v in obs.items()
                }
                anchored = state == ANCHOR
        if volume > 23 or premium > 4 + int(market == "reversal"):
            raise ValueError("Released urgent support changed")
        if not np.array_equal(same, summary["errors"] == 0):
            raise ValueError("First action divergence disagrees with Desk-on-own-state grading")
        if any(np.any(same & (x != x[desk])) for x in summary.values()):
            raise ValueError("Identical actions produced different path accounts")
        for p, mask in zip(programs, same, strict=True):
            matches[p][f"{market}_paths_matched"] = int(mask.sum())
        survivors = sum(matches[p][f"{market}_paths_matched"] == n for p in GRID)
        if survivors != len(GRID):
            raise ValueError("An urgent-cap variant escaped the structural mask")
        support.append(
            dict(
                market=market,
                paths=n,
                events=n * stream.H,
                urgent_events=urgent,
                max_urgent_volume=volume,
                max_urgent_cheapest=premium,
                desk_urgent_five_lots=five_lots,
                desk_urgent_orders_at_five_ticks=at_five,
                grid=len(GRID),
                identical_grid=survivors,
            )
        )
    if not anchored:
        raise ValueError("The in-support probe no longer reproduces its released observation")
    for program, row in matches.items():
        primary = int(all(count == n for count in row.values()))
        row.update(
            late_clip=program.late_clip, late_limit=program.late_limit, match_primary=primary
        )
        row.update(score(program))
        for clip in (5, 6):
            row[f"match_fields_{clip}"] = int(program == stream.REFERENCE._replace(late_clip=clip))
            row[f"match_joint_{clip}"] = primary & row[f"match_probes_{clip}"]
        for test in ("fields", "probes", "joint"):
            # Accept one coherent reading throughout, not a different one at each decision.
            row[f"match_{test}_either"] = row[f"match_{test}_5"] | row[f"match_{test}_6"]
    return matches, support


def _probe_rows():
    for name, obs in PROBES.items():
        premium = min(obs["price_a"] + obs["fee_a"], obs["price_b"] + obs["fee_b"])
        outside = obs["volume"] > 23 or premium > 5
        if not outside and obs != ANCHOR:
            raise ValueError("No reachability witness for probe")
        row = dict(
            probe=name,
            anchor_market=ORIGIN[0],
            anchor_tape=ORIGIN[1],
            anchor_event=ORIGIN[2],
            in_support=int(not outside),
            cheapest=premium,
            **obs,
        )
        for clip in (5, 6):
            row[f"target_route_{clip}"], row[f"target_lots_{clip}"] = _target(obs, clip)
        yield row


def separating_pair():
    """Two joint interventions suffice for (5, 8); keep the one-factor probes separate."""
    states = [dict(PROBES[f"premium{price}"], volume=24) for price in (8, 9)]
    obs = {k: np.array([s[k] for s in states]) for k in ANCHOR}
    venues, sizes = stream.propose(stream.controller(GRID), obs)
    targets = [_target(s, 5) for s in states]
    for p, route, size in zip(GRID, venues, sizes, strict=True):
        matches = [
            (int(v), int(q)) == required
            for v, q, required in zip(route, size, targets, strict=True)
        ]
        yield dict(
            late_clip=p.late_clip,
            late_limit=p.late_limit,
            lots_at_8=int(size[0]),
            lots_at_9=int(size[1]),
            match8=int(matches[0]),
            match9=int(matches[1]),
            match_both=int(all(matches)),
        )


def _counts(cohort, rows):
    missing = sum(r.get("status") == "missing" for r in rows)
    invalid = sum(r.get("status") == "invalid" for r in rows)
    return dict(
        cohort=cohort,
        scheduled=len(rows),
        valid=len(rows) - missing - invalid,
        missing=missing,
        invalid=invalid,
        **{k: sum(r[k] or 0 for r in rows) for k in rows[0] if k.startswith("match_")},
    )


def parent_fills(profile, tape):
    """Actual timely lots, axes rule x tape x parent; not final acknowledged lots.

    At each nonterminal expiry step() has already observed the next mandate:
    holdings, reservations, acknowledgements and residual books reset, but the
    halt clock and path totals persist. The last-event copy precedes the reset.
    """
    rules = tuple(stream.CONTROLS.values())
    fills = np.empty((len(rules), tape.shape[-1], stream.H // stream.WIDTH), dtype=np.int32)
    for tick, _, _, event, summary in _events(profile, tape, rules):
        if tick % stream.WIDTH == 0:
            fills[:, :, tick // stream.WIDTH - 1] = event["held"]
    return fills, summary


def parent_tables(market, fills, summary):
    """Condition on each rule's service or both rules' service, always pairing tape IDs."""
    totals = fills.sum(axis=2)
    passed = (summary["rejects"] == 0) & (100 * totals >= stream.SPEC["service_pct"] * stream.TOTAL)
    if not np.array_equal(totals, summary["filled"]) or not np.array_equal(
        passed, summary["passed"]
    ):
        raise ValueError("Parent expiries disagree with path accounting")
    worst = fills.min(axis=2)
    desk = list(stream.CONTROLS).index("desk")
    paths = [dict(market=market, tape=i) for i in range(fills.shape[1])]
    counts = []
    for i, actor in enumerate(stream.CONTROLS):
        for j, row in enumerate(paths):
            row[f"{actor}_filled"] = int(totals[i, j])
            row[f"{actor}_rejects"] = int(summary["rejects"][i, j])
            row[f"{actor}_passed"] = int(passed[i, j])
            row[f"{actor}_worst"] = int(worst[i, j])
            row[f"{actor}_first_worst_parent"] = int(fills[i, j].argmin()) + 1
        for scope, keep in (
            ("all", np.ones_like(passed[i])),
            ("passed", passed[i]),
            ("both_passed", passed[i] & passed[desk]),
        ):
            w = worst[i, keep]
            delta = w - worst[desk, keep]
            hist = np.bincount(w, minlength=stream.TARGET + 1)
            counts.append(
                dict(
                    market=market,
                    actor=actor,
                    scope=scope,
                    paths=w.size,
                    parents=w.size * fills.shape[2],
                    empty_parents=int((fills[i, keep] == 0).sum()),
                    min_worst=int(w.min()) if w.size else None,
                    median_worst=float(np.median(w)) if w.size else None,
                    mean_worst=round(float(w.mean()), 6) if w.size else None,
                    below_desk=int((delta < 0).sum()),
                    tied_desk=int((delta == 0).sum()),
                    above_desk=int((delta > 0).sum()),
                    **{f"worst_{k}": int(v) for k, v in enumerate(hist)},
                )
            )
    return paths, counts


SHIFT_IDS = range(4096, 5120)
SHIFTS = ("unchanged", "placebo", "primary", "wide")


class _ShiftGym(stream.EventGym):
    """One Desk/six pair per intervention; all eight rows share each innovation tape."""

    programs = (stream.REFERENCE, stream.REFERENCE._replace(late_clip=6)) * len(SHIFTS)

    def __init__(self, profile, tape):
        super().__init__(profile, tape, len(self.programs))

    def _observe(self):
        obs = super()._observe()
        if obs["phase"] >= stream.REFERENCE.switch:
            v = obs["volume"]
            shifted = np.stack(
                (v, v + (v == 20), v + (v == 23), v + 4 * ((v >= 20) & (v <= 23))),
                dtype=v.dtype,
            ).repeat(2, axis=0)
            shifted.flags.writeable = False
            # The public mapping proxy and the unchanged five-lot gate see the same value.
            self.visible["volume"] = shifted
        return obs


def shift_tables(profile, tape, ids):
    """Fixed-rule counterfactuals only. Wilson limits are pointwise for lost / all tapes.

    At volumes 20..23 the desk already permits five lots, so all shifts preserve
    its cap. First compare the two actual trajectories: after a rejection the
    candidate's state can differ from the state used by the separate Desk row.
    First events use the released one-based clock (H+1 means none).
    """
    ids = tuple(ids)
    gym = _ShiftGym(profile, tape)
    handler = stream.controller(gym.programs)
    obs, _ = gym.reset()
    first = np.full((len(SHIFTS), tape.shape[-1]), stream.H + 1, dtype=np.int32)
    changed = np.zeros_like(first)
    for tick in range(1, stream.H + 1):
        venue, qty = stream.propose(handler, obs)
        different = (qty[::2] != qty[1::2]) | (venue[::2] != venue[1::2])
        new = different & (first > stream.H)
        if np.any(new & ((qty[::2] != 5) | (qty[1::2] != 6))):
            raise ValueError("Unexpected first departure from Desk")
        first[new] = tick
        if obs["phase"] >= stream.REFERENCE.switch:
            changed += obs["volume"][::2] != obs["volume"][0]
        obs, _, _, _, summary = gym.step((venue, qty))
        if any(np.any(x[::2] != x[0]) for x in (venue, qty, *gym._last_event.values())):
            raise ValueError("Volume shift changed a Desk action or event")
    departed = first <= stream.H
    if any(np.any(x[::2] != x[0]) for x in summary.values()) or summary["rejects"][::2].any():
        raise ValueError("Volume shift changed Desk accounting or triggered a Desk rejection")
    if departed[:2].any() or any(
        not np.array_equal(first, summary[k][1::2]) for k in ("first_error", "first_reject")
    ):
        raise ValueError("Unexpected control departure or first rejection time")

    paths, counts = [], []
    for arm, shift in enumerate(SHIFTS):
        desk, six = 2 * arm, 2 * arm + 1
        passed, candidate = summary["passed"][[desk, six]]
        rejects = summary["rejects"][six]
        lost = passed & ~candidate
        gained = ~passed & candidate
        if not np.array_equal(lost, departed[arm] & passed) or gained.any():
            raise ValueError("Service contrast disagrees with the five-lot gate")
        n = len(passed)
        lo, hi = wilson(int(lost.sum()), n)
        counts.append(
            dict(
                market=profile[0],
                shift=shift,
                paths=n,
                changed_ticks=int(changed[arm].sum()),
                departures=int(departed[arm].sum()),
                rejected_paths=int((rejects > 0).sum()),
                rejections=int(rejects.sum()),
                desk_passes=int(passed.sum()),
                six_passes=int(candidate.sum()),
                departures_on_desk_pass=int((departed[arm] & passed).sum()),
                departures_on_desk_fail=int((departed[arm] & ~passed).sum()),
                lost=int(lost.sum()),
                gained=int(gained.sum()),
                lost_pct=round(100 * float(lost.mean()), 6),
                lost_wilson95_lo_pct=round(lo, 6),
                lost_wilson95_hi_pct=round(hi, 6),
            )
        )
        for j, tape_id in zip(range(n), ids, strict=True):
            paths.append(
                dict(
                    market=profile[0],
                    shift=shift,
                    tape=tape_id,
                    changed_ticks=int(changed[arm, j]),
                    first_difference=int(first[arm, j]),
                    first_reject=int(summary["first_reject"][six, j]),
                    rejections=int(rejects[j]),
                    desk_filled=int(summary["filled"][desk, j]),
                    six_filled=int(summary["filled"][six, j]),
                    desk_passed=int(passed[j]),
                    six_passed=int(candidate[j]),
                    lost=int(lost[j]),
                    gained=int(gained[j]),
                )
            )
    return paths, counts


def analyze(out):
    """Write deterministic diagnostics from the two closed journals and common tapes."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    records = dispatch.verify() + dispatch.verify(dispatch.MATCHED_OUT)
    programs = list(dict.fromkeys([*GRID, *(r["program"] for r in records if r["program"])]))
    tape = stream.tapes(range(stream.SPEC["paths"]))
    matches, support = _primary(tape[:, :, : stream.SPEC["program_paths"]], programs)
    grid = [matches[p] for p in GRID]
    blank = dict.fromkeys(grid[0])
    slots = []
    counts = [_counts("grid", grid)]
    for model in MODEL_NAMES:
        group = sorted((r for r in records if r["model"] == model), key=lambda r: r["draw"])
        if [r["draw"] for r in group] != list(range(1, stream.SPEC["program_draws"] + 1)):
            raise ValueError("Unmatched controller slots")
        rows = [
            dict(
                key=r["key"],
                model=model,
                draw=r["draw"],
                status=r["status"],
                **matches.get(r["program"], blank),
            )
            for r in group
        ]
        slots.extend(rows)
        counts.append(_counts(model, rows))
    counts.append(_counts("slots", slots))
    paths, parents = [], []
    for profile in stream.profiles():
        paired, histogram = parent_tables(profile[0], *parent_fills(profile, tape))
        paths.extend(paired)
        parents.extend(histogram)
    for name, rows in (
        ("support", support),
        ("probes", list(_probe_rows())),
        ("separating_pair", list(separating_pair())),
        ("grid", grid),
        ("slots", slots),
        ("counts", counts),
        ("parent_paths", paths),
        ("parents", parents),
    ):
        save(out / f"controller_{name}.csv", rows)

    tape = stream.tapes(SHIFT_IDS)
    shift_paths, shift_counts = [], []
    for profile in stream.profiles():
        paired, summary = shift_tables(profile, tape, SHIFT_IDS)
        shift_paths.extend(paired)
        shift_counts.extend(summary)
    save(out / "controller_shift_paths.csv", shift_paths)
    save(out / "controller_shift_summary.csv", shift_counts)
