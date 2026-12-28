"""Offline finite sensitivity plan (post hoc; no model, gate or service endpoint).

Vary one Desk field at a time over dispatch-admitted integers; exclude Desk and
duplicates. Compare proposed holds or (venue, positive lots) at every Desk tick
in the four released regimes. Count discordant states and paths, not independent
ticks. Construct a minimum cover of the detectable one-field changes on IDs
0..15. Also score two joint off-support probes, and check all two-field changes
without selecting states on those scores. IDs 6144..7167 are disjoint from the
primary set and reused across regimes. Desk is a negative control.
"""

import json
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

import numpy as np

from . import controller_audit as audit, dispatch, stream
from .analysis import save

PRIMARY = range(16)
HOLDOUT = range(6144, 7168)
ONE_FACTOR = ("volume24", "premium8", "premium9")
JOINT = {
    "joint8": dict(audit.PROBES["premium8"], volume=24),
    "joint9": dict(audit.PROBES["premium9"], volume=24),
}
WITNESSES = (
    *(("guards", 63 - (1 << i)) for i in range(6)),
    ("sequence", 0),
    ("age", 3),
    ("wait", 1),
)


def deviations():
    """Probe the decoder independently per field; 63 is its largest integer bound."""
    ref = stream.REFERENCE
    programs = {}
    for field in ref._fields:
        for value in range(-1, 65):
            candidate = ref._replace(**{field: value})
            parsed = dispatch.decode(json.dumps(candidate._asdict()))
            if parsed is not None:
                if parsed != candidate:
                    raise ValueError("Decoder changed a proposed program")
                if parsed != ref:
                    programs[parsed] = (field, value)
    return programs


def design_mask(field, value):
    """Sufficient analytic identities to Desk, only for the one-field family.

    From _Market._observe, volume=8+z%16, hence floor(volume/4)<=5. All
    mismatches are one-hot and Desk's six guards exclude the lure. B costs
    1..4 including fees plus only Reversal's min(phase,15-phase)//2, at most
    one in phases 12..15. Thus a late limit >=5 never binds. Neither result
    relies on a sample maximum or claims equality outside this design.
    """
    if field == "late_clip" and value > 5:
        return "participation"
    if field == "late_limit" and value >= 5 and value != stream.REFERENCE.late_limit:
        return "urgent_price"
    return ""


def _different(action, desk):
    venue, lots = action
    ref_venue, ref_lots = desk
    return (lots != ref_lots) | ((lots > 0) & (venue != ref_venue))


def _state(obs, column):
    return {k: np.broadcast_to(v, obs["pending"].shape)[0, column].item() for k, v in obs.items()}


def _trace(profile, tape, programs, primary=None):
    """Exact first divergence on each tape, *not* later own-trajectory errors.

    Before the first differing proposal, deterministic step() has the same
    innovations and actions (a hold has no routing effect), hence identical
    state, including receipts and residual depth. Both comparisons therefore
    find the same first event or neither. Subsequent counts use Desk states.
    """
    n = tape.shape[-1]
    handler = stream.controller([*programs, stream.REFERENCE])
    first = np.full((len(programs), n), stream.H + 1, dtype=np.int32)
    counts = np.zeros(len(programs), dtype=np.int64)
    for tick, obs, desk, _, summary in audit._events(profile, tape, [stream.REFERENCE]):
        if (
            obs["volume"].min() < 8
            or obs["volume"].max() > 23
            or not np.isin(obs["mismatch"], (1, 2, 4, 8, 16, 32)).all()
            or (obs["phase"] >= 12 and (obs["price_b"] + obs["fee_b"]).max() > 5)
        ):
            raise ValueError("Released support changed")
        different = _different(stream.propose(handler, obs), desk)
        if different[-1].any():
            raise ValueError("Desk negative control diverged")
        hits = different[:-1]
        counts += hits.sum(axis=1)
        first[hits & (first > stream.H)] = tick
        if primary is not None:
            if (profile[0], tick) == (audit.ORIGIN[0], audit.ORIGIN[2]):
                if _state(obs, audit.ORIGIN[1]) != audit.ANCHOR:
                    raise ValueError("Primary probe anchor no longer reproduced")
            primary.append((profile[0], tick, obs, hits.T))
    if summary["rejects"].any() or summary["errors"].any():
        raise ValueError("Desk failed its own gate or action check")
    return counts, first


def _bank(name, ids, programs, markets, primary=None):
    tape = stream.tapes(ids)
    counts = np.zeros(len(programs), dtype=np.int64)
    paths = np.zeros_like(counts)
    for profile in stream.profiles():
        mismatches, first = _trace(profile, tape, programs, primary)
        detected = (first <= stream.H).sum(axis=1)
        counts += mismatches
        paths += detected
        for i, (field, value) in enumerate(programs.values()):
            j = first[i].argmin()
            markets.append(
                dict(
                    bank=name,
                    market=profile[0],
                    first_id=ids[0],
                    last_id=ids[-1],
                    field=field,
                    value=value,
                    paths=len(ids),
                    states=len(ids) * stream.H,
                    discordant_paths=detected[i],
                    discordant_states=mismatches[i],
                    earliest_event=first[i, j] if detected[i] else None,
                    witness_tape=ids[j] if detected[i] else None,
                )
            )
    return counts, paths


def _score(programs, states):
    obs = {key: np.array([s[key] for s in states]) for key in audit.ANCHOR}
    desk = stream.propose(stream.REFERENCE, obs)
    hits = _different(stream.propose(stream.controller(list(programs)), obs), desk)
    for state, v, q in zip(states, *desk, strict=True):
        state.update(desk_venue=int(v) if q else None, desk_lots=int(q))
    return hits


def _cover(hits, required):
    """Pick one state per disjoint detection set, dropping dominated choices."""
    choices = []
    for flag in required.T:
        indices = np.flatnonzero(flag)
        keep = []
        for i in indices[np.argsort(-hits[indices].sum(axis=1), kind="stable")]:
            if not keep or not (hits[keep] >= hits[i]).all(axis=1).any():
                keep.append(i)
        choices.append(keep)
    choices.sort(key=len)
    possible = np.zeros((len(choices) + 1, hits.shape[1]), dtype=bool)
    for j in reversed(range(len(choices))):
        possible[j] = possible[j + 1] | hits[choices[j]].any(axis=0)

    def search(j, missing):
        if (missing & ~possible[j]).any():
            return None
        if j == len(choices):
            return []
        for i in sorted(choices[j], key=lambda i: -np.count_nonzero(hits[i] & missing)):
            rest = search(j + 1, missing & ~hits[i])
            if rest is not None:
                return [i, *rest]
        return None

    solution = search(0, hits.any(axis=0))
    if solution is None:
        raise ValueError("Disjoint lower bound not attained")
    return solution


def _certificate(programs, primary):
    """A lower bound and matching cover for the released state menu, not arbitrary inputs."""
    hits = np.concatenate([h for _, _, _, h in primary])
    changes = list(programs.values())
    columns = [changes.index(v) for v in (*WITNESSES, ("late_limit", 7), ("late_limit", 9))]
    probes = _score(programs, [dict(s) for s in JOINT.values()]).T
    lower = np.vstack((hits[:, columns], probes[:, columns]))
    if not lower.any(axis=0).all() or (lower.sum(axis=1) > 1).any():
        raise ValueError("Lower-bound witnesses are not separately detectable")
    required = hits[:, columns[:-2]]
    remaining = hits.any(axis=0)
    states = []
    for i in _cover(hits, required):
        event, column = divmod(i, len(PRIMARY))
        market, tick, obs, _ = primary[event]
        field, value = WITNESSES[required[i].argmax()]
        states.append(
            dict(
                rank=len(states) + 1,
                witness_field=field,
                witness_value=value,
                new_detections=int(np.count_nonzero(hits[i] & remaining)),
                market=market,
                event=tick,
                tape=PRIMARY[column],
                **_state(obs, column),
            )
        )
        remaining &= ~hits[i]
    selected = _score(programs, states)
    if not (selected.any(axis=1) | probes.any(axis=0)).all():
        raise ValueError("Augmented certificate missed a one-field change")
    return states, np.where(selected.any(axis=1), selected.argmax(axis=1) + 1, 0)


def _probes(programs):
    states = [
        dict(
            probe=name,
            design="observed" if name == "volume23" else "joint" if name in JOINT else "one_factor",
            off_support=int(name != "volume23"),
            **state,
        )
        for name, state in {**audit.PROBES, **JOINT}.items()
    ]
    hits = _score(programs, states)
    for state, detected in zip(states, hits.T, strict=True):
        state["detections"] = detected.sum()
        expected = audit._target(state, stream.REFERENCE.late_clip)
        if (state["desk_venue"] or 0, state["desk_lots"]) != expected:
            raise ValueError("Probe disagrees with released target")
    return states, {s["probe"]: h for s, h in zip(states, hits.T, strict=True)}


def _fields(variants):
    for field in (*stream.Program._fields, "all"):
        rows = [v for v in variants if field == "all" or v["field"] == field]

        def detected(column):
            return {i for i, v in enumerate(rows) if v[column]}

        primary = detected("primary_discordant_paths")
        holdout = detected("holdout_discordant_paths")
        masked = detected("design_mask")
        single = detected("one_factor")
        joint = detected("joint")
        yield dict(
            field=field,
            deviations=len(rows),
            design_masked=len(masked),
            primary=len(primary),
            certificate=len(detected("certificate_rank")),
            holdout=len(holdout),
            holdout_only=len(holdout - primary),
            primary_only=len(primary - holdout),
            unexplained_misses=len(rows) - len(primary | holdout | masked),
            one_factor=len(single),
            joint=len(joint),
            primary_plus_one_factor=len(primary | single),
            primary_plus_joint=len(primary | joint),
        )


def _double_changes(programs):
    """Out-of-family stress: vary exactly two distinct fields, respecting decoder ranges."""
    for (field, a), (other, b) in combinations(programs.values(), 2):
        if field != other:
            yield stream.REFERENCE._replace(**{field: a, other: b})


def _paired_coverage(programs, primary, certificate):
    """Freeze the one-field certificate; check every two-field change without refitting.

    The certificate is a subset of primary, so evaluate remaining programs on
    the full bank only if the certificate missed them. Use disjoint paths
    to check remaining misses, not to select states or estimate prevalence.
    """
    variants = list(_double_changes(programs))
    hits = _score(variants, [dict(s) for s in certificate]).any(axis=1)
    joint = _score(variants, [dict(s) for s in JOINT.values()]).any(axis=1)
    if not (hits | joint).all():
        raise ValueError("Augmented certificate missed a two-field change")
    missed = np.flatnonzero(~hits)
    primary_hit = hits.copy()
    handler = stream.controller([variants[i] for i in missed])
    for _, _, obs, _ in primary:
        desk = stream.propose(stream.REFERENCE, obs)
        primary_hit[missed] |= _different(stream.propose(handler, obs), desk).any(axis=1)
    residual = np.flatnonzero(~primary_hit)
    found = np.zeros(len(variants), dtype=bool)
    tape = stream.tapes(HOLDOUT)
    for profile in stream.profiles():
        remaining = residual[~found[residual]]
        if not len(remaining):
            break
        counts, _ = _trace(profile, tape, [variants[i] for i in remaining])
        found[remaining] = counts > 0
    rows = []
    for i, program in enumerate(variants):
        (f, a), (g, b) = [
            (k, v) for k, v in program._asdict().items() if v != getattr(stream.REFERENCE, k)
        ]
        rows.append(
            dict(
                field1=f,
                value1=a,
                field2=g,
                value2=b,
                certificate=int(hits[i]),
                primary=int(primary_hit[i]),
                joint=int(joint[i]),
                holdout_if_primary_missed=None if primary_hit[i] else int(found[i]),
            )
        )
    return rows


def _random_coverage(counts, states, certificate):
    for k in range(1, len(certificate) + 1):
        total = comb(states, k)
        yield dict(
            k=k,
            targeted=sum(int(s["new_detections"]) for s in certificate[:k]),
            random_expected=sum(total - comb(states - int(n), k) for n in counts) / total,
        )


def _consistent(states, domains):
    """Solve the decoder product exactly. Positive actions constrain three disjoint blocks."""
    blocks = (
        ("clock", "sequence", "age", "wait"),
        ("guards", "fees", "tie_b"),
        ("unique", "reserve", "clip", "late_clip", "switch", "divisor"),
    )
    if set(domains) != {"limit", "late_limit"}.union(*blocks):
        raise ValueError("Unaccounted controller field")
    observations = [{k: np.asarray(s[k]) for k in audit.ANCHOR} for s in states]
    targets = [(o, stream.propose(stream.REFERENCE, o)) for o in observations]
    possible = []
    for fields in blocks:
        values = np.ix_(*(domains[k] for k in fields))
        # At a positive target, readiness, the chosen venue and size at that
        # venue are each necessary. Temporarily relax both price ceilings.
        candidate = stream.REFERENCE._replace(
            **dict(zip(fields, values, strict=True)), limit=16, late_limit=16
        )
        keep = np.ones(tuple(len(domains[k]) for k in fields), dtype=bool)
        for obs, target in targets:
            if target[1] > 0:
                keep &= ~_different(stream.propose(candidate, obs), target)
        possible.append(
            [
                {k: domains[k][i] for k, i in zip(fields, indices, strict=True)}
                for indices in zip(*np.nonzero(keep), strict=True)
            ]
        )

    partial = [stream.REFERENCE._replace(**t, **r, **s) for t, r, s in product(*possible)]
    # Each state reads just one ceiling. Intersect the two domains separately,
    # now imposing every hold as well as every positive order.
    handler = stream.controller(partial)
    feasible = {}
    for field in ("limit", "late_limit"):
        ceilings = np.asarray(domains[field])[None, :]
        active = handler._replace(**{field: ceilings})
        matches = np.ones((len(partial), ceilings.size), dtype=bool)
        for obs, target in targets:
            urgent = obs["phase"] >= active.switch
            applies = urgent if field == "late_limit" else ~urgent
            matches &= ~(applies & _different(stream.propose(active, obs), target))
        feasible[field] = matches
    solutions = []
    for i, program in enumerate(partial):
        early, late = (np.asarray(domains[k])[feasible[k][i]] for k in ("limit", "late_limit"))
        solutions.extend(
            program._replace(limit=int(regular), late_limit=int(urgent))
            for regular, urgent in product(early, late)
        )
    return solutions, list(map(len, possible))


def _full_domain(programs, primary, certificate):
    domains = {k: [v] for k, v in stream.REFERENCE._asdict().items()}
    for field, value in programs.values():
        domains[field].append(value)
    size = prod(map(len, domains.values()))
    rows = []
    survivors, counts = _consistent(certificate, domains)
    probes = [dict(s) for s in JOINT.values()]
    on_path = np.ones(len(survivors), dtype=bool)
    for _, _, obs, _ in primary:
        remaining = np.flatnonzero(on_path)
        handler = stream.controller([survivors[i] for i in remaining])
        on_path[remaining] &= ~_different(
            stream.propose(handler, obs), stream.propose(stream.REFERENCE, obs)
        ).any(axis=1)
    augmented = ~_score(survivors, probes).any(axis=1)
    if {p for i, p in enumerate(survivors) if on_path[i]} != set(audit.GRID):
        raise ValueError("Primary paths do not isolate the predicted family")
    if [p for i, p in enumerate(survivors) if augmented[i]] != [stream.REFERENCE]:
        raise ValueError("The augmented checks do not identify Desk")
    for i, p in enumerate(survivors):
        rows.append(dict(**p._asdict(), primary=int(on_path[i]), augmented=int(augmented[i])))
    totals = dict(
        settings=size,
        timing=counts[0],
        routing=counts[1],
        sizing=counts[2],
        nine=len(survivors),
        primary=int(on_path.sum()),
        eleven=int(augmented.sum()),
    )
    return rows, [totals]


def analyze(out: Path):
    """Save counts of differing proposals, with rank zero for a primary miss."""
    if (
        set(stream.SPEC["market"]) != {"vacuum", "halt", "reversal", "race"}
        or stream.SPEC["program_paths"] != len(PRIMARY)
        or stream.WIDTH != 16
        or stream.H != 512
        or stream.REFERENCE != stream.Program(63, 1, 1, 2, 1, 1, 2, 3, 5, 12, 4, 5, 8, 1, 1)
    ):
        raise ValueError("Released design or reference changed")
    programs = deviations()
    primary, markets = [], []
    counts, paths = _bank("primary", PRIMARY, programs, markets, primary)
    certificate, ranks = _certificate(programs, primary)
    if not np.array_equal(ranks > 0, paths > 0):
        raise ValueError("Certificate does not reproduce full primary detection")
    doubles = _paired_coverage(programs, primary, certificate)
    survivors, domain = _full_domain(programs, primary, certificate)
    comparison = list(_random_coverage(counts, len(primary) * len(PRIMARY), certificate))
    del primary
    extra_counts, extra_paths = _bank("holdout", HOLDOUT, programs, markets)
    probes, detected = _probes(programs)
    variants = []
    for i, (field, value) in enumerate(programs.values()):
        mask = design_mask(field, value)
        hits = {name: int(flags[i]) for name, flags in detected.items()}
        if mask and (counts[i] or extra_counts[i]):
            raise ValueError("Unexpected divergence inside a structural mask")
        if hits["volume23"] and not paths[i]:
            raise ValueError("Observed anchor disagrees with primary detection")
        variants.append(
            dict(
                field=field,
                reference=getattr(stream.REFERENCE, field),
                value=value,
                design_mask=mask,
                primary_discordant_states=counts[i],
                primary_discordant_paths=paths[i],
                certificate_rank=ranks[i],
                holdout_discordant_states=extra_counts[i],
                holdout_discordant_paths=extra_paths[i],
                **hits,
                one_factor=int(any(hits[name] for name in ONE_FACTOR)),
                joint=int(any(hits[name] for name in JOINT)),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("variants", variants),
        ("fields", list(_fields(variants))),
        ("markets", markets),
        ("certificate", certificate),
        ("double", doubles),
        ("survivors", survivors),
        ("domain", domain),
        ("comparison", comparison),
        ("probes", probes),
    ):
        save(out / f"policy_support_{name}.csv", rows)
