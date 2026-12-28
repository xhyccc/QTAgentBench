"""Test paired private and shared service decisions for frozen, executable proposals."""

import json
from collections import Counter

import numpy as np

from . import MODEL_NAMES, dispatch, ledger, stream
from .analysis import save
from .datasets import DATA
from .stream_results import wilson

SPEC = json.loads((DATA / "response_design.json").read_text())
IDS = range(*SPEC["tapes"])


def clean_lots(cell):
    return np.where(cell["rejects"] > 0, 0, cell["filled"])


def switches(preview, shared, threshold):
    a, b = preview >= threshold, shared >= threshold
    return Counter(
        both=int((a & b).sum()),
        preview_only=int((a & ~b).sum()),
        shared_only=int((~a & b).sum()),
        neither=int((~a & ~b).sum()),
    )


def proposals():
    draws = dispatch.verify() + dispatch.verify(dispatch.MATCHED_OUT)
    programs = {"desk": stream.REFERENCE}
    roster = {"desk": Counter(desk=1), **{model: Counter() for model in MODEL_NAMES}}
    for row in draws:
        p = row["program"]
        if p is None:
            if row["status"] != "missing":
                raise ValueError("Invalid programs need separate rejection accounting")
            name = "missing"
        else:
            changes = [
                f"{k}={v}" for k, v in p._asdict().items() if v != getattr(stream.REFERENCE, k)
            ]
            name = ";".join(changes) or "desk"
            programs[name] = p
        roster[row["model"]][name] += 1
    if any(roster[m].total() != stream.SPEC["program_draws"] for m in MODEL_NAMES):
        raise ValueError("Incomplete service roster")
    return programs, roster


def summarize(market, model, counts, pairs, threshold):
    n = len(next(iter(pairs.values()))[0])
    unknown = n * counts["missing"]
    outcomes = Counter()
    # For every integer target t, one pass at t means at least t gate-clean
    # lots. Count the threshold crossings without treating thresholds as trials.
    down = up = 0
    for program, (preview, shared) in pairs.items():
        weight = counts[program]
        for k, v in switches(preview, shared, threshold).items():
            outcomes[k] += weight * v
        down += weight * int(np.maximum(preview - shared, 0).sum())
        up += weight * int(np.maximum(shared - preview, 0).sum())
    total = counts.total() * n
    if outcomes.total() + unknown != total:
        raise ValueError("Unmatched proposal/path pairs")
    diff = outcomes["shared_only"] - outcomes["preview_only"]
    lo, hi = wilson(outcomes["preview_only"], n) if model == "desk" else (None, None)
    return dict(
        market=market,
        model=model,
        threshold=threshold,
        paths=n,
        slots=counts.total(),
        distinct=len(set(counts) - {"missing"}),
        total=total,
        unknown=unknown,
        **outcomes,
        preview_only_lo=100 * outcomes["preview_only"] / total,
        preview_only_hi=100 * (outcomes["preview_only"] + unknown) / total,
        shared_minus_preview_lo=100 * (diff - unknown) / total,
        shared_minus_preview_hi=100 * (diff + unknown) / total,
        desk_lo95=lo,
        desk_hi95=hi,
        mean_lost_thresholds=down / (total - unknown),
        mean_gained_thresholds=up / (total - unknown),
    )


def analyze(out):
    programs, roster = proposals()
    innovations = stream.tapes(IDS)
    paths, summaries = [], []
    for profile in stream.profiles():
        market = profile[0]
        cells = ledger.paired(profile, innovations, programs)
        pairs = {}
        for program in programs:
            p, s = (cells[w, program] for w in ledger.WORLDS)
            pairs[program] = clean_lots(p), clean_lots(s)
            for i, tape in enumerate(IDS):
                paths.append(
                    dict(
                        market=market,
                        tape=tape,
                        program=program,
                        **{
                            f"{w}_{k}": int(c[k][i])
                            for w, c in zip(ledger.WORLDS, (p, s))
                            for k in ("filled", "rejects", "displaced")
                        },
                    )
                )
        for pct in sorted({stream.SPEC["service_pct"], *stream.SPEC["service_sensitivity"]}):
            threshold = (stream.TOTAL * pct + 99) // 100
            for model, counts in roster.items():
                summaries.append(summarize(market, model, counts, pairs, threshold))
    save(out / "response_paths.csv", paths)
    save(out / "response_summary.csv", summaries)
