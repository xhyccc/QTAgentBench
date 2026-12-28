"""Three-arm (m=0, m=1_text, m=1_ledger) factorial inference across the four frontier services."""

from collections import defaultdict
from itertools import product
from statistics import mean

from . import MODEL_NAMES, factorial, factorial_ablation, factorial_results
from .analysis import save

ARMS = ("m0", "m1_text", "m1_ledger")


def _extract_episode_row(ep, arm: str, responsive: int, model: str, key: str, rec):
    base = {
        "key": key,
        "episode_id": ep.episode_id,
        "year": ep.year,
        "pair_idx": ep.pair_idx,
        "side": ep.side,
        "resilient": ep.resilient,
        "standard": ep.standard,
        "fragile": ep.fragile,
        "arm": arm,
        "responsive": responsive,
        "model": model,
    }
    if rec is None:
        return {
            **base,
            "complete": 0,
            "shortfall_ticks": None,
            "shortfall_bp": None,
            "fill_pct": None,
            "displaced_lots": None,
            "rejects": None,
            "resilient_fill_share": None,
            "widened_steps": None,
            "step1_lots": None,
            "step1_agg_mean": None,
            "step1_venues_used": None,
            "telescoped_r1_shortfall_ticks": None,
        }
    s = rec["summary"]
    trace = rec["trace"]
    tot_f = s["filled_lots"]
    res_f = sum(step["fills"][ep.resilient] for step in trace)
    widened_steps = sum(
        1 for step in trace if any(w > 0 for w in step["widen_before"].values())
    )
    st1 = trace[0]
    if st1["status"] == "ACCEPTED":
        sub1 = st1["submitted"]
        s1_lots = sum(q for q, _ in sub1.values())
        used = [(q, a) for q, a in sub1.values() if q > 0]
        s1_venues = len(used)
        s1_agg = sum(q * a for q, a in used) / s1_lots if s1_lots > 0 else 0.0
    else:
        s1_lots = 0
        s1_venues = 0
        s1_agg = 0.0
    tele_is = None
    if responsive == 0:
        tele_is = factorial_results.replay_actions_in_responsive(ep, rec["calls"])[
            "shortfall_ticks"
        ]
    return {
        **base,
        "complete": 1,
        "shortfall_ticks": s["shortfall_ticks"],
        "shortfall_bp": s["shortfall_bp"],
        "fill_pct": s["fill_pct"],
        "displaced_lots": s["displaced_lots"],
        "rejects": s["rejects"],
        "resilient_fill_share": (100.0 * res_f / tot_f) if tot_f > 0 else 0.0,
        "widened_steps": widened_steps,
        "step1_lots": s1_lots,
        "step1_agg_mean": s1_agg,
        "step1_venues_used": s1_venues,
        "telescoped_r1_shortfall_ticks": tele_is,
    }


def collect_three_arm_rows(
    *,
    frontier_base=factorial.OUT,
    frontier_ledger=factorial_ablation.OUT,
) -> list[dict]:
    rows = []
    jobs_base, rep_base = factorial.read(frontier_base)
    for key, (ep, memory, responsive, model, _) in jobs_base.items():
        arm = "m1_text" if memory else "m0"
        rows.append(_extract_episode_row(ep, arm, responsive, model, key, rep_base[key]))
    jobs_led, rep_led = factorial_ablation.read(frontier_ledger)
    for key, (ep, responsive, model) in jobs_led.items():
        rows.append(_extract_episode_row(ep, "m1_ledger", responsive, model, key, rep_led[key]))
    return rows


def three_arm_cells(rows: list[dict]) -> list[dict]:
    frontier_models = list(MODEL_NAMES)
    pools: list[tuple[str, list[str]]] = [
        *[(m, [m]) for m in frontier_models],
        ("complete3", list(factorial_results.COMPLETE3)),
        ("all_frontier", frontier_models),
    ]
    out = []
    for label, members in pools:
        for arm, responsive in product(ARMS, (0, 1)):
            sub = [
                r
                for r in rows
                if r["model"] in members and r["arm"] == arm and r["responsive"] == responsive
            ]
            ok = [r for r in sub if r["complete"] == 1]
            out.append(
                {
                    "model": label,
                    "arm": arm,
                    "responsive": responsive,
                    "scheduled": len(sub),
                    "complete": len(ok),
                    "missing": len(sub) - len(ok),
                    "shortfall_ticks": mean(r["shortfall_ticks"] for r in ok) if ok else None,
                    "shortfall_bp": mean(r["shortfall_bp"] for r in ok) if ok else None,
                    "fill_pct": mean(r["fill_pct"] for r in ok) if ok else None,
                    "displaced_lots": mean(r["displaced_lots"] for r in ok) if ok else None,
                    "reject_steps": sum(r["rejects"] for r in ok),
                    "resilient_fill_share": mean(r["resilient_fill_share"] for r in ok) if ok else None,
                    "widened_steps": mean(r["widened_steps"] for r in ok) if ok else None,
                }
            )
    return out


def three_arm_contrasts(rows: list[dict]) -> list[dict]:
    idx = {(r["episode_id"], r["model"], r["arm"], r["responsive"]): r for r in rows}
    episodes = sorted({(r["episode_id"], r["year"]) for r in rows})
    frontier_models = list(MODEL_NAMES)
    pools: list[tuple[str, list[str]]] = [
        *[(m, [m]) for m in frontier_models],
        ("complete3", list(factorial_results.COMPLETE3)),
        ("all_frontier", frontier_models),
    ]

    def val(rec: dict, metric: str) -> float:
        if metric == "value_ticks":
            return -rec["shortfall_ticks"]
        if metric == "value_bp":
            return -rec["shortfall_bp"]
        return float(rec[metric])

    out = []
    for label, members in pools:
        for metric in ("value_ticks", "fill_pct", "resilient_fill_share"):
            specs = [
                ("text_r0", (("m0", 0), ("m1_text", 0)), lambda c: c["m1_text", 0] - c["m0", 0]),
                ("text_r1", (("m0", 1), ("m1_text", 1)), lambda c: c["m1_text", 1] - c["m0", 1]),
                (
                    "gamma_text",
                    (("m0", 0), ("m1_text", 0), ("m0", 1), ("m1_text", 1)),
                    lambda c: (c["m1_text", 1] - c["m0", 1]) - (c["m1_text", 0] - c["m0", 0]),
                ),
                (
                    "ledger_r0",
                    (("m0", 0), ("m1_ledger", 0)),
                    lambda c: c["m1_ledger", 0] - c["m0", 0],
                ),
                (
                    "ledger_r1",
                    (("m0", 1), ("m1_ledger", 1)),
                    lambda c: c["m1_ledger", 1] - c["m0", 1],
                ),
                (
                    "gamma_ledger",
                    (("m0", 0), ("m1_ledger", 0), ("m0", 1), ("m1_ledger", 1)),
                    lambda c: (c["m1_ledger", 1] - c["m0", 1]) - (c["m1_ledger", 0] - c["m0", 0]),
                ),
                (
                    "ledger_minus_text_r0",
                    (("m1_text", 0), ("m1_ledger", 0)),
                    lambda c: c["m1_ledger", 0] - c["m1_text", 0],
                ),
                (
                    "ledger_minus_text_r1",
                    (("m1_text", 1), ("m1_ledger", 1)),
                    lambda c: c["m1_ledger", 1] - c["m1_text", 1],
                ),
                (
                    "gamma_ledger_minus_text",
                    (("m1_text", 0), ("m1_text", 1), ("m1_ledger", 0), ("m1_ledger", 1)),
                    lambda c: (c["m1_ledger", 1] - c["m1_text", 1])
                    - (c["m1_ledger", 0] - c["m1_text", 0]),
                ),
                (
                    "closure_ledger",
                    (("m1_ledger", 0), ("m1_ledger", 1)),
                    lambda c: c["m1_ledger", 1] - c["m1_ledger", 0],
                ),
            ]
            for cname, req_keys, fn in specs:
                by_year = defaultdict(list)
                complete = total = 0
                for ep_id, year in episodes:
                    for m in members:
                        total += 1
                        recs = {(a, r): idx[ep_id, m, a, r] for a, r in req_keys}
                        if any(rec["complete"] == 0 for rec in recs.values()):
                            continue
                        complete += 1
                        by_year[year].append(fn({k: val(rec, metric) for k, rec in recs.items()}))
                if len(by_year) < 2:
                    continue
                out.append(
                    {
                        "model": label,
                        "metric": metric,
                        "contrast": cname,
                        "complete_units": complete,
                        "total_units": total,
                        **factorial_results.cluster_stats(by_year),
                    }
                )
        for comp in ("mechanical_impact_ledger", "policy_adaptation_ledger"):
            by_year = defaultdict(list)
            complete = total = 0
            for ep_id, year in episodes:
                for m in members:
                    total += 1
                    c0 = idx[ep_id, m, "m1_ledger", 0]
                    c1 = idx[ep_id, m, "m1_ledger", 1]
                    if c0["complete"] == 0 or c1["complete"] == 0:
                        continue
                    complete += 1
                    v0 = -c0["shortfall_ticks"]
                    vt = -c0["telescoped_r1_shortfall_ticks"]
                    v1 = -c1["shortfall_ticks"]
                    by_year[year].append((vt - v0) if comp.startswith("mechanical") else (v1 - vt))
            if len(by_year) < 2:
                continue
            out.append(
                {
                    "model": label,
                    "metric": "value_ticks",
                    "contrast": comp,
                    "complete_units": complete,
                    "total_units": total,
                    **factorial_results.cluster_stats(by_year),
                }
            )
    return out


def common6_contrasts(rows: list[dict]) -> list[dict]:
    """Evaluate gamma_text, gamma_ledger, and their difference on the exact common 6-cell subset."""
    idx = {(r["episode_id"], r["model"], r["arm"], r["responsive"]): r for r in rows}
    episodes = sorted({(r["episode_id"], r["year"]) for r in rows})
    frontier_models = list(MODEL_NAMES)
    pools: list[tuple[str, list[str]]] = [
        *[(m, [m]) for m in frontier_models],
        ("complete3", list(factorial_results.COMPLETE3)),
        ("all_frontier", frontier_models),
    ]
    all_six = (("m0", 0), ("m0", 1), ("m1_text", 0), ("m1_text", 1), ("m1_ledger", 0), ("m1_ledger", 1))
    specs = [
        (
            "gamma_text",
            lambda c: (c["m1_text", 1] - c["m0", 1]) - (c["m1_text", 0] - c["m0", 0]),
        ),
        (
            "gamma_ledger",
            lambda c: (c["m1_ledger", 1] - c["m0", 1]) - (c["m1_ledger", 0] - c["m0", 0]),
        ),
        (
            "gamma_ledger_minus_text",
            lambda c: (c["m1_ledger", 1] - c["m1_text", 1])
            - (c["m1_ledger", 0] - c["m1_text", 0]),
        ),
    ]
    out = []
    for label, members in pools:
        for cname, fn in specs:
            by_year = defaultdict(list)
            complete = total = 0
            for ep_id, year in episodes:
                for m in members:
                    total += 1
                    recs = {k: idx[ep_id, m, k[0], k[1]] for k in all_six}
                    if any(rec["complete"] == 0 for rec in recs.values()):
                        continue
                    complete += 1
                    by_year[year].append(fn({k: -rec["shortfall_ticks"] for k, rec in recs.items()}))
            if len(by_year) < 2:
                continue
            out.append(
                {
                    "model": label,
                    "metric": "value_ticks",
                    "contrast": cname,
                    "complete_units": complete,
                    "total_units": total,
                    **factorial_results.cluster_stats(by_year),
                }
            )
    return out


def ledger_placebo(rows: list[dict]) -> list[dict]:
    """Zero-API-cost Step-1 randomization and prompt-wording balance checks for m=1_ledger."""
    idx = {(r["episode_id"], r["model"], r["arm"], r["responsive"]): r for r in rows}
    episodes = sorted({(r["episode_id"], r["year"]) for r in rows})
    pools: list[tuple[str, list[str]]] = [
        ("complete3", list(factorial_results.COMPLETE3)),
        ("all_frontier", list(MODEL_NAMES)),
    ]
    specs = [
        (
            "ledger_r1_minus_r0",
            (("m1_ledger", 0), ("m1_ledger", 1)),
            lambda c: c["m1_ledger", 1] - c["m1_ledger", 0],
        ),
        (
            "ledger_minus_m0",
            (("m0", 0), ("m0", 1), ("m1_ledger", 0), ("m1_ledger", 1)),
            lambda c: 0.5 * (c["m1_ledger", 0] + c["m1_ledger", 1])
            - 0.5 * (c["m0", 0] + c["m0", 1]),
        ),
        (
            "ledger_minus_text",
            (("m1_text", 0), ("m1_text", 1), ("m1_ledger", 0), ("m1_ledger", 1)),
            lambda c: 0.5 * (c["m1_ledger", 0] + c["m1_ledger", 1])
            - 0.5 * (c["m1_text", 0] + c["m1_text", 1]),
        ),
    ]
    out = []
    for pool_name, members in pools:
        for metric in ("step1_lots", "step1_agg_mean", "step1_venues_used"):
            for factor, req_keys, fn in specs:
                by_year = defaultdict(list)
                complete = total = 0
                for ep_id, year in episodes:
                    for m in members:
                        total += 1
                        recs = {k: idx[ep_id, m, k[0], k[1]] for k in req_keys}
                        if any(rec["complete"] == 0 for rec in recs.values()):
                            continue
                        complete += 1
                        by_year[year].append(fn({k: float(rec[metric]) for k, rec in recs.items()}))
                if len(by_year) < 2:
                    continue
                out.append(
                    {
                        "pool": pool_name,
                        "metric": metric,
                        "factor": factor,
                        "complete_units": complete,
                        "total_units": total,
                        **factorial_results.cluster_stats(by_year),
                    }
                )
    return out


def analyze(out_dir):
    rows = collect_three_arm_rows()
    save(out_dir / "factorial_ablation_episodes.csv", rows)
    save(out_dir / "factorial_ablation_cells.csv", three_arm_cells(rows))
    save(out_dir / "factorial_ablation_contrasts.csv", three_arm_contrasts(rows))
    save(out_dir / "factorial_ablation_common6.csv", common6_contrasts(rows))
    save(out_dir / "factorial_ablation_placebo.csv", ledger_placebo(rows))
