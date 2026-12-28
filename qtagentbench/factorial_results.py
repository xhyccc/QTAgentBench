"""Paired annual-cluster inference, telescoping attribution, and controls for the 2x2 factorial."""

import math
from collections import defaultdict
from itertools import combinations, product
from statistics import mean

import numpy as np

from . import MODEL_NAMES, factorial
from .analysis import save

SEED = 24122603
DRAWS = 20_000


def sign_flip_p(cluster_diffs: list[float]) -> float:
    """Exact two-sided randomization p-value over all 2^C sign flips."""
    arr = np.asarray(cluster_diffs, dtype=float)
    c = len(arr)
    if not 2 <= c <= 18:
        raise ValueError(f"Expected 2..18 clusters for exact sign-flip test, got {c}")
    obs = abs(float(arr.mean()))
    # Enumerate all 2^C sign vectors in vectorized chunks.
    masks = np.arange(1 << c, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(c, dtype=np.uint32)) & 1
    signs = np.where(bits == 1, 1.0, -1.0)
    means = np.abs((signs @ arr) / c)
    return float(np.mean(means >= obs - 1e-12))


def cluster_stats(by_year: dict[int, list[float]]) -> dict:
    years = sorted(by_year)
    vals = np.array([mean(by_year[y]) for y in years], dtype=float)
    c = len(vals)
    est = float(vals.mean())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(c, size=(DRAWS, c))
    boot = vals[idx].mean(axis=1)
    lo, hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    omitted = [float(np.delete(vals, i).mean()) for i in range(c)]
    return {
        "clusters": c,
        "estimate": est,
        "se": float(vals.std(ddof=1) / math.sqrt(c)) if c > 1 else 0.0,
        "boot_lo": lo,
        "boot_hi": hi,
        "omit_lo": min(omitted),
        "omit_hi": max(omitted),
        "sign_flip_p": sign_flip_p(vals.tolist()) if c >= 2 else 1.0,
    }


def replay_actions_in_responsive(
    ep: factorial.Episode, calls: list[dict], *, deep: bool = False
) -> dict:
    """Zero-API-call telescoping: execute the exact r=0 LLM actions inside the r=1 shared book."""
    env = factorial.MarketEnv(ep, responsive=True, deep=deep)
    for call in calls:
        action = factorial.decode_action(call["response"])
        env.step(action)
    return env.summary()


def episode_rows(jobs: dict, replayed: dict, *, deep: bool = False) -> list[dict]:
    rows = []
    for key, (ep, memory, responsive, model, is_deep) in jobs.items():
        rec = replayed[key]
        base = {
            "key": key,
            "episode_id": ep.episode_id,
            "year": ep.year,
            "pair_idx": ep.pair_idx,
            "side": ep.side,
            "resilient": ep.resilient,
            "standard": ep.standard,
            "fragile": ep.fragile,
            "memory": memory,
            "responsive": responsive,
            "model": model,
            "deep": int(is_deep),
        }
        if rec is None:
            rows.append(
                {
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
                    "telescoped_r1_fill_pct": None,
                    "telescoped_r1_displaced": None,
                }
            )
            continue
        s = rec["summary"]
        trace = rec["trace"]
        tot_f = s["filled_lots"]
        res_f = sum(step["fills"][ep.resilient] for step in trace)
        widened_steps = sum(
            1 for step in trace if any(w > 0 for w in step["widen_before"].values())
        )
        # Step-1 observables for identity placebo check.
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
        tele_is = tele_fill = tele_disp = None
        if responsive == 0:
            t_sum = replay_actions_in_responsive(ep, rec["calls"], deep=deep)
            tele_is = t_sum["shortfall_ticks"]
            tele_fill = t_sum["fill_pct"]
            tele_disp = t_sum["displaced_lots"]
        rows.append(
            {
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
                "telescoped_r1_fill_pct": tele_fill,
                "telescoped_r1_displaced": tele_disp,
            }
        )
    return rows


COMPLETE3 = ("gpt-6-luna", "mai-code-2", "gemini-4-neon")


def cell_summary(rows: list[dict]) -> list[dict]:
    out = []
    for model, memory, responsive in product((*MODEL_NAMES, "complete3", "all"), (0, 1), (0, 1)):
        sub = [
            r
            for r in rows
            if (
                model == "all"
                or (model == "complete3" and r["model"] in COMPLETE3)
                or r["model"] == model
            )
            and r["memory"] == memory
            and r["responsive"] == responsive
        ]
        ok = [r for r in sub if r["complete"] == 1]
        out.append(
            {
                "model": model,
                "memory": memory,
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


def paired_contrasts(rows: list[dict]) -> list[dict]:
    idx = {(r["episode_id"], r["model"], r["memory"], r["responsive"]): r for r in rows}
    episodes = sorted({(r["episode_id"], r["year"]) for r in rows})
    out = []

    def value(rec: dict, metric: str) -> float:
        if metric == "value_ticks":
            return -rec["shortfall_ticks"]
        if metric == "value_bp":
            return -rec["shortfall_bp"]
        return float(rec[metric])

    for model in ("all", "complete3", *MODEL_NAMES):
        models = (
            list(MODEL_NAMES)
            if model == "all"
            else list(COMPLETE3) if model == "complete3" else [model]
        )
        for metric in ("value_ticks", "value_bp", "fill_pct", "displaced_lots"):
            # Four-cell contrasts (require complete 2x2 quads).
            for name, fn in (
                ("gamma", lambda c: (c[1, 1] - c[0, 1]) - (c[1, 0] - c[0, 0])),
                ("memory_r0", lambda c: c[1, 0] - c[0, 0]),
                ("memory_r1", lambda c: c[1, 1] - c[0, 1]),
            ):
                by_year = defaultdict(list)
                complete_pairs = total_pairs = 0
                for ep_id, year in episodes:
                    for m in models:
                        total_pairs += 1
                        cells = {(mem, r): idx[ep_id, m, mem, r] for mem in (0, 1) for r in (0, 1)}
                        if any(rec["complete"] == 0 for rec in cells.values()):
                            continue
                        complete_pairs += 1
                        vals = {k: value(rec, metric) for k, rec in cells.items()}
                        by_year[year].append(fn(vals))
                if len(by_year) < 2:
                    continue
                stats = cluster_stats(by_year)
                out.append(
                    {
                        "model": model,
                        "metric": metric,
                        "contrast": name,
                        "complete_units": complete_pairs,
                        "total_units": total_pairs,
                        **stats,
                    }
                )
            # Two-cell closure contrasts (aligned identically with telescoping pairs).
            for mem in (0, 1):
                by_year = defaultdict(list)
                complete_pairs = total_pairs = 0
                for ep_id, year in episodes:
                    for m in models:
                        total_pairs += 1
                        c0 = idx[ep_id, m, mem, 0]
                        c1 = idx[ep_id, m, mem, 1]
                        if c0["complete"] == 0 or c1["complete"] == 0:
                            continue
                        complete_pairs += 1
                        by_year[year].append(value(c1, metric) - value(c0, metric))
                if len(by_year) < 2:
                    continue
                stats = cluster_stats(by_year)
                out.append(
                    {
                        "model": model,
                        "metric": metric,
                        "contrast": f"closure_m{mem}",
                        "complete_units": complete_pairs,
                        "total_units": total_pairs,
                        **stats,
                    }
                )
        # Zero-API-call telescoping attribution for value_ticks (mechanical impact vs LLM adaptation).
        for mem in (0, 1):
            for comp in ("mechanical_impact", "policy_adaptation"):
                by_year = defaultdict(list)
                complete_pairs = total_pairs = 0
                for ep_id, year in episodes:
                    for m in models:
                        total_pairs += 1
                        c0 = idx[ep_id, m, mem, 0]
                        c1 = idx[ep_id, m, mem, 1]
                        if c0["complete"] == 0 or c1["complete"] == 0:
                            continue
                        complete_pairs += 1
                        v0 = -c0["shortfall_ticks"]
                        v_tele = -c0["telescoped_r1_shortfall_ticks"]
                        v1 = -c1["shortfall_ticks"]
                        by_year[year].append(
                            (v_tele - v0) if comp == "mechanical_impact" else (v1 - v_tele)
                        )
                if len(by_year) < 2:
                    continue
                stats = cluster_stats(by_year)
                out.append(
                    {
                        "model": model,
                        "metric": "value_ticks",
                        "contrast": f"{comp}_m{mem}",
                        "complete_units": complete_pairs,
                        "total_units": total_pairs,
                        **stats,
                    }
                )

    # Pairwise model-ranking reversals between r=0 and r=1 (with memory m=1 and m=0).
    for mem in (0, 1):
        for left, right in combinations(MODEL_NAMES, 2):
            for tag, fn in (
                (f"gap_r0_m{mem}", lambda l0, l1, r0, r1: l0 - r0),
                (f"gap_r1_m{mem}", lambda l0, l1, r0, r1: l1 - r1),
                (f"reversal_m{mem}", lambda l0, l1, r0, r1: (l1 - r1) - (l0 - r0)),
            ):
                by_year = defaultdict(list)
                complete_pairs = total_pairs = 0
                for ep_id, year in episodes:
                    total_pairs += 1
                    a0, a1 = idx[ep_id, left, mem, 0], idx[ep_id, left, mem, 1]
                    b0, b1 = idx[ep_id, right, mem, 0], idx[ep_id, right, mem, 1]
                    if any(x["complete"] == 0 for x in (a0, a1, b0, b1)):
                        continue
                    complete_pairs += 1
                    by_year[year].append(
                        fn(
                            -a0["shortfall_ticks"],
                            -a1["shortfall_ticks"],
                            -b0["shortfall_ticks"],
                            -b1["shortfall_ticks"],
                        )
                    )
                if len(by_year) < 2:
                    continue
                out.append(
                    {
                        "model": f"{left}_vs_{right}",
                        "metric": "value_ticks",
                        "contrast": tag,
                        "complete_units": complete_pairs,
                        "total_units": total_pairs,
                        **cluster_stats(by_year),
                    }
                )
    return out


def placebo_check(rows: list[dict]) -> list[dict]:
    """Step-1 identity check: prompts are byte-identical across all 4 cells."""
    idx = {(r["episode_id"], r["model"], r["memory"], r["responsive"]): r for r in rows}
    episodes = sorted({(r["episode_id"], r["year"]) for r in rows})
    out = []
    for pool, models in (("all", tuple(MODEL_NAMES)), ("complete3", COMPLETE3)):
        for metric in ("step1_lots", "step1_agg_mean", "step1_venues_used"):
            for factor, fn in (
                ("memory_m1_minus_m0", lambda c: 0.5 * ((c[1, 0] + c[1, 1]) - (c[0, 0] + c[0, 1]))),
                ("responsive_r1_minus_r0", lambda c: 0.5 * ((c[0, 1] + c[1, 1]) - (c[0, 0] + c[1, 0]))),
            ):
                by_year = defaultdict(list)
                for ep_id, year in episodes:
                    for m in models:
                        cells = {
                            (mem, r): idx[ep_id, m, mem, r] for mem in (0, 1) for r in (0, 1)
                        }
                        if any(rec["complete"] == 0 for rec in cells.values()):
                            continue
                        by_year[year].append(fn({k: float(rec[metric]) for k, rec in cells.items()}))
                if len(by_year) >= 2:
                    out.append({"pool": pool, "metric": metric, "factor": factor, **cluster_stats(by_year)})
    return out


def oracle_reference() -> list[dict]:
    out = []
    for split, eps in (("dev", factorial.dev_episodes()), ("test", factorial.test_episodes())):
        for pol in ("markov_m0", "static_memory", "coupled_aware"):
            for r in (0, 1):
                res = [factorial.run_oracle(e, pol, responsive=bool(r)) for e in eps]
                out.append(
                    {
                        "split": split,
                        "policy": pol,
                        "responsive": r,
                        "episodes": len(eps),
                        "shortfall_ticks": mean(x["shortfall_ticks"] for x in res),
                        "shortfall_bp": mean(x["shortfall_bp"] for x in res),
                        "fill_pct": mean(x["fill_pct"] for x in res),
                        "displaced_lots": mean(x["displaced_lots"] for x in res),
                    }
                )
    return out


def analyze(out_dir, *, source=factorial.OUT, prefix="factorial", deep: bool = False):
    jobs, replayed = factorial.read(source, deep=deep)
    rows = episode_rows(jobs, replayed, deep=deep)
    save(out_dir / f"{prefix}_episodes.csv", rows)
    save(out_dir / f"{prefix}_cells.csv", cell_summary(rows))
    save(out_dir / f"{prefix}_contrasts.csv", paired_contrasts(rows))
    save(out_dir / f"{prefix}_placebo.csv", placebo_check(rows))
    if not deep:
        save(out_dir / "factorial_oracles.csv", oracle_reference())
