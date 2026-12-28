"""Manuscript rows derived from the released audit files, without model calls."""

import csv

from . import MODEL_NAMES


def rows(folder, name):
    with (folder / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def span(lo, hi, fmt=""):
    a, b = format(lo, fmt), format(hi, fmt)
    return a if a == b else f"{a}--{b}"


def passed(row, field="passes", missing="unknown"):
    n = int(row[field])
    return span(n, n + int(row[missing]))


def interval(row, left="boot_lo", right="boot_hi", fmt=".1f"):
    return f"[{float(row[left]):{fmt}}, {float(row[right]):{fmt}}]"


def actions(folder):
    rates = {(r["model"], r["endpoint"]): r for r in rows(folder, "action_rates")}
    curves = {
        (r["model"], r["endpoint"]): r for r in rows(folder, "action_curves") if r["k"] == "100"
    }
    for model, name in MODEL_NAMES.items():
        line = [name, *(passed(rates[model, k]) for k in ("instruction", "execution", "full"))]
        for k in ("execution", "full"):
            point = curves[model, k]
            lo, hi = float(point["every_lo"]), float(point["every_hi"])
            line.append(r"$<0.001$" if 0 < lo <= hi < 0.001 else span(lo, hi, ".2f"))
        yield line


def supply(folder):
    values = {
        (r["k"], r["kind"], r["metric"]): r
        for r in rows(folder, "book_sensitivity_summary")
        if r["policy"] in ("memory", "touch-minus-memory")
        and r["world"] == "coupled"
        and r["minus_world"] in ("", "shadow")
    }
    for shift in (-1, 0, 1, 6):

        def value(kind, metric, fmt=".2f"):
            return format(float(values[str(shift), kind, metric]["estimate"]), fmt)

        interaction = values[str(shift), "interaction", "terminal_bp"]
        yield [
            f"{1 + shift}--{3 + shift}",
            *(value("level", k) for k in ("fill_pct", "slice_changed_pct", "stream_changed_pct")),
            *(value("world_difference", k, "+.2f") for k in ("terminal_bp", "arrival_bp")),
            value("interaction", "terminal_bp", "+.3f")
            + " "
            + interval(interaction, "lo95", "hi95", "+.3f"),
        ]


def limits(folder):
    shifts = rows(folder, "controller_shift_summary")
    wide = {r["market"]: r for r in shifts if r["shift"] == "wide"}
    for r in shifts:
        if r["shift"] == "primary":
            yield [
                r["market"].title(),
                r["desk_passes"],
                r["departures"],
                r["six_passes"],
                r["lost"],
                f"{float(r['lost_pct']):.1f} "
                + interval(r, "lost_wilson95_lo_pct", "lost_wilson95_hi_pct"),
                wide[r["market"]]["lost"],
            ]


def policy_support(folder):
    for label, file, paths, witness in (
        ("One field changed", "variants", "primary_discordant_paths", "certificate_rank"),
        ("Two fields changed", "double", "primary", "certificate"),
    ):
        cases = rows(folder, f"policy_support_{file}")
        counts = (
            len(cases),
            sum(int(r[paths]) == 0 for r in cases),
            sum(int(r[witness]) == 0 for r in cases),
            sum(int(r[witness]) == 0 and int(r["joint"]) == 0 for r in cases),
        )
        yield [label, *(f"{n:,}" for n in counts)]
    (domain,) = rows(folder, "policy_support_domain")
    yield [
        "Entire decoder",
        *(f"{int(domain[k]):,}" for k in ("settings", "primary", "nine", "eleven")),
    ]


def state_checks(folder):
    states = rows(folder, "policy_support_certificate")
    probes = [r for r in rows(folder, "policy_support_probes") if r["design"] == "joint"]
    for i, r in enumerate(states + probes, 1):
        if (r["fee_a"], r["fee_b"], r["gap"], r["replayed"]) != ("2", "0", "False", str(i == 1)):
            raise ValueError("State checks no longer have the common conditions in the caption")
        action = "Hold" if not r["desk_venue"] else "AB"[int(r["desk_venue"])] + r["desk_lots"]
        yield [
            (r"\midrule " if i == len(states) + 1 else "") + str(i),
            r["phase"],
            f"{r['wire_age']}/{r['skew']}",
            r["since_halt"],
            r["mismatch"] if r["tempting"] == "True" else "---",
            f"{r['price_a']}/{r['price_b']}",
            f"{r['depth_a']}/{r['depth_b']}",
            r["volume"],
            f"{r['pending']}/{r['confirmed']}/{r['duplicate']}",
            action,
        ]


def response(folder):
    records = rows(folder, "response_summary")
    indexed = {(r["market"], r["model"], r["threshold"]): r for r in records}
    if len(records) != len(indexed):
        raise ValueError("Repeated threshold in paired response audit")
    for r in records:
        if r["model"] != "desk" or r["threshold"] != "461":
            continue
        market = r["market"]
        rates = [indexed[market, m, "461"] for m in MODEL_NAMES]
        yield [
            market.title(),
            int(r["both"]) + int(r["preview_only"]),
            int(r["both"]) + int(r["shared_only"]),
            r["preview_only"],
            interval(r, "desk_lo95", "desk_hi95", ".2f"),
            *(indexed[market, "desk", k]["preview_only"] for k in ("410", "487")),
            span(
                min(float(a["preview_only_lo"]) for a in rates),
                max(float(a["preview_only_hi"]) for a in rates),
                ".2f",
            ),
        ]


def depth(folder):
    records = rows(folder, "depth_summary")
    for r in records:
        if (r["cents"] != "1" or r["weight"] != "event"
                or (r["sample"] != "all" and r["symbol"] != "all")):
            continue
        group = r["symbol"] if r["symbol"] != "all" else r["sample"].title()
        yield [
            group,
            *(
                f"{int(r[k]):,}"
                for k in ("n", "absorbed", "partial", "full", "mixed", "mixed_events")
            ),
            f"{float(r['sum_share_pct']):.2f}",
        ]


def ledger(folder):
    rates = {
        (r["market"], r["world"], r["rule"]): float(r["fill_pct"])
        for r in rows(folder, "ledger_cells")
    }
    for r in rows(folder, "ledger_contrasts"):
        if r["contrast"] != "both_vs_neither":
            continue
        market = r["market"]
        yield [
            market.title(),
            *(
                f"{rates[market, 'shared', k]:.2f}"
                for k in ("neither", "reserve", "unique", "both")
            ),
            *(
                f"{rates[market, w, 'both'] - rates[market, w, 'neither']:.2f}"
                for w in ("preview", "shared")
            ),
            f"{float(r['shared_minus_preview_pp']):+.3f} "
            + interval(r, "lo95_pp", "hi95_pp", "+.3f"),
        ]


def display(folder):
    cells = {
        (r["probe"], r["h"]): r
        for r in rows(folder, "display_summary")
        if r["symbol"] == "all" and r["sample"] == "all"
    }
    for key, label in (("prior", "Prior depth"), ("100", "100 shares")):
        for h in ("0", "1", "5", "20"):
            r = cells[key, h]
            fields = (
                "frozen_mae_pct",
                "subtract_mae_pct",
                "fixed100_mae_pct",
                "empty_mae_pct",
                "gain_pp",
            )
            yield [label, h, *(f"{float(r[k]):.2f}" if r[k] else "---" for k in fields)]


def display_holdout(folder):
    cells = {
        (r["sample"], r["h"], r["weighting"]): r
        for r in rows(folder, "display_holdout")
        if r["symbol"] == "all" and not r["omit"]
    }
    for label, h, sample, weight in [
        ("All", "0", "all", "event"),
        ("All", "1", "all", "event"),
        ("All", "5", "all", "event"),
        ("All", "20", "all", "event"),
        ("All", "1ms", "all", "event"),
        ("All", "100ms", "all", "event"),
        ("All", "1s", "all", "event"),
        ("Equal stock", "5", "all", "equal_stock"),
        ("Untied", "5", "untied", "event"),
        ("Disjoint", "5", "disjoint", "event"),
    ]:
        r = cells[sample, h, weight]
        horizon = h + (" update" if h == "1" else " updates") if h.isdecimal() else h
        yield [
            label,
            horizon,
            f"{int(r['n']):,}",
            *(
                f"{float(r[key + '_mae_pp']):.2f}"
                for key in ("frozen", "subtract", "fixed100", "empty")
            ),
        ]


def coverage(folder):
    values = {
        (r["left"], r["endpoint"]): r
        for r in rows(folder, "transfer_summary")
        if r["scope"] == "all" and not r["right"]
    }
    boundary = {r["model"]: r for r in rows(folder, "boundary_summary")}
    for model, name in MODEL_NAMES.items():
        r = values[model, "full"]
        yield [
            name,
            *(passed(values[model, k]) for k in ("plan", "execution", "private", "full")),
            span(float(r["lo"]), float(r["hi"]), ".1f"),
            interval(r),
            passed(boundary[model], "joint", "joint_unknown"),
        ]


def comparisons(folder):
    for r in rows(folder, "transfer_summary"):
        if r["scope"] == "all" and r["endpoint"] == "full" and r["right"]:
            yield [
                MODEL_NAMES[r["left"]],
                MODEL_NAMES[r["right"]],
                f"{float(r['lo']):+.1f}" if r["lo"] == r["hi"] else interval(r, "lo", "hi", "+.1f"),
                interval(r),
                interval(r, "omit_lo", "omit_hi"),
            ]


def functions(folder):
    counts = rows(folder, "transfer_by_step")
    for step in dict.fromkeys(r["step"] for r in counts):
        group = {r["model"]: r for r in counts if r["step"] == step}
        (n,) = {r["windows"] for r in group.values()}
        yield [step, n, *(passed(group[m]) for m in MODEL_NAMES)]


def disclosure(folder):
    values = {
        (r["model"], r["effort"], r["role"], r["view"]): r
        for r in rows(folder, "disclosure_summary")
    }
    for model, name in MODEL_NAMES.items():
        for effort in ("low", "high"):
            line = [name, effort]
            missing = 0
            for role in ("ambiguous", "point"):
                for view in ("receipts", "rival"):
                    cell = values[model, effort, role, view]
                    missing += int(cell["missing"])
                    line.append(passed(cell, "exact", "missing"))
            blind = values[model, effort, "ambiguous", "receipts"]
            line.append(
                f"{blind['false_point']}/{blind['replies']}" if int(blind["replies"]) else "---"
            )
            line.append(missing)
            yield line


def linkage(folder):
    results = {(r["model"], r["view"]): r for r in rows(folder, "linkage_summary")}
    for model, name in MODEL_NAMES.items():
        for view, label in (("raw", "Feed"), ("net", "Totals")):
            r = results[model, view]
            yield [
                name,
                label,
                passed(r, "query_correct"),
                passed(r, "exact"),
                r["unknown"],
                passed(r, "switch_both_query", "switch_both_query_unknown"),
                passed(r, "stable_both_query", "stable_both_query_unknown"),
            ]


def depth_bps(folder):
    cells = {
        (r["symbol"], r["granularity"], r["sample"], r["bps"], r["weight"]): r
        for r in rows(folder, "depth_bps_summary")
    }
    spec = [
        ("AMZN", "print", "all", "1", "event", "AMZN (print, 1 bp)"),
        ("AAPL", "print", "all", "1", "event", "AAPL (print, 1 bp)"),
        ("GOOG", "print", "all", "1", "event", "GOOG (print, 1 bp)"),
        ("INTC", "print", "all", "1", "event", "INTC (print, 1 bp)"),
        ("MSFT", "print", "all", "1", "event", "MSFT (print, 1 bp)"),
        ("all", "print", "all", "1", "event", r"\midrule All prints (1 bp)"),
        ("all", "print", "disjoint", "1", "event", "Disjoint prints (1 bp)"),
        ("all", "parent", "all", "1", "event", "All parents (1 bp)"),
        ("all", "parent", "disjoint", "1", "event", "Disjoint parents (1 bp)"),
        ("all", "print", "all", "5", "event", r"\midrule All prints (5 bp)"),
        ("all", "parent", "all", "5", "event", "All parents (5 bp)"),
    ]
    for sym, gran, samp, bps, wt, label in spec:
        r = cells[sym, gran, samp, bps, wt]
        abs_str = span(float(r["absorbed_pct"]), float(r["absorbed_hi_pct"]), ".2f")
        loss_str = span(float(r["sum_share_lo_pct"]), float(r["sum_share_pct"]), ".2f")
        yield [
            label,
            f"{int(r['n']):,}",
            abs_str,
            loss_str,
            f"{int(r['mixed']):,}/{int(r['groups']):,}",
            f"{float(r['mistakes_pct']):.2f}",
            f"{int(r['censored_l10']):,}",
        ]


def factorial_cells(folder):
    cells = {
        (r["model"], int(r["memory"]), int(r["responsive"])): r
        for r in rows(folder, "factorial_cells")
    }
    contrasts = {
        (r["model"], r["contrast"]): r
        for r in rows(folder, "factorial_contrasts")
        if r["metric"] == "value_ticks"
    }
    for idx, (model, label) in enumerate(
        [
            *MODEL_NAMES.items(),
            ("complete3", r"\midrule Complete (3 LLMs)"),
            ("all", "Pooled (4 LLMs)"),
        ]
    ):
        c = {(m, r): cells[model, m, r] for m in (0, 1) for r in (0, 1)}
        g = contrasts[model, "gamma"]
        miss = sum(int(x["missing"]) for x in c.values())
        p_val = float(g["sign_flip_p"])
        p_str = f"{p_val:.4f}" if p_val < 0.01 else f"{p_val:.3f}"
        yield [
            label,
            f"{float(c[0, 0]['shortfall_ticks']):.2f}",
            f"{float(c[1, 0]['shortfall_ticks']):.2f}",
            f"{float(c[0, 1]['shortfall_ticks']):.2f}",
            f"{float(c[1, 1]['shortfall_ticks']):.2f}",
            f"{float(g['estimate']):+.2f} " + interval(g, "boot_lo", "boot_hi", "+.2f"),
            p_str,
            miss,
        ]
    oracles = {
        (r["policy"], int(r["responsive"])): r
        for r in rows(folder, "factorial_oracles")
        if r["split"] == "test"
    }
    m0_r0 = float(oracles["markov_m0", 0]["shortfall_ticks"])
    m0_r1 = float(oracles["markov_m0", 1]["shortfall_ticks"])
    for j, (pol, label) in enumerate([
        ("static_memory", r"\midrule Oracle: static memory"),
        ("coupled_aware", "Oracle: coupled aware"),
    ]):
        p_r0 = float(oracles[pol, 0]["shortfall_ticks"])
        p_r1 = float(oracles[pol, 1]["shortfall_ticks"])
        gamma_o = ((-p_r1) - (-m0_r1)) - ((-p_r0) - (-m0_r0))
        yield [
            label,
            f"{m0_r0:.2f}",
            f"{p_r0:.2f}",
            f"{m0_r1:.2f}",
            f"{p_r1:.2f}",
            f"{gamma_o:+.2f}",
            "---",
            "0",
        ]


def factorial_telescoping(folder):
    contrasts = {
        (r["model"], r["contrast"]): r
        for r in rows(folder, "factorial_contrasts")
        if r["metric"] == "value_ticks"
    }
    for model, label in [
        *MODEL_NAMES.items(),
        ("complete3", r"\midrule Complete (3 LLMs)"),
        ("all", "Pooled (4 LLMs)"),
    ]:
        d0 = contrasts[model, "memory_r0"]
        d1 = contrasts[model, "memory_r1"]
        tot = contrasts[model, "closure_m1"]
        mech = contrasts[model, "mechanical_impact_m1"]
        adap = contrasts[model, "policy_adaptation_m1"]
        yield [
            label,
            f"{float(d0['estimate']):+.2f} " + interval(d0, "boot_lo", "boot_hi", "+.2f"),
            f"{float(d1['estimate']):+.2f} " + interval(d1, "boot_lo", "boot_hi", "+.2f"),
            f"{float(tot['estimate']):+.2f}",
            f"{float(mech['estimate']):+.2f}",
            f"{float(adap['estimate']):+.2f} " + interval(adap, "boot_lo", "boot_hi", "+.2f"),
        ]


def book_merged(folder):
    """Unified Section 6.3 sensitivity table: 4 baseline rules + Memory depth & liquidation shifts."""
    book_rows = rows(folder.parent / "book", "summary")
    by_pol = {(r["policy"], r["metric"]): r for r in book_rows}
    yield [r"\multicolumn{7}{@{}l}{\textit{Panel A: Four execution rules at baseline depth ($k=0$, 1--3 fresh lots; $\lambda=0$)}}"]
    for pol in ("schedule", "burst", "touch", "memory"):
        fill_c = float(by_pol[pol, "coupled_fill"]["estimate"])
        sl = float(by_pol[pol, "slice_changed"]["estimate"])
        st = float(by_pol[pol, "rival_changed"]["estimate"])
        term = by_pol[pol, "delta"]
        arr = float(by_pol[pol, "arrival_delta"]["estimate"])
        yield [
            pol.title(),
            f"{fill_c:.1f}",
            f"{sl:.1f} / {st:.1f}",
            f"{float(term['estimate']):+.2f} " + interval(term, "lo95", "hi95", "+.2f"),
            f"{arr:+.2f}",
            "---",
            "---",
        ]
    sens = {
        (r["k"], r["kind"], r["metric"]): r
        for r in rows(folder, "book_sensitivity_summary")
        if r["policy"] in ("memory", "touch-minus-memory")
        and r["world"] == "coupled"
        and r["minus_world"] in ("", "shadow")
    }
    yield [
        r"\midrule \multicolumn{7}{@{}l}{\textit{Panel B: Memory depth sensitivity ($k\in\{-1,0,+1,+6\}$) and 2-tick liquidation friction ($\lambda=2$)}}"
    ]
    for k in (-1, 0, 1, 6):
        ks = str(k)
        fill_c = float(sens[ks, "level", "fill_pct"]["estimate"])
        sl = float(sens[ks, "level", "slice_changed_pct"]["estimate"])
        st = float(sens[ks, "level", "stream_changed_pct"]["estimate"])
        t0 = sens[ks, "world_difference", "terminal_bp"]
        a0 = float(sens[ks, "world_difference", "arrival_bp"]["estimate"])
        a2 = float(sens[ks, "world_difference", "arrival_liq_bp"]["estimate"])
        gam = sens[ks, "interaction", "terminal_bp"]
        yield [
            f"Memory ($k={k:+d}$, {1+k}--{3+k} lots)",
            f"{fill_c:.1f}",
            f"{sl:.1f} / {st:.1f}",
            f"{float(t0['estimate']):+.2f} " + interval(t0, "lo95", "hi95", "+.2f"),
            f"{a0:+.2f}",
            f"{a2:+.2f}",
            f"{float(gam['estimate']):+.3f} " + interval(gam, "lo95", "hi95", "+.3f"),
        ]


def disclosure_retry(folder):
    """Grok 4.7 high-effort deadline progression (Appendix B)."""
    for r in rows(folder, "disclosure_retry_summary"):
        if r["role"] != "all":
            continue
        med = f"{float(r['median_seconds_returned']):.1f}" if r["median_seconds_returned"] else "---"
        yield [
            f"{r['deadline_seconds']}\\,s",
            r["scheduled"],
            r["returned"],
            r["exact"],
            r["unresolved"],
            f"{100.0 * int(r['unresolved']) / int(r['scheduled']):.1f}\\%",
            med,
        ]


def factorial_placebo_table(folder):
    """Full Step-1 randomization and ledger-wording placebo table (Appendix D)."""
    labels = {
        "step1_lots": "Submitted lots",
        "step1_agg_mean": "Mean aggression",
        "step1_venues_used": "Venues used",
    }
    facs = {
        "memory_m1_minus_m0": r"Memory ($m=1_{\text{text}}$ vs.\ $m=0$)",
        "responsive_r1_minus_r0": r"Feedback ($r=1$ vs.\ $r=0$)",
        "ledger_r1_minus_r0": r"Feedback in ledger ($r=1$ vs.\ $r=0$)",
        "ledger_minus_m0": r"Ledger vs.\ Markov ($m=1_{\text{led}}$ vs.\ $m=0$)",
        "ledger_minus_text": r"Ledger vs.\ text ($m=1_{\text{led}}$ vs.\ $m=1_{\text{text}}$)",
    }
    yield [r"\multicolumn{6}{@{}l}{\textit{Panel A: Live $2\times 2$ free-text factorial (byte-identical step-1 prompts across all four cells)}}"]
    for pool, plabel in (("complete3", "Complete (3)"), ("all", "All (4)")):
        first = True
        for r in rows(folder, "factorial_placebo"):
            if r["pool"] != pool:
                continue
            prefix = r"\midrule " if (pool == "all" and first) else ""
            first = False
            yield [
                prefix + plabel,
                labels[r["metric"]],
                facs[r["factor"]],
                f"{float(r['estimate']):+.4f}",
                interval(r, "boot_lo", "boot_hi", "+.4f"),
                f"{float(r['sign_flip_p']):.4f}",
            ]
    yield [
        r"\midrule \multicolumn{6}{@{}l}{\textit{Panel B: Follow-up structured venue-ledger arm ($m=1_{\text{ledger}}$: within-arm feedback balance \& wording shifts vs.\ $m=0$ / $m=1_{\text{text}}$)}}"
    ]
    for pool, plabel in (("complete3", "Complete (3)"), ("all_frontier", "All (4)")):
        first = True
        for r in rows(folder, "factorial_ablation_placebo"):
            if r["pool"] != pool:
                continue
            prefix = r"\midrule " if (pool == "all_frontier" and first) else ""
            first = False
            yield [
                prefix + plabel,
                labels[r["metric"]],
                facs[r["factor"]],
                f"{float(r['estimate']):+.4f}",
                interval(r, "boot_lo", "boot_hi", "+.4f"),
                f"{float(r['sign_flip_p']):.4f}",
            ]


def factorial_ablation(folder):
    """Three-arm ablation table (m=0, m=1_text, m=1_ledger) across the four frontier services."""
    cells = {
        (r["model"], r["arm"], int(r["responsive"])): r
        for r in rows(folder, "factorial_ablation_cells")
    }
    cons = {
        (r["model"], r["contrast"]): r
        for r in rows(folder, "factorial_ablation_contrasts")
        if r["metric"] == "value_ticks"
    }
    order = [
        *MODEL_NAMES.items(),
        ("complete3", r"\midrule Complete (3 LLMs)"),
        ("all_frontier", "Pooled (4 LLMs)"),
    ]

    def fmt_p(val: float) -> str:
        return f"{val:.4f}" if val < 0.01 else f"{val:.3f}"

    for model, label in order:
        r1_m0 = float(cells[model, "m0", 1]["shortfall_ticks"])
        r1_tx = float(cells[model, "m1_text", 1]["shortfall_ticks"])
        r1_lg = float(cells[model, "m1_ledger", 1]["shortfall_ticks"])
        gt = cons[model, "gamma_text"]
        gl = cons[model, "gamma_ledger"]
        did = cons[model, "gamma_ledger_minus_text"]
        yield [
            label,
            f"{r1_m0:.2f}",
            f"{r1_tx:.2f}",
            f"{r1_lg:.2f}",
            f"{float(gt['estimate']):+.2f}",
            f"{float(gl['estimate']):+.2f} " + interval(gl, "boot_lo", "boot_hi", "+.2f"),
            f"{float(did['estimate']):+.2f} ({fmt_p(float(did['sign_flip_p']))})",
        ]
