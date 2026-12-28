"""Exact set recovery and whole-pair contrasts under two disclosure conditions."""

from collections import defaultdict
from itertools import product
from statistics import median

import numpy as np

from . import MODEL_NAMES, disclosure, disclosure_retry, identification, metrics, stress
from .analysis import save
from .transfer_results import indicators

ROLES = ("ambiguous", "point")
EFFORTS = tuple(disclosure.SPEC["efforts"])
VIEWS = tuple(disclosure.SPEC["views"])
COMPLETE_HIGH_MODELS = ("gpt-6-luna", "mai-code-2", "gemini-4-neon")


def resolution(root, flow, retained):
    """Coarsen the rival record, not the matching rule or the set of supply draws."""
    ticket = identification.ticket_for(root, flow, public=True)
    observed = identification.receipt_key(ticket["execution"])
    realized = tuple(ticket["execution"]["rival_filled"])
    worlds = list(identification.worlds(ticket))
    for view, reveal in (
        ("private", lambda g: ()),
        ("venue_a", lambda g: g[0]),
        ("venue_b", lambda g: g[1]),
        ("total", sum),
        ("both", tuple),
    ):
        groups = defaultdict(set)
        for w in worlds:
            receipts = tuple(tuple(sorted(leg)) for leg in w.fills)
            groups[receipts, reveal(w.rival)].add(w.loss)
        possible = groups.get((observed, reveal(realized)))
        if not possible:
            raise ValueError(f"Inconsistent realized record: {root['id']}/{flow}")
        yield dict(
            root=root["id"],
            split=root["split"],
            retained=int(retained),
            flow=flow,
            view=view,
            worlds=len(worlds),
            classes=len(groups),
            ambiguous_classes=sum(len(v) > 1 for v in groups.values()),
            observed_min=min(possible),
            observed_max=max(possible),
        )


def resolution_audit(out):
    kept = {r["id"] for r in stress.load()}
    records = [
        row
        for root in stress._candidates()
        for flow in stress.FLOWS
        for row in resolution(root, flow, root["id"] in kept)
    ]
    save(out / "record_resolution.csv", records)


def classify(row):
    a, b = row["answer_min"], row["answer_max"]
    if row["passed"] is None:
        return "missing"
    if a is None or b is None:
        return "format"
    if not 0 <= a <= b:
        return "invalid_range"
    if row["passed"]:
        return "exact"
    if a == b and row["min_lots"] < row["max_lots"]:
        return "false_point"
    if a > row["min_lots"] or b < row["max_lots"]:
        return "excludes"
    return "loose"


def recognizes(row):
    """Correctly say whether a unique value is justified, regardless of its magnitude."""
    if row["passed"] is None:
        return None
    left, right = row["answer_min"], row["answer_max"]
    if left is None or right is None or not 0 <= left <= right:
        return 0
    return int((left == right) == (row["min_lots"] == row["max_lots"]))


def index(rows):
    ordered = {}
    for r in rows:
        key = r["pair"], r["role"], r["model"], r["effort"], r["view"]
        if key in ordered:
            raise ValueError("Repeated disclosure observation")
        ordered[key] = r
    pairs = sorted({key[0] for key in ordered})
    if len(pairs) != disclosure.SPEC["pairs"] or ordered.keys() != set(
        product(pairs, ROLES, MODEL_NAMES, EFFORTS, VIEWS)
    ):
        raise ValueError("Missing disclosure cells")
    return pairs, ordered


def counts(rows):
    for role, model, effort, view in product(
        ROLES, ("all", *MODEL_NAMES), ("all", *EFFORTS), VIEWS
    ):
        group = [
            r
            for r in rows
            if role == r["role"]
            and view == r["view"]
            and model in ("all", r["model"])
            and effort in ("all", r["effort"])
        ]
        errors = {
            k: sum(r["outcome"] == k for r in group)
            for k in (
                "exact",
                "false_point",
                "excludes",
                "loose",
                "invalid_range",
                "format",
                "missing",
            )
        }
        if sum(errors.values()) != len(group):
            raise ValueError("Unclassified certificate")
        elapsed = [r["seconds"] for r in group if r["seconds"] is not None]
        if len(elapsed) + errors["missing"] != len(group):
            raise ValueError("Disclosure timing does not match service availability")
        yield dict(
            role=role,
            model=model,
            effort=effort,
            view=view,
            n=len(group),
            **errors,
            recognized=sum(r["recognized"] == 1 for r in group),
            excludes_endpoint=errors["false_point"] + errors["excludes"],
            replies=len(elapsed),
            median_seconds_returned=median(elapsed) if elapsed else None,
            lo=100 * errors["exact"] / len(group),
            hi=100 * (errors["exact"] + errors["missing"]) / len(group),
        )


def difference(a, b):
    """Compare separate sessions at opposite extremes of their missing outcomes."""
    return a[0] - b[1], a[1] - b[0]


def contrasts(rows, endpoint="passed"):
    pairs, cells = index(rows)
    effects = []
    series = {}
    for pair in pairs:
        for role, model, effort, view in product(ROLES, MODEL_NAMES, EFFORTS, VIEWS):
            cell = cells[pair, role, model, effort, view]
            series[pair, role, model, effort, view] = indicators(cell[endpoint])
    for pair, model in product(pairs, MODEL_NAMES):
        for effort in EFFORTS:
            effects_by_role = {}
            for role in ROLES:
                effect = difference(
                    series[pair, role, model, effort, "rival"],
                    series[pair, role, model, effort, "receipts"],
                )
                effects_by_role[role] = effect
                effects.append(("disclosure", pair, role, model, effort, "both", effect))
            effects.append(
                (
                    "disclosure",
                    pair,
                    "ambiguous-minus-point",
                    model,
                    effort,
                    "both",
                    difference(effects_by_role["ambiguous"], effects_by_role["point"]),
                )
            )
        for role, view in product(ROLES, VIEWS):
            effect = difference(
                series[pair, role, model, "high", view], series[pair, role, model, "low", view]
            )
            effects.append(("effort", pair, role, model, "both", view, effect))
    # Average configurations *inside* each matched block, then resample the 13 blocks.
    for kind, role, model in product(
        ("disclosure", "effort"), (*ROLES, "ambiguous-minus-point"), ("all", *MODEL_NAMES)
    ):
        if kind == "effort" and role not in ROLES:
            continue
        for level in ("all", *(EFFORTS if kind == "disclosure" else VIEWS)):
            values = []
            for pair in pairs:
                selected = [
                    effect
                    for k, p, r, m, e, v, effect in effects
                    if (k, p, r) == (kind, pair, role)
                    and model in ("all", m)
                    and level in ("all", e if kind == "disclosure" else v)
                ]
                values.append(np.mean(selected, axis=0))
            a = 100 * np.array(values)
            omitted = (a.sum(axis=0) - a) / (len(a) - 1)
            yield dict(
                endpoint=endpoint,
                contrast=kind,
                role=role,
                model=model,
                level=level,
                pairs=len(pairs),
                lo=a[:, 0].mean(),
                hi=a[:, 1].mean(),
                boot_lo=metrics.interval(a[:, 0])[0],
                boot_hi=metrics.interval(a[:, 1])[1],
                omit_lo=omitted[:, 0].min(),
                omit_hi=omitted[:, 1].max(),
            )


def graded(records, answers):
    return [
        dict(
            **r,
            outcome=classify(r),
            recognized=recognizes(r),
            delivered=int(r["passed"] == 1),
            seconds=records[key]["terminal"]["seconds"] if r["passed"] is not None else None,
        )
        for key, r in answers.items()
    ]


def deadline_counts(rows):
    """Truncate the same retry wave at each wait budget; do not count late answers as wrong."""
    for deadline in (120, 300, 600, disclosure_retry.TIMEOUT):
        for role, view in (("all", "all"), *product(ROLES, VIEWS)):
            group = [r for r in rows if role == "all" or (r["role"], r["view"]) == (role, view)]
            received = [r for r in group if r["seconds"] is not None and r["seconds"] <= deadline]
            exact = sum(r["passed"] for r in received)
            yield dict(
                model=disclosure_retry.MODEL,
                effort=disclosure_retry.EFFORT,
                deadline_seconds=deadline,
                role=role,
                view=view,
                scheduled=len(group),
                returned=len(received),
                exact=exact,
                incorrect=len(received) - exact,
                unresolved=len(group) - len(received),
                false_point=sum(r["outcome"] == "false_point" for r in received),
                median_seconds_returned=median(r["seconds"] for r in received)
                if received
                else None,
            )


def retry_pairs(rows):
    by_start = defaultdict(dict)
    for row in rows:
        views = by_start[row["root"]]
        if row["view"] in views:
            raise ValueError("Duplicate retry view")
        views[row["view"]] = row
    for root, views in by_start.items():
        if set(views) != set(VIEWS) or len({(r["pair"], r["role"]) for r in views.values()}) != 1:
            raise ValueError("Unmatched retry views")
        own, rival = views["receipts"], views["rival"]
        lo, hi = difference(indicators(rival["passed"]), indicators(own["passed"]))
        yield dict(
            pair=own["pair"],
            role=own["role"],
            root=root,
            receipts=own["passed"],
            rival=rival["passed"],
            gain_lo=lo,
            gain_hi=hi,
        )


def _is_nonpoint(row):
    """Valid non-point range answer (0 <= answer_min < answer_max)."""
    if row["passed"] is None:
        return None
    left, right = row["answer_min"], row["answer_max"]
    if left is None or right is None or not 0 <= left <= right:
        return 0
    return int(left < right)


def _is_point(row):
    """Valid point answer (0 <= answer_min == answer_max)."""
    if row["passed"] is None:
        return None
    left, right = row["answer_min"], row["answer_max"]
    if left is None or right is None or not 0 <= left <= right:
        return 0
    return int(left == right)


def diagnostics(rows):
    """Per-(model, effort) Own-case recognition sensitivity/specificity/Youden J and effort contrasts."""
    pairs, cells = index(rows)
    model_groups = (
        *((m, (m,)) for m in MODEL_NAMES),
        ("complete_high", COMPLETE_HIGH_MODELS),
        ("all", tuple(MODEL_NAMES)),
    )
    effort_groups = (*((e, (e,)) for e in EFFORTS), ("all", EFFORTS))

    # 1. Receipt-only ("Own") ambiguity recognition sensitivity, specificity, and Youden's J.
    for model_label, models in model_groups:
        for effort_label, efforts in effort_groups:
            amb = [
                cells[p, "ambiguous", m, e, "receipts"]
                for p in pairs
                for m in models
                for e in efforts
            ]
            pt = [
                cells[p, "point", m, e, "receipts"]
                for p in pairs
                for m in models
                for e in efforts
            ]
            ret_amb = [r for r in amb if r["passed"] is not None]
            ret_pt = [r for r in pt if r["passed"] is not None]
            tp = sum(_is_nonpoint(r) for r in ret_amb)
            tn = sum(_is_point(r) for r in ret_pt)
            n_amb, r_amb = len(amb), len(ret_amb)
            n_pt, r_pt = len(pt), len(ret_pt)
            m_amb, m_pt = n_amb - r_amb, n_pt - r_pt

            sens_ret = tp / r_amb if r_amb else None
            sens_lo, sens_hi = tp / n_amb, (tp + m_amb) / n_amb
            spec_ret = tn / r_pt if r_pt else None
            spec_lo, spec_hi = tn / n_pt, (tn + m_pt) / n_pt
            j_ret = (
                sens_ret + spec_ret - 1.0
                if sens_ret is not None and spec_ret is not None
                else None
            )
            j_lo, j_hi = sens_lo + spec_lo - 1.0, sens_hi + spec_hi - 1.0

            pair_sens = np.array(
                [
                    np.mean(
                        [
                            indicators(_is_nonpoint(cells[p, "ambiguous", m, e, "receipts"]))
                            for m in models
                            for e in efforts
                        ],
                        axis=0,
                    )
                    for p in pairs
                ]
            )
            pair_spec = np.array(
                [
                    np.mean(
                        [
                            indicators(_is_point(cells[p, "point", m, e, "receipts"]))
                            for m in models
                            for e in efforts
                        ],
                        axis=0,
                    )
                    for p in pairs
                ]
            )
            pair_j = pair_sens + pair_spec - 1.0

            for role, metric, unit, n, returned, missing, succ, ret_val, lo, hi, arr, do_p in (
                (
                    "ambiguous",
                    "sensitivity",
                    "proportion",
                    n_amb,
                    r_amb,
                    m_amb,
                    tp,
                    sens_ret,
                    sens_lo,
                    sens_hi,
                    pair_sens,
                    False,
                ),
                (
                    "point",
                    "specificity",
                    "proportion",
                    n_pt,
                    r_pt,
                    m_pt,
                    tn,
                    spec_ret,
                    spec_lo,
                    spec_hi,
                    pair_spec,
                    False,
                ),
                (
                    "both",
                    "youden_j",
                    "index",
                    n_amb + n_pt,
                    r_amb + r_pt,
                    m_amb + m_pt,
                    tp + tn,
                    j_ret,
                    j_lo,
                    j_hi,
                    pair_j,
                    True,
                ),
            ):
                yield dict(
                    kind="recognition",
                    model=model_label,
                    effort=effort_label,
                    role=role,
                    view="receipts",
                    metric=metric,
                    unit=unit,
                    n=n,
                    returned=returned,
                    missing=missing,
                    successes=succ,
                    returned_value=ret_val,
                    lo=lo,
                    hi=hi,
                    boot_lo=metrics.interval(arr[:, 0])[0],
                    boot_hi=metrics.interval(arr[:, 1])[1],
                    exact_p_lo=metrics.exact_sign_flip_p(arr[:, 0]) if do_p else None,
                    exact_p_hi=metrics.exact_sign_flip_p(arr[:, 1]) if do_p else None,
                )

    # 2. High-minus-low effort contrasts: per-model, 3-model complete_high, and 4-model all.
    for model_label, models in model_groups:
        for role, role_list in (
            ("ambiguous", ("ambiguous",)),
            ("point", ("point",)),
            ("both", ROLES),
        ):
            for view, view_list in (
                ("receipts", ("receipts",)),
                ("rival", ("rival",)),
                ("all", VIEWS),
            ):
                for endpoint in ("passed", "recognized", "delivered"):
                    complete = []
                    pair_vals = []
                    for p in pairs:
                        selected = []
                        for m in models:
                            for r in role_list:
                                for v in view_list:
                                    hi_val = cells[p, r, m, "high", v][endpoint]
                                    lo_val = cells[p, r, m, "low", v][endpoint]
                                    selected.append(
                                        difference(indicators(hi_val), indicators(lo_val))
                                    )
                                    if hi_val is not None and lo_val is not None:
                                        complete.append(hi_val - lo_val)
                        pair_vals.append(np.mean(selected, axis=0))
                    a = 100.0 * np.array(pair_vals)
                    n = len(pairs) * len(models) * len(role_list) * len(view_list)
                    returned = len(complete)
                    yield dict(
                        kind="effort_contrast",
                        model=model_label,
                        effort="high-minus-low",
                        role=role,
                        view=view,
                        metric=f"{endpoint}_pp",
                        unit="pp",
                        n=n,
                        returned=returned,
                        missing=n - returned,
                        successes=None,
                        returned_value=100.0 * sum(complete) / returned if returned else None,
                        lo=float(a[:, 0].mean()),
                        hi=float(a[:, 1].mean()),
                        boot_lo=metrics.interval(a[:, 0])[0],
                        boot_hi=metrics.interval(a[:, 1])[1],
                        exact_p_lo=metrics.exact_sign_flip_p(a[:, 0]),
                        exact_p_hi=metrics.exact_sign_flip_p(a[:, 1]),
                    )

        # High-minus-low Youden's J contrast on the 26 receipt-only cases.
        j_pair_diffs = []
        ret_by_eff = {}
        for eff in EFFORTS:
            amb = [cells[p, "ambiguous", m, eff, "receipts"] for p in pairs for m in models]
            pt = [cells[p, "point", m, eff, "receipts"] for p in pairs for m in models]
            r_amb = [r for r in amb if r["passed"] is not None]
            r_pt = [r for r in pt if r["passed"] is not None]
            if r_amb and r_pt:
                ret_by_eff[eff] = (
                    sum(_is_nonpoint(r) for r in r_amb) / len(r_amb)
                    + sum(_is_point(r) for r in r_pt) / len(r_pt)
                    - 1.0
                )
            else:
                ret_by_eff[eff] = None
        complete_j_pairs = 0
        for p in pairs:
            selected = []
            for m in models:
                a_hi = _is_nonpoint(cells[p, "ambiguous", m, "high", "receipts"])
                p_hi = _is_point(cells[p, "point", m, "high", "receipts"])
                a_lo = _is_nonpoint(cells[p, "ambiguous", m, "low", "receipts"])
                p_lo = _is_point(cells[p, "point", m, "low", "receipts"])
                if None not in (a_hi, p_hi, a_lo, p_lo):
                    complete_j_pairs += 1
                j_hi = (
                    indicators(a_hi)[0] + indicators(p_hi)[0] - 1.0,
                    indicators(a_hi)[1] + indicators(p_hi)[1] - 1.0,
                )
                j_lo = (
                    indicators(a_lo)[0] + indicators(p_lo)[0] - 1.0,
                    indicators(a_lo)[1] + indicators(p_lo)[1] - 1.0,
                )
                selected.append(difference(j_hi, j_lo))
            j_pair_diffs.append(np.mean(selected, axis=0))
        j_arr = np.array(j_pair_diffs)
        n_j = len(pairs) * len(models)
        yield dict(
            kind="effort_contrast",
            model=model_label,
            effort="high-minus-low",
            role="both",
            view="receipts",
            metric="youden_j_diff",
            unit="index",
            n=n_j,
            returned=complete_j_pairs,
            missing=n_j - complete_j_pairs,
            successes=None,
            returned_value=(
                ret_by_eff["high"] - ret_by_eff["low"]
                if ret_by_eff["high"] is not None and ret_by_eff["low"] is not None
                else None
            ),
            lo=float(j_arr[:, 0].mean()),
            hi=float(j_arr[:, 1].mean()),
            boot_lo=metrics.interval(j_arr[:, 0])[0],
            boot_hi=metrics.interval(j_arr[:, 1])[1],
            exact_p_lo=metrics.exact_sign_flip_p(j_arr[:, 0]),
            exact_p_hi=metrics.exact_sign_flip_p(j_arr[:, 1]),
        )


def analyze(out):
    rows = graded(*disclosure.read(disclosure.OUT, disclosure.schedule()))
    effects = [
        result for key in ("passed", "recognized", "delivered") for result in contrasts(rows, key)
    ]
    save(out / "disclosure_attempts.csv", rows)
    save(out / "disclosure_summary.csv", list(counts(rows)))
    save(out / "disclosure_differences.csv", effects)
    save(out / "disclosure_diagnostics.csv", list(diagnostics(rows)))

    retry = graded(*disclosure_retry.read())
    save(out / "disclosure_retry_attempts.csv", retry)
    save(out / "disclosure_retry_summary.csv", list(deadline_counts(retry)))
    save(out / "disclosure_retry_pairs.csv", list(retry_pairs(retry)))
