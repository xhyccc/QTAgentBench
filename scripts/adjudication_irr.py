"""Inter-rater reliability (IRR) and adjudication-kit verification for Study 1.

Pure Python standard library; deterministic; offline; never modifies raw files
under data/.

Capabilities:
1. Exact nominal Cohen's kappa (`cohens_kappa`) and Krippendorff's alpha
   (`krippendorff_alpha_nominal`) using rational arithmetic, with explicit
   handling of degenerate single-category agreement (100.0% agreement,
   kappa/alpha reported as n/a).
2. Cell-level reliability audit between data/overlap_audit.psv (primary coder)
   and data/agent_crosscode.psv (independent blinded second-pass AI coder)
   across the 15 nested LLM agent reports x 4 non-exclusive evidence flags
   (60 cells total) plus per-flag breakdowns.
3. Schema and blank-status verification of the uncompleted human adjudication
   forms in data/adjudication/{screen,context,metrics}.csv.
4. Plug-in human IRR mode (`--rater-a`, `--rater-b`) so two independent human
   researchers can pass completed CSV copies to compute human IRR and
   automatically regenerate generated/study1_audit_protocol.tex.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import csv
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GEN = ROOT / "generated"

CONFERENCES = frozenset({"AAAI", "IJCAI", "NeurIPS", "ICML", "ICLR", "KDD"})
JOURNALS = frozenset(
    {"AIJ", "JAIR", "JMLR", "TKDE", "TKDD", "JASA", "JRSSB", "Biometrika", "AoS"}
)

OVERLAP_FLAGS = (
    ("llm_control", "Model order / rule control"),
    ("shared_matching", "Shared simulated matching"),
    ("economic_return", "Economic return evaluated"),
    ("matched_fill", "Paired counterparty fill"),
)
ALLOWED_FLAG_VALUES = frozenset({"yes", "unclear", "not_located"})

PAPER_LABELS = {
    "140": r"SpotlightTrader \cite{p140}",
    "217": r"BacktestBench \cite{p217}",
    "233": r"MarketSim \cite{p233}",
    "261": r"TwinMarket \cite{p261}",
}

ADJUDICATION_SCHEMAS: dict[str, dict[str, object]] = {
    "conference_priority.csv": {
        "rows": 50,
        "key_cols": ("record", "stratum", "title", "year", "venue", "publication"),
        "response_cols": (
            "eligibility",
            "step",
            "form",
            "endpoint",
            "quantity_changes_unit_cost_or_fill",
            "later_market_state",
            "matched_other_execution",
            "llm_control",
            "shared_matching",
            "economic_return",
            "matched_other_fill",
            "capital_verified",
            "net_cash_pnl_verified",
            "page_locators",
            "reviewer_code",
            "review_date",
        ),
        "nominal_fields": (
            "eligibility",
            "step",
            "form",
            "endpoint",
            "quantity_changes_unit_cost_or_fill",
            "later_market_state",
            "matched_other_execution",
            "llm_control",
            "shared_matching",
            "economic_return",
            "matched_other_fill",
            "capital_verified",
            "net_cash_pnl_verified",
        ),
    },
    "screen.csv": {
        "rows": 266,
        "key_cols": ("record", "title", "year", "venue", "publication", "doi"),
        "response_cols": (
            "title_decision",
            "retrieval",
            "version_url",
            "eligibility",
            "exclusion_reason",
            "role",
            "step",
            "form",
            "endpoint",
            "quantity_changes_unit_cost_or_fill",
            "later_market_state",
            "matched_other_execution",
            "feedback_evidence_pages",
            "llm_control",
            "fixed_allocator",
            "shared_matching",
            "economic_return",
            "matched_other_fill",
            "overlap_pages_and_rationale",
            "capital",
            "net_cash_pnl",
            "incident_retest",
            "pages",
            "team",
            "prior_finance",
            "identity_evidence",
            "reviewer_code",
            "review_date",
        ),
        "nominal_fields": (
            "title_decision",
            "retrieval",
            "eligibility",
            "role",
            "step",
            "form",
            "endpoint",
            "quantity_changes_unit_cost_or_fill",
            "later_market_state",
            "matched_other_execution",
            "llm_control",
            "fixed_allocator",
            "shared_matching",
            "economic_return",
            "matched_other_fill",
            "capital",
            "net_cash_pnl",
            "incident_retest",
            "team",
            "prior_finance",
        ),
    },
    "context.csv": {
        "rows": 70,
        "key_cols": ("group", "record", "title", "publication", "doi"),
        "response_cols": (
            "evidence_depth",
            "decision",
            "page_locator",
            "reason",
            "reviewer_code",
            "review_date",
        ),
        "nominal_fields": ("evidence_depth", "decision"),
    },
    "metrics.csv": {
        "rows": 20,
        "key_cols": ("check", "inputs", "task"),
        "response_cols": (
            "independent_result",
            "unit",
            "denominator",
            "method_or_script",
            "discrepancy",
            "reviewer_code",
            "review_date",
        ),
        "nominal_fields": (),
    },
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_delimited(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    delimiter = "|" if path.suffix == ".psv" else ","
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        require(reader.fieldnames is not None, f"Empty header in {path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    for idx, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"Malformed row {path}:{idx}")
    return fieldnames, rows


def _paired_clean(
    a: Sequence[str | None],
    b: Sequence[str | None],
) -> list[tuple[str, str]]:
    require(len(a) == len(b), f"Rater sequence lengths differ: {len(a)} vs {len(b)}")
    pairs: list[tuple[str, str]] = []
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        sx, sy = str(x).strip(), str(y).strip()
        if sx and sy:
            pairs.append((sx, sy))
    return pairs


def cohens_kappa(a: Sequence[str | None], b: Sequence[str | None]) -> float | None:
    """Exact unweighted nominal Cohen's kappa for two raters.

    Returns None when no paired non-missing observations exist or when both
    raters assign the exact same single category to every item (p_e == 1,
    degenerate 0/0 denominator).
    """
    pairs = _paired_clean(a, b)
    n = len(pairs)
    if n == 0:
        return None
    agree = sum(x == y for x, y in pairs)
    p_o = Fraction(agree, n)
    counts_a = Counter(x for x, _ in pairs)
    counts_b = Counter(y for _, y in pairs)
    categories = set(counts_a) | set(counts_b)
    p_e = sum((Fraction(counts_a[k] * counts_b[k], n * n) for k in categories), Fraction(0))
    if p_e == 1:
        return None
    return float((p_o - p_e) / (1 - p_e))


def krippendorff_alpha_nominal(
    a: Sequence[str | None],
    b: Sequence[str | None],
) -> float | None:
    """Exact nominal Krippendorff's alpha for two raters.

    Uses Krippendorff's coincidence-matrix formulation over pairable units
    (units with two non-missing ratings). Returns None when no pairable units
    exist or when all ratings across both raters fall in a single category
    (expected disagreement D_e == 0).
    """
    pairs = _paired_clean(a, b)
    n_units = len(pairs)
    if n_units == 0:
        return None
    n_vals = 2 * n_units
    disagree = sum(x != y for x, y in pairs)
    d_o = Fraction(disagree, n_units)
    totals = Counter(x for x, _ in pairs) + Counter(y for _, y in pairs)
    sum_sq = sum(cnt * cnt for cnt in totals.values())
    d_e = Fraction(n_vals * n_vals - sum_sq, n_vals * (n_vals - 1))
    if d_e == 0:
        return None
    return float(1 - d_o / d_e)


def summarize_pair(
    a: Sequence[str | None],
    b: Sequence[str | None],
    item_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    require(len(a) == len(b), f"Rater lengths differ: {len(a)} vs {len(b)}")
    if item_ids is not None:
        require(len(item_ids) == len(a), "item_ids length must match rater sequences")

    pairs: list[tuple[str, str]] = []
    discrepancies: list[tuple[str, str, str]] = []
    for idx, (x, y) in enumerate(zip(a, b)):
        if x is None or y is None:
            continue
        sx, sy = str(x).strip(), str(y).strip()
        if not sx or not sy:
            continue
        pairs.append((sx, sy))
        if sx != sy:
            label = item_ids[idx] if item_ids is not None else str(idx)
            discrepancies.append((label, sx, sy))

    n = len(pairs)
    agree = sum(x == y for x, y in pairs)
    kappa = cohens_kappa(a, b)
    alpha = krippendorff_alpha_nominal(a, b)
    pct_agree = 100.0 * agree / n if n else None
    all_cats = set(x for x, _ in pairs) | set(y for _, y in pairs)
    degenerate = n > 0 and len(all_cats) == 1
    return {
        "n": n,
        "agree": agree,
        "disagree": n - agree,
        "pct_agreement": pct_agree,
        "kappa": kappa,
        "alpha": alpha,
        "degenerate": degenerate,
        "dist_a": dict(Counter(x for x, _ in pairs)),
        "dist_b": dict(Counter(y for _, y in pairs)),
        "discrepancies": discrepancies,
    }


def fmt_stat(val: float | None, digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def fmt_stat_tex(val: float | None, digits: int = 3) -> str:
    return r"\mathrm{n/a}" if val is None else f"{val:.{digits}f}"


def evaluate_agent_crosscode(data_dir: Path = DATA) -> dict[str, object]:
    """Compare primary overlap_audit.psv vs blinded second-pass agent_crosscode.psv."""
    _, ov_rows = read_delimited(data_dir / "overlap_audit.psv")
    _, xc_rows = read_delimited(data_dir / "agent_crosscode.psv")

    ov = {r["id"]: r for r in ov_rows}
    xc = {r["id"]: r for r in xc_rows}
    require(len(ov) == 15 and set(ov) == set(xc), "Expected 15 aligned nested agent reports")

    ids = sorted(ov, key=int)
    for pid in ids:
        require(
            ov[pid]["text_sha256"] == xc[pid]["text_sha256"],
            f"PDF text SHA-256 mismatch on report {pid}",
        )
        require(
            ov[pid]["human_adjudication"] == "pending"
            and xc[pid]["human_adjudication"] == "pending",
            f"Unexpected human_adjudication status on report {pid}",
        )

    per_flag: dict[str, dict[str, object]] = {}
    pooled_a: list[str] = []
    pooled_b: list[str] = []
    pooled_ids: list[str] = []

    for flag, label in OVERLAP_FLAGS:
        vals_a = [ov[pid][flag] for pid in ids]
        vals_b = [xc[pid][flag] for pid in ids]
        require(set(vals_a) <= ALLOWED_FLAG_VALUES, f"Unexpected primary value in {flag}")
        require(set(vals_b) <= ALLOWED_FLAG_VALUES, f"Unexpected crosscode value in {flag}")
        summary = summarize_pair(vals_a, vals_b, item_ids=ids)
        summary["label"] = label
        per_flag[flag] = summary
        pooled_a.extend(vals_a)
        pooled_b.extend(vals_b)
        pooled_ids.extend(f"{pid}:{flag}" for pid in ids)

    pooled = summarize_pair(pooled_a, pooled_b, item_ids=pooled_ids)
    require(pooled["n"] == 60, f"Expected 60 cells, got {pooled['n']}")
    return {
        "ids": ids,
        "pooled": pooled,
        "per_flag": per_flag,
    }


def verify_adjudication_kit(data_dir: Path = DATA) -> dict[str, object]:
    """Verify exact schemas and blank pending status of data/adjudication/*.csv."""
    adj_dir = data_dir / "adjudication"
    files: dict[str, dict[str, object]] = {}
    total_items = 0
    total_filled_rows = 0
    total_filled_cells = 0

    for filename, spec in ADJUDICATION_SCHEMAS.items():
        path = adj_dir / filename
        fieldnames, rows = read_delimited(path)
        key_cols = tuple(spec["key_cols"])
        response_cols = tuple(spec["response_cols"])
        expected_cols = list(key_cols + response_cols)
        require(
            fieldnames == expected_cols,
            f"Schema mismatch in adjudication/{filename}: {fieldnames} != {expected_cols}",
        )
        require(
            len(rows) == spec["rows"],
            f"Expected {spec['rows']} rows in adjudication/{filename}, got {len(rows)}",
        )
        filled_cells = 0
        filled_rows = 0
        for row in rows:
            non_empty = sum(1 for col in response_cols if row[col].strip() != "")
            filled_cells += non_empty
            if non_empty:
                filled_rows += 1
        require(
            filled_cells == 0,
            f"Archived template adjudication/{filename} has {filled_cells} non-blank cells",
        )

        extra: dict[str, object] = {}
        if filename == "screen.csv":
            extra["conference_rows"] = sum(r["venue"] in CONFERENCES for r in rows)
            extra["journal_rows"] = sum(r["venue"] in JOURNALS for r in rows)
            require(
                extra["conference_rows"] == 214 and extra["journal_rows"] == 52,
                "Unexpected conference/journal row split in adjudication/screen.csv",
            )
        elif filename == "context.csv":
            extra["groups"] = dict(Counter(r["group"] for r in rows))
            require(
                extra["groups"] == {"nlp_evidence": 18, "venue_evidence": 26, "rescan_hits": 26},
                "Unexpected group counts in adjudication/context.csv",
            )

        files[filename] = {
            "rows": len(rows),
            "key_cols": len(key_cols),
            "response_cols": len(response_cols),
            "filled_rows": filled_rows,
            "filled_cells": filled_cells,
            "status": "blank_pending" if filled_cells == 0 else "populated",
            **extra,
        }
        total_items += len(rows)
        total_filled_rows += filled_rows
        total_filled_cells += filled_cells

    require(total_items == 406, f"Expected 406 total adjudication items (70 priority + 336 archive), got {total_items}")
    priority_items = int(files["conference_priority.csv"]["rows"]) + int(files["metrics.csv"]["rows"])
    priority_filled = int(files["conference_priority.csv"]["filled_rows"]) + int(files["metrics.csv"]["filled_rows"])
    return {
        "files": files,
        "priority_items": priority_items,
        "priority_filled_rows": priority_filled,
        "total_items": total_items,
        "total_filled_rows": total_filled_rows,
        "total_filled_cells": total_filled_cells,
        "status": "pending",
    }


def evaluate_human_raters(
    rater_a_path: Path,
    rater_b_path: Path,
    fields: Sequence[str] | None = None,
    conference_only: bool = False,
) -> dict[str, object]:
    """Compute nominal human IRR between two completed adjudication CSV copies."""
    cols_a, rows_a = read_delimited(rater_a_path)
    cols_b, rows_b = read_delimited(rater_b_path)
    require(cols_a == cols_b, "Rater A and Rater B CSV headers do not match")

    schema_name = None
    for candidate, spec in ADJUDICATION_SCHEMAS.items():
        expected = list(tuple(spec["key_cols"]) + tuple(spec["response_cols"]))
        if cols_a == expected:
            schema_name = candidate
            break
    require(
        schema_name in {"conference_priority.csv", "screen.csv", "context.csv"},
        "Human IRR supports completed copies of adjudication/{conference_priority,screen,context}.csv",
    )

    by_a = {r["record"]: r for r in rows_a}
    by_b = {r["record"]: r for r in rows_b}
    require(
        len(by_a) == len(rows_a) and len(by_b) == len(rows_b) and set(by_a) == set(by_b),
        "Rater files must contain identical unique record IDs",
    )

    record_ids = sorted(by_a)
    if conference_only:
        require(schema_name == "screen.csv", "--conference-only applies only to screen.csv")
        record_ids = [rid for rid in record_ids if by_a[rid]["venue"] in CONFERENCES]

    default_fields = tuple(ADJUDICATION_SCHEMAS[schema_name]["nominal_fields"])
    target_fields = tuple(fields) if fields else default_fields
    for field in target_fields:
        require(field in cols_a, f"Unknown field requested for IRR: {field}")

    codes_a = {by_a[rid]["reviewer_code"].strip() for rid in record_ids if by_a[rid]["reviewer_code"].strip()}
    codes_b = {by_b[rid]["reviewer_code"].strip() for rid in record_ids if by_b[rid]["reviewer_code"].strip()}
    dates_a = {by_a[rid]["review_date"].strip() for rid in record_ids if by_a[rid]["review_date"].strip()}
    dates_b = {by_b[rid]["review_date"].strip() for rid in record_ids if by_b[rid]["review_date"].strip()}
    require(bool(codes_a) and bool(codes_b), "Both raters must populate reviewer_code")
    require(bool(dates_a) and bool(dates_b), "Both raters must populate review_date")
    require(
        codes_a.isdisjoint(codes_b),
        f"Rater A and Rater B share reviewer_code(s): {sorted(codes_a & codes_b)}",
    )

    per_field: dict[str, dict[str, object]] = {}
    pooled_a: list[str] = []
    pooled_b: list[str] = []
    pooled_ids: list[str] = []
    completed_records: set[str] = set()

    for field in target_fields:
        vals_a = [by_a[rid][field] for rid in record_ids]
        vals_b = [by_b[rid][field] for rid in record_ids]
        summary = summarize_pair(vals_a, vals_b, item_ids=record_ids)
        per_field[field] = summary
        for rid, va, vb in zip(record_ids, vals_a, vals_b):
            sa, sb = va.strip(), vb.strip()
            if sa and sb:
                completed_records.add(rid)
                pooled_a.append(sa)
                pooled_b.append(sb)
                pooled_ids.append(f"{rid}:{field}")

    pooled = summarize_pair(pooled_a, pooled_b, item_ids=pooled_ids)
    require(pooled["n"] > 0, "No paired completed nominal entries found across rater files")

    return {
        "schema": schema_name,
        "conference_only": conference_only,
        "records_in_scope": len(record_ids),
        "completed_records": len(completed_records),
        "raters_a": sorted(codes_a),
        "raters_b": sorted(codes_b),
        "per_field": per_field,
        "pooled": pooled,
    }


def collect_audit_sweeps(data_dir: Path = DATA) -> dict[str, object]:
    """Collect exact unmarked full-text sweep and bibliographic check statistics."""
    _, scr_rows = read_delimited(data_dir / "screening.csv")
    _, fts_rows = read_delimited(data_dir / "full_text_screen.csv")
    _, unm_rows = read_delimited(data_dir / "unmarked_audit.psv")
    _, bib_rows = read_delimited(data_dir / "bibliographic_checks.csv")

    venue_by_id = {r["id"]: r["venue"] for r in scr_rows}
    fts_by_id = {r["id"]: r for r in fts_rows}

    unm_conf = [r for r in unm_rows if venue_by_id[r["id"]] in CONFERENCES]
    unm_jour = [r for r in unm_rows if venue_by_id[r["id"]] in JOURNALS]
    require(len(unm_rows) == 49 and len(unm_conf) == 45 and len(unm_jour) == 4,
            "Unexpected unmarked_audit conference/journal split")
    require(all(r["decision"] == "outside" for r in unm_jour),
            "Expected all moved journal unmarked reports to be outside")

    conf_decisions = Counter(r["decision"] for r in unm_conf)
    possible_ids = [r["id"] for r in unm_conf if r["decision"] in {"possible", "unclear"}]
    require(possible_ids == ["140"], f"Unexpected unmarked possible IDs: {possible_ids}")

    conf_pages = sum(int(fts_by_id[r["id"]]["pages"]) for r in unm_conf)
    all_pages = sum(int(fts_by_id[r["id"]]["pages"]) for r in unm_rows)

    bib_conf = [r for r in bib_rows if r["venue"] in CONFERENCES]
    bib_jour = [r for r in bib_rows if r["venue"] in JOURNALS]
    require(len(bib_rows) == 29 and len(bib_conf) == 27 and len(bib_jour) == 2,
            "Unexpected bibliographic_checks conference/journal split")
    bib_conf_status = Counter(r["status"] for r in bib_conf)
    bib_all_status = Counter(r["status"] for r in bib_rows)
    title_ok_conf = sum(r["title_match"] in {"exact", "whitespace_only"} for r in bib_conf)
    retractions = sum(
        r["updates"] not in {"none_indicated_in_crossref", "unavailable"} for r in bib_rows
    )
    require(title_ok_conf == len(bib_conf) and retractions == 0,
            "Unexpected title mismatch or retraction notice in bibliographic_checks.csv")

    return {
        "unmarked": {
            "conf_n": len(unm_conf),
            "all_n": len(unm_rows),
            "jour_n": len(unm_jour),
            "conf_pages": conf_pages,
            "all_pages": all_pages,
            "conf_decisions": dict(conf_decisions),
            "possible_ids": possible_ids,
        },
        "bibliographic": {
            "conf_n": len(bib_conf),
            "all_n": len(bib_rows),
            "jour_n": len(bib_jour),
            "conf_verified": bib_conf_status["verified"],
            "conf_review": bib_conf_status["review"],
            "all_verified": bib_all_status["verified"],
            "all_review": bib_all_status["review"],
            "title_ok_conf": title_ok_conf,
            "retractions": retractions,
        },
    }


def build_audit_protocol_tex(
    data_dir: Path = DATA,
    human_summary: dict[str, object] | None = None,
) -> list[str]:
    """Build 5-column (lrrll) LaTeX tabular rows for generated/study1_audit_protocol.tex."""
    cc = evaluate_agent_crosscode(data_dir)
    kit = verify_adjudication_kit(data_dir)
    sweeps = collect_audit_sweeps(data_dir)

    pooled = cc["pooled"]
    per_flag = cc["per_flag"]
    unm = sweeps["unmarked"]
    bib = sweeps["bibliographic"]
    kit_files = kit["files"]

    # Identify exact single discrepancy for transparent reporting.
    ctrl_diffs = per_flag["llm_control"]["discrepancies"]
    require(
        ctrl_diffs == [("217", "unclear", "not_located")],
        f"Unexpected dual-pass discrepancy set: {ctrl_diffs}",
    )
    disc_id, disc_a, disc_b = ctrl_diffs[0]
    disc_label = PAPER_LABELS.get(disc_id, f"report {disc_id}")
    disc_a_tex = disc_a.replace("_", " ")
    disc_b_tex = disc_b.replace("_", " ")

    lines = [
        "% Columns (lrrll): Audit layer & Scope & Agreement / pass & Reliability / metric & Resolution / status",
        r"\multicolumn{5}{@{}l}{\textit{Panel A: Blinded dual-pass agent coding ($A=15$ reports $\times$ 4 flags; primary vs.\ blinded second-pass AI coder)}} \\",
        (
            f"Pooled agent flags (4 $\\times$ 15) & {pooled['n']} cells & "
            f"{pooled['agree']}/{pooled['n']} ({pooled['pct_agreement']:.1f}\\%) & "
            f"$\\kappa={fmt_stat_tex(pooled['kappa'])}$, $\\alpha={fmt_stat_tex(pooled['alpha'])}$ & "
            f"1 discrepancy: {disc_label} retained as \\textit{{{disc_a_tex}}} \\\\"
        ),
    ]

    flag_notes = {
        "llm_control": f"{disc_label}: {disc_a_tex} vs.\\ {disc_b_tex}",
        "shared_matching": (
            f"{per_flag['shared_matching']['dist_a'].get('yes', 0)} positive "
            f"({PAPER_LABELS['233']}, {PAPER_LABELS['261']})"
        ),
        "economic_return": (
            f"{per_flag['economic_return']['dist_a'].get('yes', 0)} positive, "
            f"{per_flag['economic_return']['dist_a'].get('not_located', 0)} not located"
        ),
        "matched_fill": (
            f"All {per_flag['matched_fill']['n']} not located (degenerate single class)"
        ),
    }

    for flag, label in OVERLAP_FLAGS:
        s = per_flag[flag]
        lines.append(
            f"\\quad {label} & {s['n']} & "
            f"{s['agree']}/{s['n']} ({s['pct_agreement']:.1f}\\%) & "
            f"$\\kappa={fmt_stat_tex(s['kappa'])}$, $\\alpha={fmt_stat_tex(s['alpha'])}$ & "
            f"{flag_notes[flag]} \\\\"
        )

    pos_label = ", ".join(PAPER_LABELS.get(i, f"report {i}") for i in unm["possible_ids"])
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{Panel B: Full-text verification sweeps \& independent human adjudication kit}} \\",
            (
                f"Full-text unmarked sweep & {unm['conf_n']} ({unm['all_n']}) & "
                f"{unm['conf_n']}/{unm['conf_n']} (100.0\\%) & "
                f"{unm['conf_pages']} ({unm['all_pages']}) PDF pp. & "
                f"{unm['conf_decisions'].get('outside', 0)} outside, "
                f"{unm['conf_decisions'].get('near_miss', 0)} near-miss, "
                f"{unm['conf_decisions'].get('possible', 0)} possible ({pos_label}); "
                f"+{unm['jour_n']} moved journals outside \\\\"
            ),
            (
                f"Bibliographic DOI / title check & {bib['conf_n']} ({bib['all_n']}) & "
                f"{bib['title_ok_conf']}/{bib['conf_n']} (100.0\\%) & "
                f"{bib['conf_verified']} verified, {bib['conf_review']} review & "
                f"{bib['retractions']} retractions/errata; +{bib['jour_n']} moved TKDE print-year review \\\\"
            ),
        ]
    )

    if human_summary is None:
        n_pri = kit_files["conference_priority.csv"]["rows"]
        n_met = kit_files["metrics.csv"]["rows"]
        pri_tot = kit["priority_items"]
        pri_filled = kit["priority_filled_rows"]
        lines.append(
            f"Independent human adjudication & {pri_tot} priority & "
            f"{pri_filled}/{pri_tot} (0.0\\%) & Pending (blank kit) & "
            f"6-conference kit ({n_pri} reports incl.\\ all 17 agents + {n_met} metrics; archive 356 retained); IRR CLI ready \\\\"
        )
    else:
        hp = human_summary["pooled"]
        lines.append(
            f"Independent human adjudication & {hp['n']} cells & "
            f"{hp['agree']}/{hp['n']} ({hp['pct_agreement']:.1f}\\%) & "
            f"$\\kappa={fmt_stat_tex(hp['kappa'])}$, $\\alpha={fmt_stat_tex(hp['alpha'])}$ & "
            f"{human_summary['completed_records']}/{human_summary['records_in_scope']} records "
            f"({', '.join(human_summary['raters_a'])} vs.\\ {', '.join(human_summary['raters_b'])}) \\\\"
        )

    return lines


def write_audit_protocol_tex(
    out_path: Path = GEN / "study1_audit_protocol.tex",
    data_dir: Path = DATA,
    human_summary: dict[str, object] | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = build_audit_protocol_tex(data_dir=data_dir, human_summary=human_summary)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def print_report(
    cc: dict[str, object],
    kit: dict[str, object],
    human_summary: dict[str, object] | None = None,
) -> None:
    print("=== BLINDED DUAL-PASS AGENT CODING (overlap_audit vs agent_crosscode) ===")
    print("Flag                 | Agree     |   Pct  |  Kappa  |  Alpha  | Notes")
    for flag, _ in OVERLAP_FLAGS:
        s = cc["per_flag"][flag]
        note = (
            "degenerate single class (all not_located)"
            if s["degenerate"]
            else f"diffs={s['discrepancies']}" if s["discrepancies"] else "exact match"
        )
        print(
            f"{flag:20s} | {s['agree']:2d}/{s['n']:<2d}     | {s['pct_agreement']:5.1f}% | "
            f"{fmt_stat(s['kappa'], 4):>7s} | {fmt_stat(s['alpha'], 4):>7s} | {note}"
        )
    p = cc["pooled"]
    print(
        f"{'POOLED (60 cells)':20s} | {p['agree']:2d}/{p['n']:<2d}     | {p['pct_agreement']:5.1f}% | "
        f"{fmt_stat(p['kappa'], 4):>7s} | {fmt_stat(p['alpha'], 4):>7s} | "
        f"1 discrepancy: p217 BacktestBench llm_control (unclear vs not_located)"
    )

    print("\n=== ADJUDICATION KIT VERIFICATION (data/adjudication/) ===")
    for name, info in kit["files"].items():
        extra = ""
        if name == "screen.csv":
            extra = f" (conf={info['conference_rows']}, journal={info['journal_rows']})"
        elif name == "context.csv":
            extra = f" {info['groups']}"
        print(
            f"  {name:12s}: {info['rows']:3d} rows{extra}, "
            f"{info['response_cols']:2d} response cols, "
            f"{info['filled_cells']} filled cells -> {info['status']}"
        )
    print(
        f"  Total: {kit['total_items']} items, {kit['total_filled_rows']} filled rows "
        f"-> human adjudication {kit['status'].upper()} (no human claims fabricated)."
    )

    if human_summary is not None:
        print("\n=== INDEPENDENT HUMAN ADJUDICATION IRR ===")
        print(
            f"Schema: {human_summary['schema']} | Raters: {human_summary['raters_a']} "
            f"vs {human_summary['raters_b']} | Records: "
            f"{human_summary['completed_records']}/{human_summary['records_in_scope']}"
        )
        for field, s in human_summary["per_field"].items():
            if s["n"] == 0:
                continue
            print(
                f"  {field:34s}: {s['agree']:3d}/{s['n']:<3d} ({s['pct_agreement']:5.1f}%) | "
                f"kappa={fmt_stat(s['kappa'], 4):>7s} | alpha={fmt_stat(s['alpha'], 4):>7s}"
            )
        hp = human_summary["pooled"]
        print(
            f"  {'POOLED HUMAN CELLS':34s}: {hp['agree']:3d}/{hp['n']:<3d} ({hp['pct_agreement']:5.1f}%) | "
            f"kappa={fmt_stat(hp['kappa'], 4):>7s} | alpha={fmt_stat(hp['alpha'], 4):>7s}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rater-a", type=Path, help="Completed adjudication CSV from human rater A")
    parser.add_argument("--rater-b", type=Path, help="Completed adjudication CSV from human rater B")
    parser.add_argument(
        "--fields",
        help="Comma-separated nominal columns to score for --rater-a/--rater-b",
    )
    parser.add_argument(
        "--conference-only",
        action="store_true",
        help="Restrict screen.csv human IRR to the 6 flagship conferences",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=GEN / "study1_audit_protocol.tex",
        help="Output path when regenerating study1_audit_protocol.tex",
    )
    parser.add_argument(
        "--write-tex",
        action="store_true",
        help="Write generated/study1_audit_protocol.tex even without --rater-a/--rater-b",
    )
    parser.add_argument(
        "--no-write-tex",
        action="store_true",
        help="Do not write study1_audit_protocol.tex when running --rater-a/--rater-b",
    )
    args = parser.parse_args(argv)

    require(
        (args.rater_a is None) == (args.rater_b is None),
        "Provide both --rater-a and --rater-b together",
    )

    cc = evaluate_agent_crosscode(DATA)
    kit = verify_adjudication_kit(DATA)
    human_summary = None
    if args.rater_a is not None and args.rater_b is not None:
        field_list = [f.strip() for f in args.fields.split(",") if f.strip()] if args.fields else None
        human_summary = evaluate_human_raters(
            args.rater_a,
            args.rater_b,
            fields=field_list,
            conference_only=args.conference_only,
        )

    print_report(cc, kit, human_summary)

    should_write = (human_summary is not None and not args.no_write_tex) or args.write_tex
    if should_write:
        written = write_audit_protocol_tex(
            out_path=args.out,
            data_dir=DATA,
            human_summary=human_summary,
        )
        print(f"\nWrote {written.relative_to(ROOT) if written.is_relative_to(ROOT) else written}")


if __name__ == "__main__":
    main()
