"""Deterministic offline synthesis of the frozen review records.

Reads the frozen CSV/PSV review artifacts, validates cross-table integrity,
prints verified synthesis summaries (a)-(e) plus RQ3/missing-data diagnostics,
and writes four LaTeX tabular row fragments under generated/:

- generated/review_trends.tex      (9 cols: lrrrrrrrr)
- generated/usability_ladder.tex   (7 cols: lrrrrrr)
- generated/feedback_crosstab.tex  (7 cols: lrrrrrr)
- generated/cohort_guide.tex       (5 cols: llrll)

Standard library only; offline; deterministic; never alters raw review files.
"""

from collections import Counter, defaultdict
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GEN = ROOT / "generated"

YEARS = ("2023", "2024", "2025", "2026")
VENUE_GROUPS = (
    ("AI", ("AAAI", "IJCAI", "AIJ", "JAIR")),
    ("ML", ("NeurIPS", "ICML", "ICLR", "JMLR")),
    ("DM", ("KDD", "TKDE", "TKDD")),
    ("Stats", ("AoS", "JASA", "JRSSB", "Biometrika")),
)
VENUE_TO_GROUP = {v: g for g, venues in VENUE_GROUPS for v in venues}
VENUE_GROUP_LABELS = {
    "AI": "AI (AAAI, IJCAI)",
    "ML": "ML (NeurIPS, ICML, ICLR)",
    "DM": "DM (KDD, TKDE)",
    "Stats": "Stats (AoS, JASA)",
}
CATALOG_KINDS = (
    ("data", "Data"),
    ("agent", "Agent"),
    ("benchmark", "Benchmark"),
    ("gym", "Gym / simulator"),
    ("platform", "Platform"),
)
SPDX_PERMISSIVE = {"MIT", "Apache-2.0"}

# Recovered-text endpoint classification verified from operations_audit.psv,
# unmarked_audit.psv, and local supplement extracts (8 texts total; 7 F/O/B, 1 N).
RECOVERED_ENDPOINTS = {
    "87": "B",
    "124": "B",
    "168": "O",
    "196": "N",
    "249": "O",
    "250": "B",
    "255": "B",
    "257": "B",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_table(relpath: str) -> list[dict[str, str]]:
    path = DATA / relpath
    delimiter = "|" if path.suffix == ".psv" else ","
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        rows = list(reader)
    for idx, row in enumerate(rows, 2):
        require(None not in row and None not in row.values(), f"Malformed row {relpath}:{idx}")
    return rows


def pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}\\%" if den else "---"


def fmt_cnt(num: int, den: int) -> str:
    return f"{num} ({pct(num, den)})" if den else "---"


def fmt_frac(num: int, den: int) -> str:
    return f"{num}/{den} ({pct(num, den)})" if den else "---"


def pct_plain(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "n/a"


def write_tex(filename: str, lines: list[str]) -> Path:
    GEN.mkdir(exist_ok=True)
    out = GEN / filename
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def affiliation_group(team: str) -> str:
    chars = set(team)
    if chars & {"F", "Q"}:
        return "Finance-linked"
    if "T" in chars:
        return "Tech, no F/Q"
    if team == "C":
        return "Computing only"
    if chars <= {"C", "N"}:
        return "Other known academic"
    return "Unresolved remainder"


def load_all() -> dict[str, list[dict[str, str]]]:
    tables = {
        "screening": read_table("screening.csv"),
        "evidence": read_table("evidence.csv"),
        "agent_evidence": read_table("agent_evidence.csv"),
        "full_text_screen": read_table("full_text_screen.csv"),
        "team_history": read_table("team_history.csv"),
        "team_eval": read_table("team_eval.csv"),
        "audit_cues": read_table("audit_cues.csv"),
        "resource_checks": read_table("resource_checks.csv"),
        "feedback_audit": read_table("feedback_audit.psv"),
        "overlap_audit": read_table("overlap_audit.psv"),
        "operations_audit": read_table("operations_audit.psv"),
        "unmarked_audit": read_table("unmarked_audit.psv"),
        "targeted_retrieval": read_table("targeted_retrieval.psv"),
        "catalog": read_table("qt_resources/catalog.csv"),
        "repository_checks": read_table("qt_resources/repository_checks.csv"),
        "nlp_evidence": read_table("nlp_evidence.csv"),
        "venue_evidence": read_table("venue_evidence.csv"),
        "recovered": read_table("recovered.csv"),
        "link_leads": read_table("link_leads.csv"),
    }
    validate_integrity(tables)
    return tables


def validate_integrity(t: dict[str, list[dict[str, str]]]) -> None:
    screening = t["screening"]
    evidence = t["evidence"]
    agents = t["agent_evidence"]
    fts = t["full_text_screen"]
    team_history = t["team_history"]
    team_eval = t["team_eval"]
    fb = t["feedback_audit"]
    ov = t["overlap_audit"]
    ops = t["operations_audit"]
    unm = t["unmarked_audit"]
    tgt = t["targeted_retrieval"]
    cat = t["catalog"]
    repos = t["repository_checks"]
    rec = t["recovered"]

    parent_ids = {r["id"] for r in evidence}
    agent_ids = {r["id"] for r in agents}
    rec_ids = {r["id"] for r in rec}
    fts_parent = {r["id"] for r in fts if r["pool"] == "parent"}
    fts_recovery = {r["id"] for r in fts if r["pool"] == "recovery"}

    require(len(screening) == 266, f"Expected 266 screening hits, got {len(screening)}")
    require(len(evidence) == 85 and len(parent_ids) == 85, "Expected 85 unique parent reports")
    require(len(agents) == 15 and len(agent_ids) == 15, "Expected 15 unique agent reports")
    require(fts_parent == parent_ids, "full_text_screen parent pool mismatch")
    require(fts_recovery == rec_ids and len(rec_ids) == 8, "Recovery pool mismatch")
    require(rec_ids == set(RECOVERED_ENDPOINTS), "Recovered endpoint map mismatch")
    require({r["id"] for r in team_history} == parent_ids, "team_history IDs mismatch")

    bxi_ids = {r["id"] for r in evidence if r["eval"] in {"B", "X", "I"}}
    require({r["id"] for r in fb} == bxi_ids and len(fb) == 63, "feedback_audit frame mismatch")
    require({r["id"] for r in ov} == agent_ids, "overlap_audit IDs mismatch")
    ops_nested = {r["id"] for r in ops if r["scope"] == "nested"}
    ops_comp = {r["id"] for r in ops if r["scope"] == "comparator"}
    require(ops_nested == agent_ids and ops_comp == {"66"}, "operations_audit scope mismatch")

    unmarked_fts = {r["id"] for r in fts if r["any_page"] == "0"}
    require({r["id"] for r in unm} == unmarked_fts and len(unm) == 49, "unmarked_audit mismatch")
    require(len(tgt) == 21, f"Expected 21 targeted_retrieval rows, got {len(tgt)}")
    require(len(t["nlp_evidence"]) == 18, "Expected 18 nlp_evidence rows")
    require(len(t["venue_evidence"]) == 26, "Expected 26 venue_evidence rows")
    require(len(cat) == 66 and len(repos) == 38, "Expected 66 catalog / 38 repository_checks")

    # Verify team_eval.csv matches evidence.csv exactly.
    eval_cols = list("NFOBXILA")
    by_grp = defaultdict(Counter)
    for r in evidence:
        by_grp[affiliation_group(r["team"])][r["eval"]] += 1
        by_grp["Total"][r["eval"]] += 1
    for row in team_eval:
        grp = row["group"]
        require(int(row["n"]) == sum(by_grp[grp].values()), f"team_eval total mismatch: {grp}")
        for col in eval_cols:
            require(int(row[col]) == by_grp[grp][col], f"team_eval cell mismatch: {grp}/{col}")


def summarize_trends(t: dict[str, list[dict[str, str]]]) -> list[str]:
    evidence = t["evidence"]
    agents = t["agent_evidence"]
    screening = t["screening"]

    def row_metrics(p_sub: list[dict[str, str]], a_sub: list[dict[str, str]]) -> tuple[int, ...]:
        steps = Counter(r["step"] for r in p_sub)
        forms = Counter(r["form"] for r in p_sub)
        evals = Counter(r["eval"] for r in p_sub)
        a_res = sum(a["form"] == "Resource" for a in a_sub)
        return (
            len(p_sub),
            forms["M"],
            forms["R"],
            steps["D"] + steps["V"],
            steps["S"] + steps["P"],
            steps["E"] + steps["R"],
            evals["F"] + evals["O"] + evals["B"],
            len(a_sub),
            a_res,
        )

    def format_row(label: str, vals: tuple[int, ...]) -> str:
        p_n, m_n, r_n, dv_n, sp_n, er_n, fob_n, a_n, ar_n = vals
        return (
            f"{label} & {p_n} & {m_n} & {r_n} & {dv_n} & {sp_n} & {er_n} & "
            f"{fob_n} & {a_n} ({ar_n}) \\\\"
        )

    tex = [
        "% Columns (lrrrrrrrr): Stratum & P & Method & Resource & D+V & S+P & E+R & F/O/B & A (Res.)",
        r"\multicolumn{9}{@{}l}{\textit{Panel A: Publication year (2023--2026)}} \\",
    ]
    print("=== (a) 2023-2026 TEMPORAL & VENUE-GROUP SYNTHESIS ===")
    print("Year  |  P |  M |  R | D+V | S+P | E+R | F/O/B |  A (Res)")
    for year in YEARS:
        p_sub = [r for r in evidence if r["year"] == year]
        a_sub = [a for a in agents if a["year"] == year]
        vals = row_metrics(p_sub, a_sub)
        p_n, m_n, r_n, dv_n, sp_n, er_n, fob_n, a_n, ar_n = vals
        print(
            f"{year}  | {p_n:2d} | {m_n:2d} | {r_n:2d} | {dv_n:3d} | {sp_n:3d} | "
            f"{er_n:3d} | {fob_n:5d} | {a_n:2d} ({ar_n})"
        )
        tex.append(format_row(year, vals))

    tot = row_metrics(evidence, agents)
    tex.append(r"\midrule")
    tex.append(r"\multicolumn{9}{@{}l}{\textit{Panel B: Venue discipline group}} \\")
    print("\nVenue | Hits | Sought | Miss |  P |  M |  R | D+V | S+P | E+R | F/O/B |  A (Res)")
    for grp, _ in VENUE_GROUPS:
        s_sub = [r for r in screening if VENUE_TO_GROUP[r["venue"]] == grp]
        s_sought = sum(r["status"] != "screen-out" for r in s_sub)
        s_miss = sum(r["status"] == "not retrieved" for r in s_sub)
        p_sub = [r for r in evidence if VENUE_TO_GROUP[r["venue"]] == grp]
        a_sub = [a for a in agents if VENUE_TO_GROUP[a["venue"]] == grp]
        vals = row_metrics(p_sub, a_sub)
        p_n, m_n, r_n, dv_n, sp_n, er_n, fob_n, a_n, ar_n = vals
        print(
            f"{grp:5s} | {len(s_sub):4d} | {s_sought:6d} | {s_miss:4d} | "
            f"{p_n:2d} | {m_n:2d} | {r_n:2d} | {dv_n:3d} | {sp_n:3d} | "
            f"{er_n:3d} | {fob_n:5d} | {a_n:2d} ({ar_n})"
        )
        tex.append(format_row(VENUE_GROUP_LABELS[grp], vals))

    tex.append(r"\midrule")
    tex.append(format_row("Total", tot))

    # Highlight key 2026 surge & zero-E/R checks.
    p2026 = row_metrics(
        [r for r in evidence if r["year"] == "2026"],
        [a for a in agents if a["year"] == "2026"],
    )
    require(p2026[7] == 10 and p2026[2] == 8 and p2026[5] == 0, "2026 surge invariant failed")
    print(
        f"2026 highlights: agents={p2026[7]}/15 ({pct_plain(p2026[7], 15)}), "
        f"agent resources={p2026[8]}/8 ({pct_plain(p2026[8], 8)}), "
        f"parent resources={p2026[2]}/15 ({pct_plain(p2026[2], 15)}), "
        f"parent E+R={p2026[5]} (down from 2/yr in 2023-2025)."
    )
    write_tex("review_trends.tex", tex)
    return tex


def summarize_usability(t: dict[str, list[dict[str, str]]]) -> list[str]:
    evidence = t["evidence"]
    agents = t["agent_evidence"]
    rc_rows = t["resource_checks"]
    cat = t["catalog"]
    repos = t["repository_checks"]
    links = t["link_leads"]

    parent_ids = {r["id"] for r in evidence}
    agent_ids = {r["id"] for r in agents}
    parent_agent_ids = agent_ids & parent_ids
    rec_agent_ids = agent_ids - parent_ids
    rc_ids = {r["id"] for r in rc_rows if r["status"] == "200"}
    repo_by_res = {r["resource"]: r for r in repos}
    link_parent_ids = {r["id"] for r in links if r["id"] in parent_ids}

    # Map p<id> -> checked repository row via catalog.csv.
    repo_by_pid: dict[str, dict[str, str]] = {}
    for item in cat:
        key = item["key"]
        if key.startswith("p") and key[1:].isdigit() and item["resource"] in repo_by_res:
            repo_by_pid[key[1:]] = repo_by_res[item["resource"]]

    def cohort_stats(ids: set[str]) -> tuple[int, int, int, int, int, int]:
        n = len(ids)
        rc_n = len(ids & rc_ids)
        pinned_ids = ids & set(repo_by_pid)
        pinned_n = len(pinned_ids)
        any_n = len((ids & rc_ids) | pinned_ids)
        spdx_n = sum(repo_by_pid[i]["license"] in SPDX_PERMISSIVE for i in pinned_ids)
        unlic_n = pinned_n - spdx_n
        return n, rc_n, pinned_n, any_n, spdx_n, unlic_n

    p_stats = cohort_stats(parent_ids)
    pa_stats = cohort_stats(parent_agent_ids)
    ra_stats = cohort_stats(rec_agent_ids)
    a_stats = cohort_stats(agent_ids)

    require(p_stats[1] == 13 and p_stats[2] == 15 and p_stats[3] == 19, "Parent usability mismatch")
    require(a_stats[1] == 5 and a_stats[2] == 9 and a_stats[4] == 3 and a_stats[5] == 6,
            "Agent usability/licensing mismatch")

    total_spdx = sum(r["license"] in SPDX_PERMISSIVE for r in repos)
    total_blank = sum(r["license"] == "" for r in repos)
    total_noassert = sum(r["license"] == "NOASSERTION" for r in repos)
    total_unlic = total_blank + total_noassert
    require(total_spdx == 19 and total_unlic == 19 and total_blank == 13 and total_noassert == 6,
            "Catalog licensing counts mismatch")

    added_agent_ids = sorted((agent_ids & set(repo_by_pid)) - rc_ids, key=int)
    rc_only_parent = sorted((parent_ids & rc_ids) - set(repo_by_pid), key=int)
    cat_only_parent = sorted((parent_ids & set(repo_by_pid)) - rc_ids, key=int)

    print("\n=== (b) UNIFIED USABILITY & LICENSING LADDER ===")
    print(f"Parent (n=85): link_leads={len(link_parent_ids)}/85 ({pct_plain(len(link_parent_ids), 85)}), "
          f"resource_checks HTTP-200={p_stats[1]}/85 ({pct_plain(p_stats[1], 85)}), "
          f"catalog pinned repos={p_stats[2]}/85 ({pct_plain(p_stats[2], 85)}), "
          f"union verified GitHub={p_stats[3]}/85 ({pct_plain(p_stats[3], 85)}; "
          f"rc-only={rc_only_parent}, catalog-only={cat_only_parent}), "
          f"SPDX={p_stats[4]}/{p_stats[2]}, unlicensed/NA={p_stats[5]}/{p_stats[2]}")
    print(f"Agents (n=15): parent-checked pages={a_stats[1]}/15 ({pct_plain(a_stats[1], 15)}) vs "
          f"verified GitHub repos={a_stats[2]}/15 ({pct_plain(a_stats[2], 15)}; "
          f"+4 added in repository_checks: {added_agent_ids}); "
          f"SPDX={a_stats[4]}/{a_stats[2]} ({pct_plain(a_stats[4], a_stats[2])}, all MIT), "
          f"unlicensed={a_stats[5]}/{a_stats[2]} ({pct_plain(a_stats[5], a_stats[2])}, all blank)")
    print(f"Full catalog (n=66): pinned repos={len(repos)}/66 ({pct_plain(len(repos), 66)}); "
          f"SPDX={total_spdx}/38 ({pct_plain(total_spdx, 38)}: "
          f"{sum(r['license']=='MIT' for r in repos)} MIT, "
          f"{sum(r['license']=='Apache-2.0' for r in repos)} Apache-2.0); "
          f"unlicensed/NA={total_unlic}/38 ({pct_plain(total_unlic, 38)}: "
          f"{total_blank} blank, {total_noassert} NOASSERTION)")

    tex = [
        "% Columns (lrrrrrr): Cohort & n & Parent page & Pinned repo & Any verified & SPDX license & Unlicensed / NA",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Review cohorts (reconciling parent checks with catalog repos)}} \\",
    ]
    for label, stats in (
        ("Parent corpus ($P$)", p_stats),
        (r"Parent agents ($A \cap P$)", pa_stats),
        (r"Recovered agents ($A \setminus P$)", ra_stats),
        ("All nested agents ($A$)", a_stats),
    ):
        n, rc_n, pin_n, any_n, spdx_n, unlic_n = stats
        tex.append(
            f"{label} & {n} & {fmt_cnt(rc_n, n)} & {fmt_cnt(pin_n, n)} & "
            f"{fmt_cnt(any_n, n)} & {fmt_frac(spdx_n, pin_n)} & {fmt_frac(unlic_n, pin_n)} \\\\"
        )

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{7}{@{}l}{\textit{Panel B: Software \& resource catalog ($E_{\mathrm{catalog}} = 66$)}} \\")
    for kind_key, kind_label in CATALOG_KINDS:
        sub = [item for item in cat if item["kind"] == kind_key]
        checked = [repo_by_res[item["resource"]] for item in sub if item["resource"] in repo_by_res]
        spdx_n = sum(r["license"] in SPDX_PERMISSIVE for r in checked)
        unlic_n = len(checked) - spdx_n
        print(f"  Catalog {kind_label:15s}: n={len(sub):2d}, pinned={len(checked):2d}, "
              f"SPDX={spdx_n}/{len(checked)}, unlic/NA={unlic_n}/{len(checked)}")
        tex.append(
            f"{kind_label} & {len(sub)} & --- & {fmt_cnt(len(checked), len(sub))} & "
            f"{fmt_cnt(len(checked), len(sub))} & {fmt_frac(spdx_n, len(checked))} & "
            f"{fmt_frac(unlic_n, len(checked))} \\\\"
        )
    tex.append(r"\midrule")
    tex.append(
        f"All catalog ($E_{{\\mathrm{{catalog}}}}$) & {len(cat)} & --- & "
        f"{fmt_cnt(len(repos), len(cat))} & {fmt_cnt(len(repos), len(cat))} & "
        f"{fmt_frac(total_spdx, len(repos))} & {fmt_frac(total_unlic, len(repos))} \\\\"
    )
    write_tex("usability_ladder.tex", tex)
    return tex


def summarize_feedback_and_rhetoric(t: dict[str, list[dict[str, str]]]) -> list[str]:
    evidence = t["evidence"]
    ev_by_id = {r["id"]: r for r in evidence}
    fb = t["feedback_audit"]
    fb_by_id = {r["id"]: r for r in fb}
    cues = t["audit_cues"]

    def fb_counts(rows: list[dict[str, str]]) -> tuple[int, int, int, int, int]:
        n = len(rows)
        oc_p = sum(r["own_cost_fill"] == "positive" for r in rows)
        oc_u = sum(r["own_cost_fill"] == "unclear" for r in rows)
        ms_p = sum(r["market_state"] == "positive" for r in rows)
        oe_p = sum(r["other_execution"] == "positive" for r in rows)
        return n, oc_p, oc_u, ms_p, oe_p

    step_form_groups = (
        ("Data / Simulator -- Resource", lambda e: e["step"] == "D" and e["form"] == "R"),
        ("Data / Simulator -- Method", lambda e: e["step"] == "D" and e["form"] == "M"),
        ("Signal -- Method", lambda e: e["step"] == "S" and e["form"] == "M"),
        ("Signal -- Resource / Insight", lambda e: e["step"] == "S" and e["form"] in {"R", "H"}),
        ("Portfolio -- Method", lambda e: e["step"] == "P" and e["form"] == "M"),
        ("Portfolio -- Theory", lambda e: e["step"] == "P" and e["form"] == "T"),
        ("Risk -- Method", lambda e: e["step"] == "R" and e["form"] == "M"),
        ("Execution -- Method", lambda e: e["step"] == "E" and e["form"] == "M"),
        ("Validation -- Benchmark / Metric", lambda e: e["step"] == "V"),
    )
    form_rollups = (
        ("All Resources", lambda e: e["form"] == "R"),
        ("All Methods", lambda e: e["form"] == "M"),
        ("Other Forms (metric, insight, theory)", lambda e: e["form"] in {"G", "H", "T"}),
        ("All feedback-audited ($P_{\\mathrm{fb}}$)", lambda _: True),
    )

    print("\n=== (c) STEP x FEEDBACK x FORM CROSS-TAB (n=63) ===")
    tex = [
        "% Columns (lrrrrrr): Stratum & n & Audited & Own cost (+) & Mkt state (+) & Other fill (+) & Online / acct",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Function $\times$ Form cells in $P_{\mathrm{fb}}$ ($n=63$ replay, mechanical-fill, or shared-book reports)}} \\",
    ]
    covered = 0
    for label, pred in step_form_groups:
        sub = [r for r in fb if pred(ev_by_id[r["id"]])]
        covered += len(sub)
        n, oc_p, oc_u, ms_p, oe_p = fb_counts(sub)
        print(f"  {label:50s}: n={n:2d} | own_cost={oc_p}/{n} (+{oc_u}?) | mkt_state={ms_p}/{n} | other={oe_p}/{n}")
        tex.append(
            f"{label} & {n} & {n} & {fmt_frac(oc_p, n)} & {fmt_frac(ms_p, n)} & "
            f"{fmt_frac(oe_p, n)} & --- \\\\"
        )
    require(covered == 63, f"Step x Form partition covered {covered}, expected 63")

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{7}{@{}l}{\textit{Panel B: Form rollups ($n=63$)}} \\")
    print("Form rollups (n=63):")
    for label, pred in form_rollups:
        sub = [r for r in fb if pred(ev_by_id[r["id"]])]
        n, oc_p, oc_u, ms_p, oe_p = fb_counts(sub)
        print(f"  {label:40s}: n={n:2d} | own_cost={oc_p}/{n} ({pct_plain(oc_p, n)}) | "
              f"mkt_state={ms_p}/{n} ({pct_plain(ms_p, n)}) | other={oe_p}/{n}")
        if label.startswith("All feedback"):
            tex.append(r"\midrule")
        tex.append(
            f"{label} & {n} & {n} & {fmt_frac(oc_p, n)} & {fmt_frac(ms_p, n)} & "
            f"{fmt_frac(oe_p, n)} & --- \\\\"
        )

    # Verify exact key findings for (c).
    res_rows = [r for r in fb if ev_by_id[r["id"]]["form"] == "R"]
    meth_rows = [r for r in fb if ev_by_id[r["id"]]["form"] == "M"]
    val_rows = [r for r in fb if ev_by_id[r["id"]]["step"] == "V"]
    require(len(res_rows) == 9 and fb_counts(res_rows)[1] == 3 and fb_counts(res_rows)[3] == 3,
            "Resources 3/9 invariant failed")
    require(len(meth_rows) == 49 and fb_counts(meth_rows)[3] == 1, "Methods 1/49 invariant failed")
    require(len(val_rows) == 5 and fb_counts(val_rows)[1] == 0 and fb_counts(val_rows)[3] == 0,
            "Validation 0/5 invariant failed")

    # (d) Rhetoric-vs-Evidence Gap strictly filtered to the 85 included parent reports.
    parent_ids = set(ev_by_id)
    dropped_cue_ids = sorted({r["id"] for r in cues} - parent_ids, key=int)
    by_dom: dict[str, set[str]] = defaultdict(set)
    for row in cues:
        if row["id"] in parent_ids:
            by_dom[row["domain"]].add(row["id"])

    print("\n=== (d) RHETORIC-VS-EVIDENCE GAP (audit_cues strictly filtered to P=85) ===")
    print(f"Excluded non-parent IDs removed from audit_cues.csv ({len(dropped_cue_ids)}): {dropped_cue_ids}")
    tex.append(r"\midrule")
    tex.append(
        r"\multicolumn{7}{@{}l}{\textit{Panel C: Lexical rhetoric cues vs.\ audited mechanisms "
        r"($P=85$ parent reports)}} \\"
    )
    domains = (
        ("Cost cues", by_dom["cost"]),
        ("Operational / live cues", by_dom["operational"]),
        ("Feedback / impact cues", by_dom["feedback"]),
        ("Temporal-control cues", by_dom["time"]),
        ("All included parent ($P$)", parent_ids),
    )
    for label, ids in domains:
        n = len(ids)
        audited = [fb_by_id[i] for i in sorted(ids, key=int) if i in fb_by_id]
        aud_n, oc_p, oc_u, ms_p, oe_p = fb_counts(audited)
        la_n = sum(ev_by_id[i]["eval"] in {"L", "A"} for i in ids)
        print(
            f"  {label:28s}: {n:2d}/85 | in_fb={aud_n:2d} | own_cost={oc_p}/{aud_n} ({pct_plain(oc_p, aud_n)}, +{oc_u}?) | "
            f"mkt_state={ms_p}/{aud_n} ({pct_plain(ms_p, aud_n)}) | other={oe_p}/{aud_n} | L/A={la_n}/{n} ({pct_plain(la_n, n)})"
        )
        if label.startswith("All included"):
            tex.append(r"\midrule")
        tex.append(
            f"{label} & {n} & {aud_n} & {fmt_frac(oc_p, aud_n)} & "
            f"{fmt_frac(ms_p, aud_n)} & {fmt_frac(oe_p, aud_n)} & {fmt_frac(la_n, n)} \\\\"
        )

    # Verify exact key invariants for (d).
    cost_fb = [fb_by_id[i] for i in by_dom["cost"] if i in fb_by_id]
    op_la = sum(ev_by_id[i]["eval"] in {"L", "A"} for i in by_dom["operational"])
    require(len(by_dom["cost"]) == 54 and len(cost_fb) == 46 and fb_counts(cost_fb)[1] == 6,
            "Cost rhetoric invariant failed")
    require(len(by_dom["operational"]) == 30 and op_la == 2, "Operational rhetoric invariant failed")

    write_tex("feedback_crosstab.tex", tex)
    return tex


def summarize_cohorts_and_bounds(t: dict[str, list[dict[str, str]]]) -> list[str]:
    screening = t["screening"]
    evidence = t["evidence"]
    agents = t["agent_evidence"]
    fts = t["full_text_screen"]
    team_history = t["team_history"]
    fb = t["feedback_audit"]
    ov = t["overlap_audit"]
    ops = t["operations_audit"]
    unm = t["unmarked_audit"]
    tgt = t["targeted_retrieval"]
    nlp = t["nlp_evidence"]
    venues = t["venue_evidence"]
    cat = t["catalog"]
    repos = t["repository_checks"]
    rec = t["recovered"]

    p_hits = len(screening)
    p_sought = sum(r["status"] != "screen-out" for r in screening)
    p_assessed = sum(r["status"] in {"included", "text excluded"} for r in screening)
    p_init_missing = sum(r["status"] == "not retrieved" for r in screening)
    p_n = len(evidence)
    p_fb = len(fb)
    a_screen = len(fts)
    a_unmarked = len(unm)
    a_n = len(agents)
    e_nlp = len(nlp)
    e_venues = len(venues)
    e_boundary = len(tgt)
    e_catalog = len(cat)
    rec_n = len(rec)
    still_missing = p_init_missing - rec_n

    require(
        (p_hits, p_sought, p_assessed, p_n, p_fb) == (266, 148, 93, 85, 63)
        and (a_screen, a_unmarked, a_n) == (93, 49, 15)
        and (e_nlp, e_venues, e_boundary, e_catalog) == (18, 26, 21, 66)
        and (p_init_missing, rec_n, still_missing) == (55, 8, 47),
        "Cohort denominator invariant failed",
    )

    # RQ3 author-history counts (parent 85, OpenAlex-checked parent agents 13, all agents 15).
    th_by_id = {r["id"]: r for r in team_history}
    parent_hist = Counter(r["history"] for r in team_history)
    ag13_hist = Counter(th_by_id[a["id"]]["history"] for a in agents if a["id"] in th_by_id)
    ag15_hist = Counter(a["history"] for a in agents)
    require(ag13_hist["Prior finance"] == 5 and ag15_hist["Prior finance"] == 6, "RQ3 agent count mismatch")

    # Tightened missing-data bound on 71/85 offline (F/O/B) parent reports.
    parent_fob = sum(r["eval"] in {"F", "O", "B"} for r in evidence)
    parent_n_theory = sum(r["eval"] == "N" for r in evidence)
    rec_fob = sum(v in {"F", "O", "B"} for v in RECOVERED_ENDPOINTS.values())
    rec_n_theory = sum(v == "N" for v in RECOVERED_ENDPOINTS.values())
    denom_all = p_n + p_init_missing  # 85 + 55 = 140
    require(parent_fob == 71 and parent_n_theory == 2 and rec_fob == 7 and rec_n_theory == 1 and denom_all == 140,
            "Missing-data bound invariant failed")

    # Overlap & operations summary for nested agents.
    ov_yes = {k: sum(r[k] == "yes" for r in ov) for k in ("llm_control", "shared_matching", "economic_return", "matched_fill")}
    ops_nested = [r for r in ops if r["scope"] == "nested"]
    ops_reconciled = sum(r["live_net_ledger"] == "reconciled" for r in ops_nested)
    ops_retested = sum(r["live_incident_chain"] == "remedy_retested" for r in ops_nested)

    print("\n=== (e) UNIFIED COHORT & DENOMINATOR MAP ===")
    rows = [
        (r"$P_{\mathrm{hits}}$", "Parent venue hits", p_hits,
         "Deduplicated 2023--2026 titles across 15 venues (118 screen-outs)"),
        (r"$P_{\mathrm{sought}}$", "Full texts sought", p_sought,
         "Qualified titles (55 initially unretrieved; 8 recovered, 47 remain)"),
        (r"$P_{\mathrm{assessed}}$", "Parent full texts assessed", p_assessed,
         "First-pass retrieved PDFs (8 text-level exclusions leave $P$)"),
        ("$P$", "Included parent corpus", p_n,
         "Primary parent chart (71/85 offline; 53/85 prior finance history)"),
        (r"$P_{\mathrm{fb}}$", "Parent feedback audit", p_fb,
         "All $P$ reports with offline replay (54), mechanical-fill (5), or shared-book (4) endpoints"),
        (r"$A_{\mathrm{screen}}$", "Agent full-text screen", a_screen,
         "$P$ (85) $+$ recovered texts (8); 29 early, 15 late-only, 49 unmarked"),
        (r"$A_{\mathrm{unmarked}}$", "Unmarked full-text audit", a_unmarked,
         "Zero-marker texts in $A_{\\mathrm{screen}}$ (46 parent, 3 recovery; 1 possible)"),
        ("$A$", "Included nested agents", a_n,
         r"13 parent $+$ 2 recovery (AlphaBench \cite{p249}, AlphaAgentEvo \cite{p255}); ops audit adds AlphaForge \cite{p66}"),
        (r"$E_{\mathrm{nlp}}$", "ACL Anthology comparison", e_nlp,
         "2024--2026 NLP finance/trading agent reports outside parent venues"),
        (r"$E_{\mathrm{venues}}$", "Adjacent venues comparison", e_venues,
         "OR/MS, WWW, WSDM, ICAIF, TACL and IEEE TBD comparison reports"),
        (r"$E_{\mathrm{boundary}}$", "Targeted boundary retrieval", e_boundary,
         "12 marker, 8 expanded and 1 purposive check across unretrieved/rescan leads"),
        (r"$E_{\mathrm{catalog}}$", "Software \\& resource catalog", e_catalog,
         f"Curated tools, benchmarks and gyms ({len(repos)} commit-pinned GitHub repos)"),
    ]
    for sym, name, cnt, note in rows:
        print(f"  {sym:24s} | {name:28s} | {cnt:3d} | {note}")

    print("\n=== SUPPLEMENTARY DIAGNOSTICS (RQ3, OVERLAP/OPS, MISSING-DATA BOUNDS) ===")
    print(f"RQ3 parent (n=85): Prior finance={parent_hist['Prior finance']}/85, "
          f"Pure tech proxy={parent_hist['Pure tech proxy']}/85, Unresolved={parent_hist['Unresolved']}/85")
    print(f"RQ3 OpenAlex-checked parent agents (n=13): Prior finance={ag13_hist['Prior finance']}/13 "
          f"({pct_plain(ag13_hist['Prior finance'], 13)}), Unresolved={ag13_hist['Unresolved']}/13, Proxy=0/13")
    print(f"RQ3 all nested agents (n=15): Prior finance={ag15_hist['Prior finance']}/15 "
          f"({pct_plain(ag15_hist['Prior finance'], 15)}; adds p255 via p172 byline), "
          f"Unresolved={ag15_hist['Unresolved']}/15 (adds p249), Proxy=0/15")
    print(f"Nested agent overlap (n=15): {ov_yes} | ops live_net_ledger reconciled={ops_reconciled}/15, "
          f"live_incident_chain retested={ops_retested}/15")
    print(f"Missing-data bound on offline F/O/B (observed {parent_fob}/85 = {pct_plain(parent_fob, 85)}):")
    print(f"  Initial (55 missing arbitrary, denom=140): "
          f"{parent_fob}/{denom_all} ({pct_plain(parent_fob, denom_all)}) to "
          f"{parent_fob + p_init_missing}/{denom_all} ({pct_plain(parent_fob + p_init_missing, denom_all)})")
    print(f"  Recovered 8 texts inspected: {rec_fob}/8 F/O/B, {rec_n_theory}/8 N (p196 theory), 0/8 X/I/L/A -> "
          f"93 read = {parent_fob + rec_fob}/93 ({pct_plain(parent_fob + rec_fob, 93)}) F/O/B")
    print(f"  Tightened (8 recovered fixed, 47 still unretrieved arbitrary, denom=140): "
          f"{parent_fob + rec_fob}/{denom_all} ({pct_plain(parent_fob + rec_fob, denom_all)}) to "
          f"{parent_fob + rec_fob + still_missing}/{denom_all} "
          f"({pct_plain(parent_fob + rec_fob + still_missing, denom_all)})")

    tex = [
        "% Columns (llrl): Symbol & Cohort & n & Scope / relationship",
        r"\multicolumn{4}{@{}l}{\textit{Parent systematic review}} \\",
    ]
    for idx, (sym, name, cnt, note) in enumerate(rows):
        if idx == 5:
            tex.append(r"\midrule")
            tex.append(r"\multicolumn{4}{@{}l}{\textit{Nested agent screen}} \\")
        elif idx == 8:
            tex.append(r"\midrule")
            tex.append(r"\multicolumn{4}{@{}l}{\textit{External comparison \& software cohorts}} \\")
        tex.append(f"{sym} & {name} & {cnt} & {note} \\\\")
    write_tex("cohort_guide.tex", tex)
    return tex


def main() -> None:
    tables = load_all()
    summarize_trends(tables)
    summarize_usability(tables)
    summarize_feedback_and_rhetoric(tables)
    summarize_cohorts_and_bounds(tables)
    print("\nWrote generated/{review_trends,usability_ladder,feedback_crosstab,cohort_guide}.tex")


if __name__ == "__main__":
    main()
