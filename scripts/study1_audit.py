"""Deterministic offline Study 1 conference-frame audit and LaTeX table generator.

Reframes Study 1 onto the six flagship AI/ML/DM conference proceedings
(2023--2026): NeurIPS, ICML, ICLR, IJCAI, KDD, and AAAI, moving the five
retrieved paywalled journal inclusions (AoS, JASA, TKDE) cleanly into the
external adjacent-venues cohort (E_venues = 26 + 5 = 31) with zero silent drops.

Standard library only; offline; deterministic; never alters raw files in data/
or legacy generated/*.tex files. Writes seven refactored LaTeX tabular fragments:
- generated/study1_cohorts.tex          (4 cols: llrY)
- generated/study1_topic_eval.tex       (10 cols: lrrrrrrrrr)
- generated/study1_trends.tex           (9 cols: lrrrrrrrr)
- generated/study1_feedback.tex         (7 cols: lrrrrrr)
- generated/study1_usability.tex        (7 cols: lrrrrrr)
- generated/study1_audit_protocol.tex   (5 cols: lrrll)
- generated/study1_venue_retrieval.tex  (8 cols: lrrrrrrl)
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path

if __package__:
    from .adjudication_irr import write_audit_protocol_tex
else:
    from adjudication_irr import write_audit_protocol_tex

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GEN = ROOT / "generated"

YEARS = ("2023", "2024", "2025", "2026")
CONFERENCES = ("NeurIPS", "ICML", "ICLR", "IJCAI", "KDD", "AAAI")
CONFERENCE_SET = frozenset(CONFERENCES)
JOURNALS = frozenset(
    {"AIJ", "JAIR", "JMLR", "TKDE", "TKDD", "JASA", "JRSSB", "Biometrika", "AoS"}
)

CONF_GROUPS = (
    ("AI", ("AAAI", "IJCAI"), "AI (AAAI, IJCAI)"),
    ("ML", ("NeurIPS", "ICML", "ICLR"), "ML (NeurIPS, ICML, ICLR)"),
    ("DM", ("KDD",), "DM (KDD)"),
)

STEPS = (
    ("D", "Data"),
    ("S", "Signal"),
    ("P", "Portfolio"),
    ("R", "Risk"),
    ("E", "Execution"),
    ("V", "Validation"),
    ("O", "Operations"),
)
EVAL_ORDER = tuple("NFOBXILA")

CATALOG_KINDS = (
    ("data", "Data"),
    ("agent", "Agent"),
    ("benchmark", "Benchmark"),
    ("gym", "Gym / simulator"),
    ("platform", "Platform"),
)
SPDX_PERMISSIVE = frozenset({"MIT", "Apache-2.0"})

# Verified endpoint codes for the 8 recovered conference full texts
# (7 offline F/O/B, 1 pure-theory N [p196], 0 X/I/L/A).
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


def pct_tex(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}\\%" if den else "---"


def pct_plain(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "n/a"


def fmt_cnt(num: int, den: int) -> str:
    return f"{num} ({pct_tex(num, den)})" if den else "---"


def fmt_frac(num: int, den: int) -> str:
    return f"{num}/{den} ({pct_tex(num, den)})" if den else "---"


def write_tex(filename: str, lines: list[str]) -> Path:
    GEN.mkdir(parents=True, exist_ok=True)
    out = GEN / filename
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def load_all() -> dict[str, list[dict[str, str]]]:
    tables = {
        "screening": read_table("screening.csv"),
        "retrieval": read_table("retrieval.csv"),
        "evidence": read_table("evidence.csv"),
        "agent_evidence": read_table("agent_evidence.csv"),
        "full_text_screen": read_table("full_text_screen.csv"),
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
        "recovered_v3": read_table("recovered_v3.psv"),
        "link_leads": read_table("link_leads.csv"),
        "bibliographic_checks": read_table("bibliographic_checks.csv"),
    }
    validate_invariants(tables)
    return tables


def validate_invariants(t: dict[str, list[dict[str, str]]]) -> None:
    scr = t["screening"]
    ev = t["evidence"]
    ag = t["agent_evidence"]
    rec = t["recovered"]
    rec3 = t["recovered_v3"]
    fb = t["feedback_audit"]
    fts = t["full_text_screen"]
    unm = t["unmarked_audit"]
    ov = t["overlap_audit"]
    ops = t["operations_audit"]
    ve = t["venue_evidence"]
    nlp = t["nlp_evidence"]
    tgt = t["targeted_retrieval"]
    cat = t["catalog"]
    repos = t["repository_checks"]

    require(len(scr) == 266, f"Expected 266 total screening hits, got {len(scr)}")
    require(
        {r["venue"] for r in scr} <= CONFERENCE_SET | JOURNALS,
        "Unrecognized venue in screening.csv",
    )

    scr_by_id = {r["id"]: r for r in scr}
    c_scr = [r for r in scr if r["venue"] in CONFERENCE_SET]
    j_scr = [r for r in scr if r["venue"] in JOURNALS]
    require(len(c_scr) == 214 and len(j_scr) == 52, "Conference/journal hit split mismatch")

    c_sought = [r for r in c_scr if r["status"] != "screen-out"]
    c_inc = [r for r in c_scr if r["status"] == "included"]
    c_tex = [r for r in c_scr if r["status"] == "text excluded"]
    c_init_miss = [r for r in c_scr if r["status"] == "not retrieved"]
    require(
        (len(c_sought), len(c_inc), len(c_tex), len(c_init_miss)) == (122, 80, 6, 36),
        "Conference screening flow mismatch",
    )

    j_sought = [r for r in j_scr if r["status"] != "screen-out"]
    j_inc = [r for r in j_scr if r["status"] == "included"]
    j_tex = [r for r in j_scr if r["status"] == "text excluded"]
    j_init_miss = [r for r in j_scr if r["status"] == "not retrieved"]
    require(
        (len(j_sought), len(j_inc), len(j_tex), len(j_init_miss)) == (26, 5, 2, 19),
        "Journal screening flow mismatch",
    )

    rec_ids = {r["id"] for r in rec}
    rec3_ids = {r["id"] for r in rec3}
    require(len(rec_ids) == 8 and rec_ids == set(RECOVERED_ENDPOINTS), "Wave-1 recovered count mismatch")
    require(len(rec3_ids) == 15 and rec_ids.isdisjoint(rec3_ids), "Wave-2 recovered_v3 count/disjointness mismatch")
    all_rec_ids = rec_ids | rec3_ids
    require(
        all(scr_by_id[i]["venue"] in CONFERENCE_SET for i in all_rec_ids),
        "Expected all 23 recovered papers to belong to the 6 flagship conferences",
    )
    require(
        all(len(r["sha256"]) == 64 for r in rec3),
        "Every recovered_v3 entry must pin a 64-hex SHA-256 digest",
    )

    c_still_miss = [r for r in c_init_miss if r["id"] not in all_rec_ids]
    require(len(c_still_miss) == 13, f"Expected 13 still-missing conf papers, got {len(c_still_miss)}")
    require(
        Counter(r["venue"] for r in c_still_miss) == {"KDD": 13},
        "Expected still-missing conference papers solely in KDD (13)",
    )

    # Confirm 100% retrieval on 5 of 6 conferences: NeurIPS, ICML, ICLR, IJCAI, AAAI.
    expected_complete = {"NeurIPS": 12, "ICML": 12, "ICLR": 10, "IJCAI": 21, "AAAI": 25}
    for venue, exp_n in expected_complete.items():
        v_sought = [r for r in c_sought if r["venue"] == venue]
        v_miss = [r for r in c_still_miss if r["venue"] == venue]
        require(len(v_sought) == exp_n and len(v_miss) == 0, f"100% retrieval failed for {venue}")

    # Verify conference vs moved-journal partition of evidence.csv.
    c_ev = [r for r in ev if r["venue"] in CONFERENCE_SET]
    j_ev = [r for r in ev if r["venue"] in JOURNALS]
    require(len(ev) == 85 and len(c_ev) == 80 and len(j_ev) == 5, "evidence.csv split mismatch")
    require(
        {r["id"] for r in j_ev} == {"2", "75", "77", "78", "108"},
        "Moved journal IDs mismatch",
    )
    require(
        Counter(r["venue"] for r in j_ev) == {"AoS": 1, "JASA": 2, "TKDE": 2},
        "Moved journal venue counts mismatch",
    )

    # External adjacent-journal cohort E_venues = 26 + 5 = 31 (16 full texts + 15 abstracts).
    ve_full = sum(r["evidence"] != "abstract only" for r in ve)
    ve_abs = sum(r["evidence"] == "abstract only" for r in ve)
    require(len(ve) == 26 and ve_full == 11 and ve_abs == 15, "venue_evidence depth mismatch")
    require(ve_full + len(j_ev) == 16 and ve_abs == 15, "Merged E_venues depth mismatch")

    # All 15 nested LLM agents are conference reports (13 in P=80 + 2 recovered ICLR 2026).
    c_ids = {r["id"] for r in c_ev}
    j_ids = {r["id"] for r in j_ev}
    a_ids = {r["id"] for r in ag}
    require(len(ag) == 15 and all(r["venue"] in CONFERENCE_SET for r in ag), "Agent frame mismatch")
    require(len(a_ids & c_ids) == 13 and (a_ids - c_ids) == {"249", "255"}, "Agent overlap mismatch")
    require({r["id"] for r in ov} == a_ids, "overlap_audit IDs mismatch")
    require({r["id"] for r in ops if r["scope"] == "nested"} == a_ids, "operations_audit mismatch")

    # Feedback audit split: P_fb = 59 conference + 4 moved journal = 63.
    fb_c = [r for r in fb if r["id"] in c_ids]
    fb_j = [r for r in fb if r["id"] in j_ids]
    c_bxi = {r["id"] for r in c_ev if r["eval"] in {"B", "X", "I"}}
    require(len(fb) == 63 and len(fb_c) == 59 and len(fb_j) == 4, "Feedback split mismatch")
    require({r["id"] for r in fb_c} == c_bxi, "P_fb=59 must equal B/X/I conference set")
    require({r["id"] for r in fb_j} == {"75", "77", "78", "108"}, "Moved journal feedback IDs mismatch")

    # Full-text screen and unmarked audit split.
    fts_c = [r for r in fts if scr_by_id[r["id"]]["venue"] in CONFERENCE_SET]
    unm_c = [r for r in unm if scr_by_id[r["id"]]["venue"] in CONFERENCE_SET]
    require(len(fts) == 93 and len(fts_c) == 88, "full_text_screen conference split mismatch")
    require(len(unm) == 49 and len(unm_c) == 45, "unmarked_audit conference split mismatch")

    require(len(nlp) == 18 and len(tgt) == 21, "External NLP/boundary count mismatch")
    require(len(cat) == 66 and len(repos) == 38, "Catalog/repository count mismatch")


def build_cohorts_and_bounds(t: dict[str, list[dict[str, str]]]) -> dict[str, object]:
    scr = t["screening"]
    ev = t["evidence"]
    ag = t["agent_evidence"]
    rec = t["recovered"]
    rec3 = t["recovered_v3"]
    fb = t["feedback_audit"]
    fts = t["full_text_screen"]
    unm = t["unmarked_audit"]
    ov = t["overlap_audit"]
    ve = t["venue_evidence"]
    nlp = t["nlp_evidence"]
    tgt = t["targeted_retrieval"]
    cat = t["catalog"]
    repos = t["repository_checks"]

    scr_by_id = {r["id"]: r for r in scr}
    c_scr = [r for r in scr if r["venue"] in CONFERENCE_SET]
    c_ev = [r for r in ev if r["venue"] in CONFERENCE_SET]
    j_ev = [r for r in ev if r["venue"] in JOURNALS]
    c_ids = {r["id"] for r in c_ev}
    rec1_ids = {r["id"] for r in rec}
    rec3_ids = {r["id"] for r in rec3}
    all_rec_ids = rec1_ids | rec3_ids

    p_hits = len(c_scr)
    p_screen_out = sum(r["status"] == "screen-out" for r in c_scr)
    p_sought = p_hits - p_screen_out
    p_assessed = sum(r["status"] in {"included", "text excluded"} for r in c_scr)
    p_tex = sum(r["status"] == "text excluded" for r in c_scr)
    p_init_miss = sum(r["status"] == "not retrieved" for r in c_scr)
    p_n = len(c_ev)
    rec_n = len(all_rec_ids)  # 8 Wave-1 + 15 Wave-2 = 23
    rec3_tex = sum(r["eligibility"] == "text_excluded" for r in rec3)  # 1 (ID 107)
    rec3_elig = sum(r["eligibility"] == "included" for r in rec3)  # 14
    total_ret = p_assessed + rec_n  # 86 + 23 = 109
    still_miss = p_init_miss - rec_n  # 36 - 23 = 13 (KDD only)

    fb_c = [r for r in fb if r["id"] in c_ids]
    p_fb = len(fb_c)
    fb_eval_counts = Counter(r["eval"] for r in fb_c)

    fts_c = [r for r in fts if scr_by_id[r["id"]]["venue"] in CONFERENCE_SET]
    a_screen = len(fts_c)
    early_c = sum(r["early"] == "1" for r in fts_c)
    late_c = sum(r["any_page"] == "1" and r["early"] == "0" for r in fts_c)
    unm_c = [r for r in unm if scr_by_id[r["id"]]["venue"] in CONFERENCE_SET]
    a_unmarked = len(unm_c)
    unm_c_parent = sum(r["id"] in c_ids for r in unm_c)
    unm_c_rec = sum(r["id"] in rec1_ids for r in unm_c)

    a_n = len(ag)
    rec3_agents = [r for r in rec3 if r["llm_agent"] == "yes"]
    rec3_agents_shared = sum(r["shared_matching"] == "yes" for r in rec3_agents)
    e_nlp = len(nlp)
    e_venues_base = len(ve)
    e_venues_moved = len(j_ev)
    e_venues = e_venues_base + e_venues_moved
    e_venues_full = sum(r["evidence"] != "abstract only" for r in ve) + e_venues_moved
    e_venues_abs = sum(r["evidence"] == "abstract only" for r in ve)
    e_boundary = len(tgt)
    e_catalog = len(cat)

    # Tightened conference missingness bounds across all 102 retrieved eligible + 13 unretrieved KDD = 115.
    p_fob = sum(r["eval"] in {"F", "O", "B"} for r in c_ev)  # 66
    p_theory = sum(r["eval"] == "N" for r in c_ev)  # 2
    rec1_fob = sum(v in {"F", "O", "B"} for v in RECOVERED_ENDPOINTS.values())  # 7
    rec1_theory = sum(v == "N" for v in RECOVERED_ENDPOINTS.values())  # 1
    rec3_fob = sum(r["eval"] in {"F", "O", "B"} for r in rec3 if r["eligibility"] == "included")  # 12
    rec3_x = sum(r["eval"] == "X" for r in rec3 if r["eligibility"] == "included")  # 1 (ID 93)
    rec3_i = sum(r["eval"] == "I" for r in rec3 if r["eligibility"] == "included")  # 1 (ID 105)
    tot_elig_ret = p_n + len(rec1_ids) + rec3_elig  # 80 + 8 + 14 = 102
    tot_fob_ret = p_fob + rec1_fob + rec3_fob  # 66 + 7 + 12 = 85
    denom_conf = tot_elig_ret + still_miss  # 102 + 13 = 115 (122 sought - 7 text excl)
    require(
        (p_fob, p_theory, rec1_fob, rec1_theory, rec3_fob, rec3_x, rec3_i, rec3_tex, tot_elig_ret, tot_fob_ret, denom_conf)
        == (66, 2, 7, 1, 12, 1, 1, 1, 102, 85, 115),
        "Conference offline bound invariant failed",
    )

    shared_yes = sum(r["shared_matching"] == "yes" for r in ov) + rec3_agents_shared  # 2 + 0 = 2
    tot_agents_ret = a_n + len(rec3_agents)  # 15 + 1 = 16 (adds AAAI-26 ID 90)
    denom_shared = tot_agents_ret + still_miss  # 16 + 13 = 29
    require(
        (shared_yes, tot_agents_ret, denom_shared) == (2, 16, 29),
        "Shared-matching bound invariant failed",
    )

    rows = [
        (
            r"$P_{\mathrm{hits}}$",
            "Conference title hits",
            p_hits,
            f"Deduplicated 2023--2026 titles across AAAI, IJCAI, NeurIPS, ICML, ICLR, and KDD ({p_screen_out} screen-outs)",
        ),
        (
            r"$P_{\mathrm{sought}}$",
            "Full texts sought",
            p_sought,
            f"Qualified conference titles ({p_init_miss} initially unretrieved; {rec_n} recovered in 2 waves, {still_miss} remain in KDD)",
        ),
        (
            r"$P_{\mathrm{assessed}}$",
            "First-pass texts assessed",
            p_assessed,
            f"First-pass retrieved conference PDFs ({p_tex} text-excluded; {total_ret}/{p_sought} = {pct_tex(total_ret, p_sought)} retrieved with recovery)",
        ),
        (
            "$P$",
            "Included conference corpus",
            p_n,
            f"Frozen first-pass benchmark audit ({p_fob}/{p_n} offline; 100\\% retrieval on 5/6 conferences incl.\\ AAAI)",
        ),
        (
            r"$P_{\mathrm{rec}}$",
            "Recovered conference PDFs",
            rec_n,
            (
                f"8 Wave-1 $+$ 15 Wave-2 PDFs (all 13 AAAI $+$ 2 KDD; {rec3_tex} text-excl., "
                f"{tot_fob_ret}/{tot_elig_ret} = {pct_tex(tot_fob_ret, tot_elig_ret)} offline overall)"
            ),
        ),
        (
            r"$P_{\mathrm{fb}}$",
            "Conference feedback audit",
            p_fb,
            (
                f"All $P$ reports with offline replay ({fb_eval_counts['B']}), "
                f"mechanical-fill ({fb_eval_counts['X']}), or shared-book ({fb_eval_counts['I']}) endpoints"
            ),
        ),
        (
            r"$A_{\mathrm{screen}}$",
            "Agent full-text screen",
            a_screen,
            (
                f"$P$ ({p_n}) $+$ Wave-1 recovered texts ({len(rec1_ids)}); "
                f"{early_c} early, {late_c} late-only, {a_unmarked} unmarked "
                f"(+15 Wave-2 texts audited: 1 agent, ID 90)"
            ),
        ),
        (
            r"$A_{\mathrm{unmarked}}$",
            "Unmarked full-text audit",
            a_unmarked,
            (
                f"Zero-marker conference and Wave-1 texts ({unm_c_parent} in $P$, {unm_c_rec} recovered; "
                r"1 possible: SpotlightTrader \cite{p140}; 4 moved journals outside)"
            ),
        ),
        (
            "$A$",
            "Included nested agents",
            a_n,
            (
                r"13 from $P$ $+$ 2 Wave-1 ICLR 2026 papers "
                r"(AlphaBench \cite{p249}, AlphaAgentEvo \cite{p255}); "
                r"Wave-2 confirms 16th agent (AAAI-26 ID 90, offline)"
            ),
        ),
        (
            r"$E_{\mathrm{nlp}}$",
            "ACL Anthology comparison",
            e_nlp,
            "2024--2026 NLP finance and trading agent reports outside the six flagship conferences",
        ),
        (
            r"$E_{\mathrm{venues}}$",
            r"Adjacent venues \& journals",
            e_venues,
            (
                f"{e_venues_base} OR/MS, web, and finance-AI comparisons $+$ "
                f"{e_venues_moved} retrieved paywalled journal reports "
                f"({e_venues_full} full texts, {e_venues_abs} abstracts)"
            ),
        ),
        (
            r"$E_{\mathrm{boundary}}$",
            "Targeted boundary retrieval",
            e_boundary,
            "12 marker, 8 expanded, and 1 purposive check across unretrieved conference and rescan leads",
        ),
        (
            r"$E_{\mathrm{catalog}}$",
            r"Software \& resource catalog",
            e_catalog,
            f"Curated tools, benchmarks, and simulators ({len(repos)} commit-pinned GitHub repositories)",
        ),
    ]

    tex = [
        "% Columns (llrY): Symbol & Cohort & n & Scope and relationship",
        r"\multicolumn{4}{@{}l}{\textit{Flagship conference audit (6 AI/ML/DM proceedings, 2023--2026)}} \\",
    ]
    for idx, (sym, label, cnt, desc) in enumerate(rows):
        if idx == 6:
            tex.append(r"\midrule")
            tex.append(r"\multicolumn{4}{@{}l}{\textit{Nested LLM agent screen}} \\")
        elif idx == 9:
            tex.append(r"\midrule")
            tex.append(r"\multicolumn{4}{@{}l}{\textit{External comparison \& open software cohorts}} \\")
        tex.append(f"{sym} & {label} & {cnt} & {desc} \\\\")

    write_tex("study1_cohorts.tex", tex)

    print("=== 1. CONFERENCE-FRAME COHORTS & TIGHTENED BOUNDS ===")
    print(
        f"Conference flow: hits={p_hits}, screen-out={p_screen_out}, sought={p_sought}, "
        f"1st-pass assessed={p_assessed} (P={p_n}, text-excl={p_tex}), "
        f"recovered={rec_n} (8 W1 + 15 W2; {rec3_tex} W2 text-excl), "
        f"total retrieved={total_ret}/{p_sought} ({pct_plain(total_ret, p_sought)}), "
        f"still unretrieved={still_miss} (13 KDD; 5/6 conferences at 100%)"
    )
    print(
        f"Offline (F/O/B) share: P={p_fob}/{p_n} ({pct_plain(p_fob, p_n)}); "
        f"across all {tot_elig_ret} eligible retrieved conference PDFs = "
        f"{tot_fob_ret}/{tot_elig_ret} ({pct_plain(tot_fob_ret, tot_elig_ret)})"
    )
    print(
        f"  Tightened missingness bound ({still_miss} unretrieved KDD arbitrary, denom={denom_conf}): "
        f"{tot_fob_ret}/{denom_conf} ({pct_plain(tot_fob_ret, denom_conf)}) to "
        f"{tot_fob_ret + still_miss}/{denom_conf} ({pct_plain(tot_fob_ret + still_miss, denom_conf)})"
    )
    print(
        f"Shared-matching bound on {tot_agents_ret} retrieved conference agents "
        f"({shared_yes}/{tot_agents_ret} = {pct_plain(shared_yes, tot_agents_ret)}) "
        f"+ {still_miss} unretrieved KDD (denom={denom_shared}): "
        f"{shared_yes}/{denom_shared} ({pct_plain(shared_yes, denom_shared)}) to "
        f"{shared_yes + still_miss}/{denom_shared} ({pct_plain(shared_yes + still_miss, denom_shared)})"
    )
    return {
        "p_n": p_n,
        "p_fb": p_fb,
        "p_fob": p_fob,
        "tot_fob_ret": tot_fob_ret,
        "tot_elig_ret": tot_elig_ret,
        "denom_conf": denom_conf,
        "still_miss": still_miss,
        "denom_shared": denom_shared,
    }


def build_topic_eval(t: dict[str, list[dict[str, str]]]) -> None:
    c_ev = [r for r in t["evidence"] if r["venue"] in CONFERENCE_SET]
    tex = [
        "% Columns (lrrrrrrrrr): Function & n & None & Forecast & Fit & Offline & Mechanics & Shared & Online & Account",
    ]
    print("\n=== 2. FUNCTION x PRIMARY ENDPOINT (P=80) ===")
    print("Function    |  n | None | Fcst | Fit | Offl | Mech | Shrd | Onln | Acct")
    total_counts: Counter[str] = Counter()
    for code, name in STEPS:
        sub = [r for r in c_ev if r["step"] == code]
        cnt = Counter(r["eval"] for r in sub)
        total_counts.update(cnt)
        vals = [cnt[e] for e in EVAL_ORDER]
        print(
            f"{name:11s} | {len(sub):2d} | "
            + " | ".join(f"{v:4d}" for v in vals)
        )
        tex.append(f"{name} & {len(sub)} & " + " & ".join(str(v) for v in vals) + r" \\")

    tot_vals = [total_counts[e] for e in EVAL_ORDER]
    require(sum(tot_vals) == 80, "topic_eval total mismatch")
    require(tot_vals == [2, 11, 5, 50, 5, 4, 2, 1], f"Unexpected topic_eval totals: {tot_vals}")
    print(f"{'Total':11s} | {len(c_ev):2d} | " + " | ".join(f"{v:4d}" for v in tot_vals))
    tex.append(r"\midrule")
    tex.append(f"Total & {len(c_ev)} & " + " & ".join(str(v) for v in tot_vals) + r" \\")
    write_tex("study1_topic_eval.tex", tex)


def build_trends(t: dict[str, list[dict[str, str]]]) -> None:
    c_ev = [r for r in t["evidence"] if r["venue"] in CONFERENCE_SET]
    ag = t["agent_evidence"]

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

    def fmt_row(label: str, vals: tuple[int, ...]) -> str:
        p_n, m_n, r_n, dv_n, sp_n, er_n, off_n, a_n, ar_n = vals
        return (
            f"{label} & {p_n} & {m_n} & {r_n} & {dv_n} & {sp_n} & {er_n} & "
            f"{off_n} & {a_n} ({ar_n}) \\\\"
        )

    tex = [
        "% Columns (lrrrrrrrr): Stratum & P & Method & Resource & Data+Val. & Sig.+Port. & Exec.+Risk & Offline & A (Res.)",
        r"\multicolumn{9}{@{}l}{\textit{Panel A: Publication year (2023--2026)}} \\",
    ]
    print("\n=== 3. TEMPORAL & CONFERENCE-GROUP TRENDS (P=80, A=15) ===")
    print("Stratum                   |  P |  M |  R | D+V | S+P | E+R | Offline |  A (Res)")
    for year in YEARS:
        p_sub = [r for r in c_ev if r["year"] == year]
        a_sub = [a for a in ag if a["year"] == year]
        vals = row_metrics(p_sub, a_sub)
        print(
            f"{year:25s} | {vals[0]:2d} | {vals[1]:2d} | {vals[2]:2d} | "
            f"{vals[3]:3d} | {vals[4]:3d} | {vals[5]:3d} | {vals[6]:7d} | {vals[7]:2d} ({vals[8]})"
        )
        tex.append(fmt_row(year, vals))

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{9}{@{}l}{\textit{Panel B: Conference track group}} \\")
    for _, venues, label in CONF_GROUPS:
        p_sub = [r for r in c_ev if r["venue"] in venues]
        a_sub = [a for a in ag if a["venue"] in venues]
        vals = row_metrics(p_sub, a_sub)
        print(
            f"{label:25s} | {vals[0]:2d} | {vals[1]:2d} | {vals[2]:2d} | "
            f"{vals[3]:3d} | {vals[4]:3d} | {vals[5]:3d} | {vals[6]:7d} | {vals[7]:2d} ({vals[8]})"
        )
        tex.append(fmt_row(label, vals))

    tot = row_metrics(c_ev, ag)
    require(tot == (80, 60, 15, 19, 55, 6, 66, 15, 8), f"Unexpected trend totals: {tot}")
    print(
        f"{'Total':25s} | {tot[0]:2d} | {tot[1]:2d} | {tot[2]:2d} | "
        f"{tot[3]:3d} | {tot[4]:3d} | {tot[5]:3d} | {tot[6]:7d} | {tot[7]:2d} ({tot[8]})"
    )
    tex.append(r"\midrule")
    tex.append(fmt_row("Total", tot))
    write_tex("study1_trends.tex", tex)


def build_feedback(t: dict[str, list[dict[str, str]]]) -> None:
    c_ev = [r for r in t["evidence"] if r["venue"] in CONFERENCE_SET]
    ev_by_id = {r["id"]: r for r in c_ev}
    c_ids = set(ev_by_id)
    fb_c = [r for r in t["feedback_audit"] if r["id"] in c_ids]
    fb_by_id = {r["id"]: r for r in fb_c}
    cues = t["audit_cues"]

    def fb_counts(rows: list[dict[str, str]]) -> tuple[int, int, int, int, int, int]:
        n = len(rows)
        oc_p = sum(r["own_cost_fill"] == "positive" for r in rows)
        oc_u = sum(r["own_cost_fill"] == "unclear" for r in rows)
        ms_p = sum(r["market_state"] == "positive" for r in rows)
        ms_u = sum(r["market_state"] == "unclear" for r in rows)
        oe_p = sum(r["other_execution"] == "positive" for r in rows)
        return n, oc_p, oc_u, ms_p, ms_u, oe_p

    step_form_groups = (
        ("Data / Simulator -- Resource", lambda e: e["step"] == "D" and e["form"] == "R"),
        ("Data / Simulator -- Method", lambda e: e["step"] == "D" and e["form"] == "M"),
        ("Signal -- Method", lambda e: e["step"] == "S" and e["form"] == "M"),
        ("Signal -- Resource / Insight", lambda e: e["step"] == "S" and e["form"] in {"R", "H"}),
        ("Portfolio -- Method", lambda e: e["step"] == "P" and e["form"] == "M"),
        ("Portfolio -- Theory", lambda e: e["step"] == "P" and e["form"] == "T"),
        ("Risk -- Method", lambda e: e["step"] == "R" and e["form"] == "M"),
        ("Execution -- Method", lambda e: e["step"] == "E" and e["form"] == "M"),
        ("Validation -- Benchmark resource", lambda e: e["step"] == "V"),
    )
    form_rollups = (
        ("All Resources", lambda e: e["form"] == "R"),
        ("All Methods", lambda e: e["form"] == "M"),
        ("Other Forms (insight, theory)", lambda e: e["form"] in {"H", "T"}),
        (r"All feedback-audited ($P_{\mathrm{fb}}$)", lambda _: True),
    )

    tex = [
        "% Columns (lrrrrrr): Stratum & n & Audited & Own cost (+) & Mkt state (+) & Other fill (+) & Online / acct",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Function $\times$ Form cells in $P_{\mathrm{fb}}$ ($n=59$ replay, mechanical-fill, or shared-book reports)}} \\",
    ]
    print("\n=== 4. FEEDBACK MECHANISMS (P_fb=59) & RHETORIC CUES (P=80) ===")
    covered = 0
    for label, pred in step_form_groups:
        sub = [r for r in fb_c if pred(ev_by_id[r["id"]])]
        covered += len(sub)
        n, oc_p, oc_u, ms_p, ms_u, oe_p = fb_counts(sub)
        print(
            f"  {label:36s}: n={n:2d} | own_cost={oc_p}/{n} (+{oc_u}?) | "
            f"mkt_state={ms_p}/{n} (+{ms_u}?) | other_fill={oe_p}/{n}"
        )
        tex.append(
            f"{label} & {n} & {n} & {fmt_frac(oc_p, n)} & {fmt_frac(ms_p, n)} & "
            f"{fmt_frac(oe_p, n)} & --- \\\\"
        )
    require(covered == 59, f"Step x Form partition covered {covered}, expected 59")

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{7}{@{}l}{\textit{Panel B: Form rollups ($n=59$)}} \\")
    for label, pred in form_rollups:
        sub = [r for r in fb_c if pred(ev_by_id[r["id"]])]
        n, oc_p, oc_u, ms_p, ms_u, oe_p = fb_counts(sub)
        print(
            f"  {label:36s}: n={n:2d} | own_cost={oc_p}/{n} ({pct_plain(oc_p, n)}) | "
            f"mkt_state={ms_p}/{n} ({pct_plain(ms_p, n)}) | other_fill={oe_p}/{n}"
        )
        if label.startswith("All feedback"):
            tex.append(r"\midrule")
        tex.append(
            f"{label} & {n} & {n} & {fmt_frac(oc_p, n)} & {fmt_frac(ms_p, n)} & "
            f"{fmt_frac(oe_p, n)} & --- \\\\"
        )

    res_rows = [r for r in fb_c if ev_by_id[r["id"]]["form"] == "R"]
    meth_rows = [r for r in fb_c if ev_by_id[r["id"]]["form"] == "M"]
    val_rows = [r for r in fb_c if ev_by_id[r["id"]]["step"] == "V"]
    require(len(res_rows) == 9 and fb_counts(res_rows)[1] == 3 and fb_counts(res_rows)[3] == 3,
            "Resources 3/9 invariant failed")
    require(len(meth_rows) == 48 and fb_counts(meth_rows)[1] == 3 and fb_counts(meth_rows)[3] == 1,
            "Methods 3/48 & 1/48 invariant failed")
    require(len(val_rows) == 4 and fb_counts(val_rows)[1] == 0 and fb_counts(val_rows)[3] == 0,
            "Validation 0/4 invariant failed")

    # Panel C: Lexical rhetoric cues vs audited mechanisms strictly on P = 80.
    by_dom: dict[str, set[str]] = defaultdict(set)
    for row in cues:
        if row["id"] in c_ids:
            by_dom[row["domain"]].add(row["id"])

    tex.append(r"\midrule")
    tex.append(
        r"\multicolumn{7}{@{}l}{\textit{Panel C: Lexical rhetoric cues vs.\ audited mechanisms "
        r"($P=80$ conference reports)}} \\"
    )
    domains = (
        ("Cost cues", by_dom["cost"]),
        ("Operational / live cues", by_dom["operational"]),
        ("Feedback / impact cues", by_dom["feedback"]),
        ("Temporal-control cues", by_dom["time"]),
        ("All included conference ($P$)", c_ids),
    )
    for label, ids in domains:
        n = len(ids)
        audited = [fb_by_id[i] for i in sorted(ids, key=int) if i in fb_by_id]
        aud_n, oc_p, oc_u, ms_p, _, oe_p = fb_counts(audited)
        la_n = sum(ev_by_id[i]["eval"] in {"L", "A"} for i in ids)
        print(
            f"  {label:30s}: {n:2d}/80 | in_fb={aud_n:2d} | "
            f"own_cost={oc_p}/{aud_n} ({pct_plain(oc_p, aud_n)}, +{oc_u}?) | "
            f"mkt_state={ms_p}/{aud_n} ({pct_plain(ms_p, aud_n)}) | "
            f"other_fill={oe_p}/{aud_n} | online/acct={la_n}/{n} ({pct_plain(la_n, n)})"
        )
        if label.startswith("All included"):
            tex.append(r"\midrule")
        tex.append(
            f"{label} & {n} & {aud_n} & {fmt_frac(oc_p, aud_n)} & "
            f"{fmt_frac(ms_p, aud_n)} & {fmt_frac(oe_p, aud_n)} & {fmt_frac(la_n, n)} \\\\"
        )

    require(len(by_dom["cost"]) == 52 and len(by_dom["operational"]) == 30,
            "Conference rhetoric cue counts mismatch")
    require(len(by_dom["feedback"]) == 14 and len(by_dom["time"]) == 41,
            "Conference feedback/time cue counts mismatch")
    write_tex("study1_feedback.tex", tex)


def build_usability(t: dict[str, list[dict[str, str]]]) -> None:
    c_ev = [r for r in t["evidence"] if r["venue"] in CONFERENCE_SET]
    ag = t["agent_evidence"]
    rc_rows = t["resource_checks"]
    cat = t["catalog"]
    repos = t["repository_checks"]
    links = t["link_leads"]

    c_ids = {r["id"] for r in c_ev}
    a_ids = {r["id"] for r in ag}
    pa_ids = a_ids & c_ids
    ra_ids = a_ids - c_ids
    rc_ids = {r["id"] for r in rc_rows if r["status"] == "200"}
    repo_by_res = {r["resource"]: r for r in repos}
    repo_by_pid = {
        item["key"][1:]: repo_by_res[item["resource"]]
        for item in cat
        if item["key"].startswith("p")
        and item["key"][1:].isdigit()
        and item["resource"] in repo_by_res
    }

    def cohort_stats(ids: set[str]) -> tuple[int, int, int, int, int, int]:
        n = len(ids)
        rc_n = len(ids & rc_ids)
        pinned = ids & set(repo_by_pid)
        pin_n = len(pinned)
        any_n = len((ids & rc_ids) | pinned)
        spdx_n = sum(repo_by_pid[i]["license"] in SPDX_PERMISSIVE for i in pinned)
        unlic_n = pin_n - spdx_n
        return n, rc_n, pin_n, any_n, spdx_n, unlic_n

    p_stats = cohort_stats(c_ids)
    pa_stats = cohort_stats(pa_ids)
    ra_stats = cohort_stats(ra_ids)
    a_stats = cohort_stats(a_ids)
    require(p_stats == (80, 13, 15, 19, 7, 8), f"Unexpected P=80 usability stats: {p_stats}")
    require(a_stats == (15, 5, 9, 9, 3, 6), f"Unexpected A=15 usability stats: {a_stats}")

    total_spdx = sum(r["license"] in SPDX_PERMISSIVE for r in repos)
    total_blank = sum(r["license"] == "" for r in repos)
    total_noassert = sum(r["license"] == "NOASSERTION" for r in repos)
    total_unlic = total_blank + total_noassert
    require(
        (total_spdx, total_unlic, total_blank, total_noassert) == (19, 19, 13, 6),
        "Catalog licensing counts mismatch",
    )

    link_conf = {r["id"] for r in links if r["id"] in c_ids}
    print("\n=== 5. USABILITY & OPEN-SOFTWARE LICENSING LADDER ===")
    print(
        f"Conference P=80: link_leads={len(link_conf)}/80 ({pct_plain(len(link_conf), 80)}), "
        f"HTTP-200 pages={p_stats[1]}/80 ({pct_plain(p_stats[1], 80)}), "
        f"pinned repos={p_stats[2]}/80 ({pct_plain(p_stats[2], 80)}), "
        f"any verified={p_stats[3]}/80 ({pct_plain(p_stats[3], 80)}), "
        f"SPDX={p_stats[4]}/{p_stats[2]} ({pct_plain(p_stats[4], p_stats[2])}), "
        f"unlicensed/NA={p_stats[5]}/{p_stats[2]} ({pct_plain(p_stats[5], p_stats[2])})"
    )
    print(
        f"Nested agents A=15: HTTP-200 pages={a_stats[1]}/15 ({pct_plain(a_stats[1], 15)}), "
        f"pinned repos={a_stats[2]}/15 ({pct_plain(a_stats[2], 15)}), "
        f"SPDX={a_stats[4]}/{a_stats[2]} ({pct_plain(a_stats[4], a_stats[2])}), "
        f"unlicensed={a_stats[5]}/{a_stats[2]} ({pct_plain(a_stats[5], a_stats[2])})"
    )

    tex = [
        "% Columns (lrrrrrr): Cohort & n & Parent page & Pinned repo & Any verified & SPDX license & Unlicensed / NA",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Conference review cohorts (reconciling parent checks with catalog repos)}} \\",
    ]
    for label, stats in (
        ("Conference corpus ($P$)", p_stats),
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
    tex.append(
        r"\multicolumn{7}{@{}l}{\textit{Panel B: Open software \& resource catalog ($E_{\mathrm{catalog}} = 66$)}} \\"
    )
    for kind_key, kind_label in CATALOG_KINDS:
        sub = [item for item in cat if item["kind"] == kind_key]
        checked = [repo_by_res[item["resource"]] for item in sub if item["resource"] in repo_by_res]
        spdx_n = sum(r["license"] in SPDX_PERMISSIVE for r in checked)
        unlic_n = len(checked) - spdx_n
        print(
            f"  Catalog {kind_label:15s}: n={len(sub):2d}, pinned={len(checked):2d}, "
            f"SPDX={spdx_n}/{len(checked)}, unlic/NA={unlic_n}/{len(checked)}"
        )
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
    write_tex("study1_usability.tex", tex)


def build_venue_retrieval(t: dict[str, list[dict[str, str]]]) -> None:
    scr = t["screening"]
    ret = t["retrieval"]
    rec_ids = {r["id"] for r in t["recovered"]} | {r["id"] for r in t["recovered_v3"]}

    statuses_by_id: dict[str, list[str]] = defaultdict(list)
    for row in ret:
        statuses_by_id[row["id"]].append(row["status"])

    def venue_stats(venues: tuple[str, ...] | frozenset[str]) -> dict[str, int]:
        sub = [r for r in scr if r["venue"] in venues]
        sought = [r for r in sub if r["status"] != "screen-out"]
        inc = [r for r in sub if r["status"] == "included"]
        tex_ex = [r for r in sub if r["status"] == "text excluded"]
        init_miss = [r for r in sub if r["status"] == "not retrieved"]
        rec_v = [r for r in init_miss if r["id"] in rec_ids]
        still_miss = [r for r in init_miss if r["id"] not in rec_ids]
        assessed = len(inc) + len(tex_ex)
        total_ret = assessed + len(rec_v)
        return {
            "hits": len(sub),
            "sought": len(sought),
            "assessed": assessed,
            "included": len(inc),
            "tex": len(tex_ex),
            "recovered": len(rec_v),
            "retrieved": total_ret,
            "still_miss": len(still_miss),
        }

    # Verify forensic HTTP failure codes for the 13 still-unretrieved KDD papers (13 x 403).
    miss_kdd = [
        r["id"]
        for r in scr
        if r["venue"] == "KDD" and r["status"] == "not retrieved" and r["id"] not in rec_ids
    ]
    require(len(miss_kdd) == 13, f"Unexpected still-missing KDD count: {len(miss_kdd)}")
    require(
        all(statuses_by_id[i] == ["403"] for i in miss_kdd),
        "Unexpected HTTP failure status for still-missing KDD papers",
    )

    conf_notes = {
        "NeurIPS": "Complete (open proceedings)",
        "ICML": "Complete (PMLR open proceedings)",
        "ICLR": "Complete (1 text-excl.; 6 recovered via proceedings)",
        "IJCAI": "Complete (1 text-excl.; open proceedings)",
        "KDD": "4 text-excl.; 3 recovered (author/arXiv); 13 ACM DL access limit",
        "AAAI": "Complete (14 recovered via OJS/arXiv; 1 demo text-excl.)",
    }

    tex = [
        "% Columns (lrrrrrrl): Venue & Hits & Sought & 1st pass & Included & Recov. & Retrieved & Access outcome",
        r"\multicolumn{8}{@{}l}{\textit{Panel A: Primary flagship conference frame (6 AI/ML/DM proceedings, 2023--2026)}} \\",
    ]
    print("\n=== 6. PER-VENUE RETRIEVAL BREAKDOWN ===")
    print("Venue    | Hits | Sought | 1st | Inc | Rec | Retrieved      | Miss")
    for venue in CONFERENCES:
        s = venue_stats((venue,))
        print(
            f"{venue:8s} | {s['hits']:4d} | {s['sought']:6d} | {s['assessed']:3d} | "
            f"{s['included']:3d} | {s['recovered']:3d} | "
            f"{s['retrieved']:2d}/{s['sought']:<2d} ({pct_plain(s['retrieved'], s['sought']):>6s}) | {s['still_miss']:4d}"
        )
        tex.append(
            f"{venue} & {s['hits']} & {s['sought']} & {s['assessed']} & {s['included']} & "
            f"{s['recovered']} & {fmt_frac(s['retrieved'], s['sought'])} & {conf_notes[venue]} \\\\"
        )

    c_tot = venue_stats(CONFERENCE_SET)
    require(
        (c_tot["hits"], c_tot["sought"], c_tot["assessed"], c_tot["included"], c_tot["recovered"], c_tot["retrieved"], c_tot["still_miss"])
        == (214, 122, 86, 80, 23, 109, 13),
        "Conference total retrieval mismatch",
    )
    print(
        f"{'CONF TOT':8s} | {c_tot['hits']:4d} | {c_tot['sought']:6d} | {c_tot['assessed']:3d} | "
        f"{c_tot['included']:3d} | {c_tot['recovered']:3d} | "
        f"{c_tot['retrieved']:2d}/{c_tot['sought']:<2d} ({pct_plain(c_tot['retrieved'], c_tot['sought']):>6s}) | {c_tot['still_miss']:4d}"
    )
    tex.append(r"\midrule")
    tex.append(
        f"Conference total ($P$) & {c_tot['hits']} & {c_tot['sought']} & {c_tot['assessed']} & "
        f"{c_tot['included']} & {c_tot['recovered']} & {fmt_frac(c_tot['retrieved'], c_tot['sought'])} & "
        f"{c_tot['tex']} text-excl.; {c_tot['still_miss']} unretrieved ({pct_tex(c_tot['still_miss'], c_tot['sought'])}) \\\\"
    )

    tex.append(r"\midrule")
    tex.append(
        r"\multicolumn{8}{@{}l}{\textit{Panel B: Searched paywalled journal panel (9 venues; 5 retrieved inclusions moved to $E_{\mathrm{venues}}$)}} \\"
    )
    journal_rows = (
        (
            "TKDE",
            ("TKDE",),
            r"1 text-excl.; 14 paywalled; Xu et al.\ \cite{p77}, Zhou et al.\ \cite{p78} moved",
        ),
        (
            "JASA",
            ("JASA",),
            r"2 paywalled; Meng et al.\ \cite{p75}, Caner \& Fan \cite{p108} moved",
        ),
        (
            "AoS",
            ("AoS",),
            r"Author copy Belloni et al.\ \cite{p2} moved to $E_{\mathrm{venues}}$",
        ),
        (
            "TKDD",
            ("TKDD",),
            "1 text-excl.; 2 unretrieved (publisher access limit)",
        ),
        (
            "AIJ",
            ("AIJ",),
            "1 paywalled (landing page only)",
        ),
        (
            "4 other journals",
            ("JAIR", "JMLR", "JRSSB", "Biometrika"),
            "3 JAIR screen-outs; 0 hits in JMLR, JRSS-B, Biometrika",
        ),
    )
    for label, venues, note in journal_rows:
        s = venue_stats(venues)
        inc_str = f"{s['included']}$^*$" if s["included"] else "0"
        ret_str = fmt_frac(s["retrieved"], s["sought"]) if s["sought"] else "---"
        print(
            f"{label[:8]:8s} | {s['hits']:4d} | {s['sought']:6d} | {s['assessed']:3d} | "
            f"{s['included']:3d} | {s['recovered']:3d} | "
            f"{s['retrieved']:2d}/{s['sought']:<2d} ({pct_plain(s['retrieved'], s['sought']):>6s}) | {s['still_miss']:4d}"
        )
        tex.append(
            f"{label} & {s['hits']} & {s['sought']} & {s['assessed']} & {inc_str} & "
            f"{s['recovered']} & {ret_str} & {note} \\\\"
        )

    j_tot = venue_stats(JOURNALS)
    require(
        (j_tot["hits"], j_tot["sought"], j_tot["assessed"], j_tot["included"], j_tot["recovered"], j_tot["retrieved"], j_tot["still_miss"])
        == (52, 26, 7, 5, 0, 7, 19),
        "Journal total retrieval mismatch",
    )
    print(
        f"{'JOUR TOT':8s} | {j_tot['hits']:4d} | {j_tot['sought']:6d} | {j_tot['assessed']:3d} | "
        f"{j_tot['included']:3d} | {j_tot['recovered']:3d} | "
        f"{j_tot['retrieved']:2d}/{j_tot['sought']:<2d} ({pct_plain(j_tot['retrieved'], j_tot['sought']):>6s}) | {j_tot['still_miss']:4d}"
    )
    tex.append(r"\midrule")
    tex.append(
        f"Journal panel total & {j_tot['hits']} & {j_tot['sought']} & {j_tot['assessed']} & "
        f"{j_tot['included']}$^*$ & {j_tot['recovered']} & {fmt_frac(j_tot['retrieved'], j_tot['sought'])} & "
        f"{j_tot['tex']} text-excl.; {j_tot['still_miss']} unretrieved ({pct_tex(j_tot['still_miss'], j_tot['sought'])}); 5 moved to $E_{{\\mathrm{{venues}}}}$ \\\\"
    )

    all_tot = venue_stats(CONFERENCE_SET | JOURNALS)
    tex.append(r"\midrule")
    tex.append(
        f"Full 15-venue archive & {all_tot['hits']} & {all_tot['sought']} & {all_tot['assessed']} & "
        f"{all_tot['included']} & {all_tot['recovered']} & {fmt_frac(all_tot['retrieved'], all_tot['sought'])} & "
        f"80 in $P$ $+$ 5 moved to $E_{{\\mathrm{{venues}}}}$; {all_tot['still_miss']} unretrieved \\\\"
    )
    write_tex("study1_venue_retrieval.tex", tex)


def build_topic_form(t: dict[str, list[dict[str, str]]]) -> None:
    """Deterministic Function x Contribution Form table on P = 80 conference reports."""
    c_ev = [r for r in t["evidence"] if r["venue"] in CONFERENCE_SET]
    form_order = ("M", "G", "P", "H", "T", "R", "S")
    tex = ["% Columns (lrrrrrrrr): Function & n & Method & Metric & Pos. & Insight & Theory & Resource & Review"]
    totals = Counter()
    for code, name in STEPS:
        sub = [r for r in c_ev if r["step"] == code]
        cnts = Counter(r["form"] for r in sub)
        totals.update(cnts)
        vals = [cnts[f] for f in form_order]
        tex.append(f"{name} & {len(sub)} & " + " & ".join(str(v) for v in vals) + r" \\")
    tot_vals = [totals[f] for f in form_order]
    require(sum(tot_vals) == 80, "topic_form total mismatch")
    require(tot_vals == [60, 1, 1, 1, 2, 15, 0], f"Unexpected topic_form totals: {tot_vals}")
    tex.append(r"\midrule")
    tex.append(f"Total & {len(c_ev)} & " + " & ".join(str(v) for v in tot_vals) + r" \\")
    write_tex("study1_topic_form.tex", tex)


def build_agent_rows(t: dict[str, list[dict[str, str]]]) -> None:
    """Deterministic Appendix A nested agent table (Role instead of obsolete Team code)."""
    tex = ["% Columns (llcllll): System & Venue & Step & Role & Form & Endpoint & Pages"]
    for r in t["agent_evidence"]:
        yr = r["year"][-2:]
        tex.append(
            f"{r['short']}~\\cite{{p{r['id']}}} & {r['venue']} {yr} & {r['step']} & "
            f"{r['role']} & {r['form']} & {r['endpoint']} & {r['pages']} \\\\"
        )
    require(len(tex) == 16, "Expected 15 agent rows")
    write_tex("study1_agent_rows.tex", tex)


def main() -> None:
    tables = load_all()
    build_cohorts_and_bounds(tables)
    build_topic_eval(tables)
    build_topic_form(tables)
    build_agent_rows(tables)
    build_trends(tables)
    build_feedback(tables)
    build_usability(tables)
    build_venue_retrieval(tables)
    write_audit_protocol_tex(out_path=GEN / "study1_audit_protocol.tex", data_dir=DATA)
    print(
        "\nWrote generated/study1_{cohorts,topic_eval,topic_form,agent_rows,trends,"
        "feedback,usability,audit_protocol,venue_retrieval}.tex"
    )


if __name__ == "__main__":
    main()
