"""Offline report-level audit: python3 -B scripts/review_sensitivity.py

Rebuild data/review_sensitivity.csv from the frozen charts, not source PDFs.
Counts are credited labels, not underlying deployments. Each row is a share
or an A-minus-B difference; the two reviews overlap and are never compared
as disjoint groups. Bounds are marginal completion scenarios, not confidence
intervals. varied_existing counts in-frame classifications relaxed for the
scenario; possible_additions counts extra reports that may enter the frame.
Other codes are frozen; no bound extends beyond the original candidate set.
"""

import csv
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

if __package__:
    from .screen_audit import PATTERN
else:
    from screen_audit import PATTERN


DATA = Path("data")
FIELDS = ("rq metric group_a k_a n_a group_b k_b n_b unit observed "
          "varied_existing possible_additions lower upper interpretation").split()
STEPS = dict(zip("DSPREVO", "Data Signal Portfolio Risk Execution Validation Operations".split()))
PROXY, PRIOR, UNKNOWN = "Pure tech proxy", "Prior finance", "Unresolved"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    path = DATA / (name if name.endswith(".psv") else name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="|" if path.suffix == ".psv" else ",")
        rows = list(reader)
        check(rows and len(reader.fieldnames) == len(set(reader.fieldnames))
              and all(None not in r and None not in r.values() for r in rows), f"Malformed {path}")
        return rows


def index(rows, name):
    keyed = {r["id"]: r for r in rows}
    check(len(keyed) == len(rows) and all(i.isdigit() for i in keyed), f"Invalid/duplicate IDs: {name}")
    return keyed


def load(name):
    return index(read(name), name)


def select(rows, field, *values):
    return {i for i, r in rows.items() if r[field] in values}


def add(out, rq, metric, credited, a, note, *, b=None, unclassified=frozenset(),
        additional=frozenset(), can_add_credit=None):
    """Within-frame unknowns can change k; new candidates can change k and n.

    For a difference, unclassified reports have a known endpoint but an
    unknown group. Allocate successes and non-successes in opposite directions
    for the two extrema. No probabilistic or person-level model is assumed.
    """
    name, group = a
    k, n = len(credited & group), len(group)
    check(n > 0 and not additional & group, f"Invalid base: {metric}")
    if can_add_credit is None:
        can_add_credit = additional
    check(can_add_credit <= additional, f"Invalid candidate pool: {metric}")
    value = Fraction(k, n)
    alt, unit = ["", "", ""], "percent"
    lower = upper = ""
    if b is not None:
        label, other = b
        j, m = len(credited & other), len(other)
        check(m and not group & other and not additional and not unclassified & (group | other),
              f"Invalid contrast: {metric}")
        alt, unit = [label, j, m], "percentage_points"
        value -= Fraction(j, m)
        if unclassified:
            f = len(unclassified & credited)
            q = len(unclassified) - f
            lower = Fraction(k, n + q) - Fraction(j + f, m + f)
            upper = Fraction(k + f, n + f) - Fraction(j, m + q)
    elif unclassified or additional:
        check(unclassified <= group - credited, f"Invalid unknowns: {metric}")
        # All extras enter without credit for the minimum. For the maximum
        # admit only those that can receive credit under the stated scenario.
        lower = Fraction(k, n + len(additional))
        upper = Fraction(k + len(unclassified) + len(can_add_credit), n + len(can_add_credit))
    if lower != "":
        check(lower <= value <= upper, f"Invalid bounds: {metric}")
        lower, upper = (f"{float(100 * x):.2f}" for x in (lower, upper))
    out.append([rq, metric, name, k, n, *alt, unit, f"{float(100 * value):.2f}",
                len(unclassified), len(additional), lower, upper, note])


def selection(out, parent, agents):
    screen, recovery = load("screening"), load("recovered")
    hits = {str(i): r for i, r in enumerate(read("hits"), 1)}
    check(len(hits) == sum(int(r["hits"]) for r in read("queries")) == 266
          and hits.keys() == screen.keys(), "Title-search count or IDs changed")
    for field in ("title", "url", "doi"):
        values = [r[field].lower() for r in hits.values() if r[field]]
        if field == "title":
            values = [re.sub("[^a-z0-9]", "", s) for s in values]
        check(len(set(values)) == len(values) == (179 if field == "doi" else 266), f"Check {field}")
    for i, r in screen.items():
        check(all(hits[i][key] == r[key] for key in ("title", "url", "year", "venue")),
              f"Search record mismatch: {i}")
        check(bool(r["reason"]) == (r["status"] in {"screen-out", "text excluded"}),
              f"Exclusion reason mismatch: {i}")

    p, a, recovered = set(parent), set(agents), set(recovery)
    attempts = read("retrieval")
    sought = {r["id"] for r in attempts}
    available = index([r for r in attempts if r["sha256"]], "retrieved texts")
    excluded = select(screen, "status", "text excluded")
    original_gap = select(screen, "status", "not retrieved")
    missing = original_gap - recovered
    check(len(attempts) == 152 and len(sought) == 148
          and sought == set(screen) - select(screen, "status", "screen-out"),
          "Mismatch between retrieval attempts and unique reports sought")
    check(p == select(screen, "status", "included") and len(p) == 85
          and len(excluded) == 8 and available.keys() == p | excluded
          and original_gap == sought - available.keys() and len(original_gap) == 55
          and recovered <= original_gap and len(recovered) == 8 and len(missing) == 47,
          "Initial, recovered or still-missing report sets changed")
    check(Counter(r["reason"] for r in screen.values() if r["status"] == "screen-out") == {
        "Nonfinancial task, other market design or lexical false positive": 64,
        "No direct tradable target evident (e.g. credit, fraud, QA, finance event)": 43,
        "Abstract, workshop or event": 11,
    } and excluded == {"40", "51", "167", "170", "175", "203", "216", "248"},
          "Check screening exclusions before updating the flow")

    nested, pages = load("agent_screen"), load("full_text_screen")
    pool = p | recovered
    early = select(nested, "lexical_hit", "1")
    any_page = select(pages, "any_page", "1")
    late, silent = any_page - early, pool - any_page
    boundary = {i for i in late if pages[i]["late_context"].startswith("boundary:")}
    check(nested.keys() == pages.keys() == pool and pool & available.keys() == p
          and select(nested, "pool", "parent") == p and select(nested, "pool", "recovery") == recovered
          and a == select(nested, "decision", "include") and a <= early
          and len(a & p) == 13 and a & recovered == {"249", "255"}, "Nested IDs changed")
    check((len(early & p), len(early & recovered), len(late & p), len(late & recovered),
           len(silent), boundary) == (25, 4, 14, 1, 49, {"195"})
          and sum(int(r["pages"]) for r in pages.values()) == 2311, "Lexical screen changed")
    for i in pool:
        r, s = pages[i], nested[i]
        source = available[i] if i in p else recovery[i]
        n = int(source["pages"])
        marked = [int(x) for x in r["hit_pages"].split()]
        check(source["status" if i in p else "http"] == "200"
              and r["pages"] == str(n) and n > 0 and source["sha256"] == r["pdf_sha256"]
              and re.fullmatch("[a-f0-9]{64}", r["pdf_sha256"]) and r["pool"] == s["pool"]
              and s["title"] == screen[i]["title"] and r["human_adjudication"] == "pending",
              f"Text provenance mismatch: {i}")
        check(all(1 <= x <= n for x in marked) and r["any_page"] == str(int(bool(marked)))
              and s["lexical_hit"] == r["early"] == str(int(any(x <= 4 for x in marked)))
              and bool(r["late_context"]) == (i in late) and s["decision"]
              and (s["decision"] == "No early LLM marker") == (i not in early),
              f"Lexical decision mismatch: {i}")
        for ledger in (parent, agents):
            if i in ledger:
                row = ledger[i]
                check(all(row[k] == screen[i][k] for k in ("title", "year", "venue"))
                      and row["copy"] == source["attempt" if i in p else "url"]
                      and row.get("record", row.get("url")) == screen[i]["url"]
                      and all(1 <= int(x) <= n for x in row["pages"].split(",")),
                      f"Report or locator mismatch: {i}")

    journals = sought & select(screen, "venue", "AIJ", "JAIR", "JMLR", "TKDE", "TKDD",
                               "JASA", "JRSSB", "Biometrika", "AoS")
    conferences = sought & select(screen, "venue", "AAAI", "ICLR", "IJCAI", "NeurIPS", "ICML", "KDD")
    check(journals | conferences == sought, "Unrecognized venue")
    leads = {i for i in missing if any(re.search(PATTERN, hits[i][k], re.I) for k in ("title", "abstract"))}
    abstracts = sum(bool(hits[i]["abstract"]) for i in missing)
    rescan = read("rescan_hits")
    linked = [r["original_id"] for r in rescan if r["original_id"]]
    unlinked = [r for r in rescan if not r["original_id"]]
    check(len(set(linked)) == len(linked) == 69 and set(linked) <= hits.keys()
          and Counter(r["venue"] for r in unlinked) == {"KDD": 9, "NeurIPS": 17},
          "Supplementary discovery frame changed")
    add(out, "Flow", "initially_assessed", set(available), ("sought", sought),
        f"266 titles ({sum(bool(r['abstract']) for r in hits.values())} abstracts) minus 118 screen-outs "
        "(64 off-topic, 43 no direct tradable target, 11 abstract/workshop/event); 152 attempts.")
    add(out, "Flow", "parent_included", p, ("initially_assessed", set(available)),
        "First 93 minus 5 task exclusions, 2 uncertain versions (40,51), 1 doctoral consortium (167).")
    add(out, "Flow", "recovered", recovered, ("initially_unretrieved", original_gap),
        "For nested screening only. Second 93 = 85 retained + 8 recovered; 47 remain unavailable.")
    add(out, "Flow", "still_unretrieved", missing, ("journals_sought", journals),
        "After recovery. Coverage differs by venue; no weighting or extrapolation.",
        b=("conferences_sought", conferences))
    add(out, "Flow", "metadata_marker", leads, ("still_unretrieved", missing),
        f"Same expression on titles and {abstracts} available abstracts. IDs {','.join(sorted(leads, key=int))}; retrieval leads only.")
    new_titles = {r["title"] for r in unlinked}
    check(len(new_titles) == len(unlinked), "Repeated unlinked rescan title")
    check_followup(missing, hits, rescan)
    add(out, "Flow", "rescan_title_marker", {t for t in new_titles if re.search(PATTERN, t, re.I)},
        ("unlinked_titles", new_titles),
        "95 rescan hits minus 69 linked. Separate from both screens and the 26 purposive comparison reports.")
    add(out, "Flow", "late_only_marker", late, ("no_early_marker", pool - early),
        "29 early to 44 any-page across 2311 pages. No strict additions; marker coverage is not agent recall.")
    add(out, "Flow", "nested_inclusion", a, ("parent_retained", p),
        "First four pages: 25 + 4 marked, 12 + 2 role exclusions. Recovery is not random.",
        b=("recovered", recovered))
    base = ("nested_screen", pool)
    add(out, "Flow", "boundary_included", a | boundary, base,
        "Alternative only: count MarS (195) retrieval as a handoff. Data 3 to 4; trading remains 6. No new shared-book code.")
    audit = load("unmarked_audit.psv")
    possible = select(audit, "decision", "possible", "unclear")
    check(set(audit) == silent and possible == {"140"}, "Unmarked report decisions changed")
    add(out, "Flow", "unmarked_possible", possible, ("unmarked", silent),
        "Actor and endpoint audit: the language pretraining of SpotlightTrader (140) is unresolved.")
    add(out, "Flow", "both_boundaries_included", a | boundary | possible, base,
        "Alternative only: count both MarS and SpotlightTrader. No imputation of other labels.")
    for scenario, uncertain, extra, note in [
        ("early", pool - early, set(), "Only the 29 early passage decisions fixed."),
        ("all_pages", silent, set(), "Also hold the 15 late-context exclusions fixed, including 195."),
        ("retrieval", set(), missing, "Freeze all 93 decisions; add the 47 remaining reports to the candidate frame."),
        ("joint", silent, missing, "Hold the 44 marked decisions fixed; vary 49 unmarked plus 47 unavailable."),
    ]:
        add(out, "Flow", "possible_agent_yield_" + scenario, a, base,
            note + " Yield per candidate, not prevalence among eligible studies.",
            unclassified=uncertain, additional=extra)
    return original_gap, missing, silent


def check_followup(missing, hits, rescan):
    """Reconcile the exploratory discovery roster without editing either dated screen."""
    candidates = {"H" + k: hits[k] for k in missing}
    candidates.update({"R" + str(i): r for i, r in enumerate(rescan, 1) if not r["original_id"]})
    broader = r"\b(agent(?:s|ic)?|[a-z]+bench|[a-z]*reasoning|foundation models?|financial world model(?:ing)?)\b"
    expected = {"H200": "purposive"}
    for k, r in candidates.items():
        text = r["title"] + " " + r.get("abstract", "")
        if re.search(PATTERN, text, re.I):
            expected[k] = "marker"
        elif re.search(broader, re.sub("<.*?>", "", text), re.I):
            expected[k] = "expanded"
    ledger = read("targeted_retrieval.psv")
    check(len(ledger) == len(expected) and
          {r["candidate"]: r["selection"] for r in ledger} == expected,
          "Changed supplementary leads")
    for r in ledger:
        check(candidates[r["candidate"]]["url"] == r["record"] and r["locator"] and
              r["depth"] in {"abstract", "author_passage", "publisher_passage"} and
              r["limitation"] and r["scope_note"], "Invalid supplementary source or locator")


def verify_charts(parent, agents, history):
    for name, chart in [("codes.psv", parent), ("agent_codes.psv", agents)]:
        codes = load(name)
        check(codes.keys() == chart.keys() and all(
            row.items() <= chart[i].items() for i, row in codes.items()), f"Stale chart: {name}")
    for field, labels in {
        "role": {"Trading", "Discovery", "Research", "Simulation", "Backtesting"},
        "endpoint": {"Replay", "Research", "Shared book", "Paper", "Live claim"},
        "step": {"D", "S", "P", "V"},
        "form": {"Method", "Resource"},
        "history": {PRIOR, UNKNOWN},
    }.items():
        check({r[field] for r in agents.values()} == labels, f"Unexpected nested {field}")
    check(all(r["team"] and set(r["team"]) <= set("CFNTUQX") for r in agents.values()),
          "Unknown nested team code")
    people = defaultdict(list)
    for r in read("author_history"):
        check(r["status"] in {"no finance found", "prior finance", "insufficient history", "unadjudicated hits"},
              f"Unrecognized author history: {r['id']}")
        people[r["id"]].append(r)
    check(people.keys() == history.keys() == parent.keys()
          and sum(map(len, people.values())) == 489, "Byline or history frame changed")
    for i, h in history.items():
        p, authors = parent[i], people[i]
        prior = [r for r in authors if r["status"] == "prior finance"]
        negatives = [r for r in authors if r["status"] == "no finance found"]
        credit = PRIOR if prior else PROXY if len(negatives) == len(authors) else UNKNOWN
        check(h["title"] == p["title"] and h["evaluation"] == p["eval"] and h["step"] == p["step"]
              and h["affiliation_set"] == p["team"] and h["history"] == credit
              and int(h["authors"]) == len(authors) and int(h["negative_searches"]) == len(negatives)
              and int(h["linked"]) == sum(bool(r["author_id"]) for r in authors)
              and all(r["author_id"] and int(r["prior_count_if_available"]) > 0
                      and r["finance_candidates"] == "0" for r in negatives)
              and bool(prior) == bool(h["source"]) and p["human_review"] == "pending",
              f"History/parent conflict: {i}")
    mapping = {"B": "Replay", "F": "Research", "O": "Research", "I": "Shared book"}
    online = {"simulated funds": "Paper", "live claim, funding unclear": "Live claim"}
    for i in agents.keys() & parent.keys():
        p, a = parent[i], agents[i]
        endpoint = online.get(p["live_status"]) if p["eval"] == "L" else mapping.get(p["eval"])
        check(a["team"] == p["team"] and a["history"] == history[i]["history"]
              and a["step"] == p["step"] and a["form"] == {"M": "Method", "R": "Resource"}.get(p["form"])
              and a["endpoint"] == endpoint, f"Parent/nested chart conflict: {i}")
    check(agents["249"]["history"] == UNKNOWN and agents["255"]["history"] == PRIOR
          and agents["255"]["anchor"] == parent["172"]["url"], "Check recovered histories")
    check(select(parent, "eval", "A") == select(parent, "live_status", "explicit real account") == {"66"}
          and select(parent, "eval", "L") == select(parent, "live_status", *online) == {"225", "252"},
          "Real account, simulated funds and funding unclear must be distinct")

    return verify_crosstabs(parent, history)


def verify_crosstabs(parent, history):
    topics = {name: select(parent, "step", code) for code, name in STEPS.items()}
    histories = {key: select(history, "history", key) for key in (PROXY, PRIOR, UNKNOWN)}
    versions = {key: select(parent, "version", key) for key in ("author", "proceedings")}
    teams = defaultdict(set)
    for i, r in parent.items():
        t = set(r["team"])
        check(t and t <= set("CFNTUQX"), f"Unknown team code: {i}")
        label = ("Finance-linked" if t & set("FQ") else "Tech, no F/Q" if "T" in t else
                 "Computing only" if t == {"C"} else "Other known academic" if t <= set("CN")
                 else "Unresolved remainder")
        teams[label].add(i)
    for name, groups, field in [("topic_eval", topics, "eval"), ("topic_form", topics, "form"),
                                ("history_topic", histories, "step"), ("versions", versions, "eval"),
                                ("team_eval", teams, "eval"), ("team_topic", teams, "step")]:
        rows = read(name)
        groups = dict(groups)
        check(set().union(*groups.values()) == parent.keys(), f"Missing group: {name}")
        if name != "history_topic":
            groups["Total"] = set(parent)
        check(len(rows) == len(groups) and {r["group"] for r in rows} == groups.keys(), f"Groups: {name}")
        for r in rows:
            ids = groups[r.pop("group")]
            counts = Counter(parent[i][field] for i in ids)
            if name == "history_topic":
                counts["forecast_only"] = len(select(parent, "eval", "F") & ids)
            check(int(r.pop("n")) == len(ids) and counts == Counter({k: int(v) for k, v in r.items()}),
                  f"Stale cross-tab: {name}")
    check(len(teams["Computing only"]) == 9 and len(teams["Finance-linked"]) == 12
          and [len(histories[key]) for key in (PROXY, PRIOR, UNKNOWN)] == [4, 53, 28],
          "Check affiliation/history denominators")
    return teams, histories


def synthesize():
    out = []
    parent, agents, history = load("evidence"), load("agent_evidence"), load("team_history")
    original_gap, missing, silent = selection(out, parent, agents)
    teams, histories = verify_charts(parent, agents, history)
    p, a = set(parent), set(agents)
    broad, nested = ("parent", p), ("agents", a)
    signals, policies, data = [select(parent, "step", s) for s in "SPD"]
    f, other, offline, mechanics, interactive, online, account = [
        select(parent, "eval", e) for e in "FOBXILA"]
    trading = select(agents, "role", "Trading")
    replay, research, shared = [select(agents, "endpoint", e) for e in ("Replay", "Research", "Shared book")]
    check(len(trading) == len(replay) == 6 and trading - replay == {"225", "252"}
          and replay - trading == {"172", "255"} and research == {"213", "217", "226", "228", "249"}
          and shared == select(agents, "role", "Simulation") == {"233", "261"},
          "Recheck role and endpoint crosswalk")
    add(out, "RQ1", "forecast_only_by_topic", f, ("signals", signals),
        "F is an endpoint, not a topic. Other signal endpoints include offline fit (ID 2) and an account claim (ID 66).",
        b=("other_topics", p - signals))
    add(out, "RQ1", "offline_decision_by_topic", offline, ("signals", signals),
        "B includes historical and synthetic decisions; no credited order-level response.", b=("portfolios", policies))
    add(out, "RQ1", "replay_by_role", replay, ("trading", trading),
        "Trading without replay: 225,252. Replay outside Trading: 172,255. Roles are not workflows or endpoints.",
        b=("other_roles", a - trading))
    add(out, "RQ1", "validation_primary", select(agents, "step", "V"), ("trading", trading),
        "The remaining trading reports contribute portfolio policies.")
    add(out, "RQ1", "parent_forecast_among_research", f, ("research_endpoint_linked", research & p),
        "213 and 228 have evaluated workflows ending in F; 217 and 226 are O. Recovery 249 has no parent evaluation.")

    tech, finance = teams["Computing only"], teams["Finance-linked"]
    strict = {i for i in finance if not set(parent[i]["team"]) & set("UX")}
    proxy, prior, unknown = [histories[g] for g in (PROXY, PRIOR, UNKNOWN)]
    add(out, "RQ2", "discipline_unspecified", {i for i in a if "U" in agents[i]["team"]}, nested,
        "U denotes at least one unspecified academic/research discipline; not an absence of expertise.")
    tech_firm = {i for i in a if "T" in agents[i]["team"]}
    add(out, "RQ2", "trading_by_affiliation", trading, ("agents_with_T", tech_firm),
        "All three T reports are TU. No inference about individual authors or company behavior.",
        b=("agents_without_T_code", a - tech_firm))
    add(out, "RQ2", "proxy_in_computing_only", proxy, ("C_only", tech),
        "C-only byline and no prior finance found are different proxies; four C reports have prior finance, three unresolved.")
    add(out, "RQ3", "forecast_by_affiliation", f, ("C_only", tech),
        "Archived team_eval precedence: any F or Q overrides unknown U/X co-affiliation.", b=("any_F_or_Q", finance))
    add(out, "RQ3", "forecast_by_affiliation_strict", f, ("C_only", tech),
        "Sensitivity to excluding every U or X, not just the unresolved remainder.", b=("F_or_Q_no_UX", strict))
    add(out, "RQ3", "forecast_by_history", f, ("no_finance_found", proxy),
        "Known outcomes fixed. Allocate unresolved non-F to proxy and F to prior for lower; reverse for upper. "
        "Report-level hypothetical labels, not imputations about people.", b=("prior_finance", prior), unclassified=unknown)
    add(out, "RQ3", "forecast_unresolved", f, ("unresolved_history", unknown),
        "Included in the allocation bounds, not in either observed rate.")
    add(out, "RQ3", "unresolved_by_endpoint", unknown, ("interactive_or_L", interactive | online),
        "All I and L reports lack resolved publication history; L is not funded evidence.",
        b=("remaining_parent", p - interactive - online))
    add(out, "RQ3", "documented_proxy", select(agents, "history", PROXY), nested,
        "Six prior-finance reports; 255 uses the earlier 172 byline, not the parent history search. "
        "Vary nine unresolved; no observed proxy contrast. Isolated forecasts screened out.",
        unclassified=select(agents, "history", UNKNOWN))

    for metric, event, detail in [
        ("no_market_experiment", select(parent, "eval", "N"), "N: theory or argument without a coded market experiment."),
        ("forecast_only", f, "F only: narrow prediction endpoint."),
        ("forecast_fit_or_offline_decision", f | other | offline,
         f"{len(f)} forecasts + {len(other)} other offline analyses + {len(offline)} offline decisions; not all observer-only."),
        ("simulated_mechanics", mechanics, "X is not credited shared-state response."),
        ("interactive", interactive, "I includes training interaction in 83, not necessarily a responsive final test."),
        ("online_or_unclear", online, "L: simulated funds (225) or a live claim with funding unclear (252)."),
        ("explicit_account", account, "A is an author account claim, not audited P&L or identified impact."),
    ]:
        add(out, "RQ4", metric, event, broad,
            detail + " Freeze 85 labels; allow all 55 initially missing to enter, including 8 never parent-charted.",
            additional=original_gap)
    add(out, "RQ4", "interactive_by_topic", interactive, ("data_infrastructure", data),
        "All I reports are infrastructure (83,195,233,261), not necessarily interventions by the tested policy.",
        b=("other_topics", p - data))
    add(out, "RQ4", "account_by_version", account, ("non_author_copy", select(parent, "version", "proceedings")),
        "Removing author copies drops 66 and 252; two I reports and simulated-funds 225 remain.",
        b=("author_copy", select(parent, "version", "author")))
    add(out, "RQ4", "shared_book", shared, nested,
        "Both are Simulation roles. Freeze the 93 decisions; up to 47 additional agent reports, arbitrary endpoints.",
        additional=missing)
    eligible_credit = (silent - p) | (silent & interactive)
    add(out, "RQ4", "shared_book_lexical", shared, nested,
        f"Freeze 44 marked decisions. If Shared book requires I where parent-coded, only {len(eligible_credit)} "
        f"of {len(silent)} unmarked texts can add credit. Lower: all without credit ({len(shared)}/{len(a | silent)}); "
        f"upper: only those with credit ({len(shared | eligible_credit)}/{len(a | eligible_credit)}).",
        additional=silent, can_add_credit=eligible_credit)
    add(out, "RQ4", "shared_book_trading", shared, ("trading", trading),
        "Four replay, one paper (225), one live claim with unclear funding (252). Freeze the 93 decisions; "
        "up to 47 additional trading-role reports, arbitrary endpoints.", additional=missing)
    add(out, "RQ4", "account_linked_agents", account, ("agents_with_parent_chart", a & p),
        "A codes only. Vary the two uncharted recoveries, not actual use of capital.", additional=a - p)

    for sample, chart, method, resource in [("parent", parent, "M", "R"), ("agents", agents, "Method", "Resource")]:
        sp, dv = select(chart, "step", "S", "P"), select(chart, "step", "D", "V")
        add(out, "RQ5", "methods_" + sample, select(chart, "form", method), ("signal_portfolio", sp),
            "Primary forms only. Risk, execution and operations excluded from this contrast.",
            b=("data_validation", dv))
        if sample == "parent":
            add(out, "RQ5", "resources_parent", select(chart, "form", resource), ("data_validation", dv),
                "Other contribution types remain in the denominators.", b=("signal_portfolio", sp))
        else:
            check(select(chart, "form", resource) == dv, "Recheck nested forms")
    add(out, "RQ5", "risk_execution_operations", select(agents, "step", "R", "E", "O"), nested,
        "No primary focus is not absence of a component. All eight D/V contributions are resources.")

    verification(out, parent, agents)
    check(len({(r[0], r[1]) for r in out}) == len(out), "Duplicate audit metric")
    return out


def verification(out, parent, agents):
    p, a = set(parent), set(agents)
    broad, nested = ("parent", p), ("agents", a)
    pages = load("resource_checks")
    checked = select(pages, "status", "200")
    check(checked == pages.keys() and len(checked) == 13 and checked <= p, "Page checks changed")
    for chart, field in [(parent, "checked_page"), (agents, "artifact_page")]:
        check(all(r[field] == (pages[i]["url"] if i in pages else "") for i, r in chart.items()),
              f"Page checks and charted URLs differ: {field}")
    for label, frame in [("parent", broad), ("agents", nested)]:
        add(out, "RQ6", "located_project_pages_" + label, checked, frame,
            "All selected links returned HTTP 200. Others untested; range for reachable pages, not executable artifacts.",
            unclassified=frame[1] - checked)
    cues = read("audit_cues")
    check(len(cues) == len({(r["id"], r["page"], r["domain"]) for r in cues}) == 504
          and Counter(r["domain"] for r in cues) == {"cost": 194, "time": 165, "operational": 81, "feedback": 64},
          "Check keyword cue ledger")
    for domain, event, note in [
        ("operational", select(parent, "eval", "L", "A"), "L or A endpoint. No operational cue for paper trading in 225."),
        ("feedback", select(parent, "eval", "I"), "I endpoint. No feedback cue for 83."),
    ]:
        marked = {r["id"] for r in cues if r["domain"] == domain} & p
        add(out, "RQ6", domain + "_cue_overlap", event, ("cue_present", marked),
            note + " Keyword presence is not validation.", b=("no_archived_cue", p - marked))
    cost = {r["id"] for r in cues if r["domain"] == "cost"} & p
    offline = select(parent, "eval", "B")
    add(out, "RQ6", "cost_keyword", cost, ("offline_decision_B", offline),
        f"{len(cost)} cost-cued reports in total. No structured per-report indicator of cost treatment in the chart.",
        b=("other_endpoints", p - offline))
    defaults = {i for i, r in parent.items() if all(r[k] == "not established" for k in
                ("net_cash_pnl", "production_operations", "incident_remedy_retest"))}
    check(defaults == p, "Recheck operational evidence; default codes have changed")
    add(out, "RQ6", "operational_fields_defaulted", defaults, broad,
        "build.py defaults net cash P&L, production operations and incident/remedy/retest to 'not established'. "
        "Not independent negative observations.")


if __name__ == "__main__":
    results = synthesize()
    path = DATA / "review_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as target:
        csv.writer(target, lineterminator="\n").writerows([FIELDS, *results])
    print(f"Wrote {len(results)} report-level contrasts and scenarios to {path}")
