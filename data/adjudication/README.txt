Independent verification kit | uncompleted forms, not an independent review

Two human readers should work on separate copies before seeing any prior labels,
the paper's tables, full_text_screen.csv or each other's decisions. Give readers
these instructions and the forms, not the scored package. A reviewer code and date are
required for a decision. Preserve both originals and record any resolution
separately with reasons, version, page and adjudicator. Blank means pending.

conference_priority.csv: 50 streamlined 6-conference Study 1 priority records
(all 16 retrieved conference LLM agents, all non-offline X/I/L/A conference
reports, Wave-2 boundary recoveries, and a stratified conference sample),
paired with metrics.csv (20 computational recomputation checks) for a 70-item
conference-aligned human adjudication protocol. Score completed copies with:
  python3 -B scripts/adjudication_irr.py --rater-a a.csv --rater-b b.csv --write-tex

screen.csv: 266 shuffled full-archive parent title records (archived 15-venue
frame preserved unchanged). T001 is row 1 of hits.csv.
Screen published reports from 2023 onward on tradable instruments, trading
decisions, execution or market environments. Exclude generic time-series
demonstrations and financial language tasks without a tradable target.
Do not treat a preprint as a distinct publication; link the version read.
Check the publication record, duplicates and screening decision first. Seek
an authorized copy of every potentially relevant text. Missing is a retrieval
status, never a negative finding. Read all pages, including appendices. Mark
the principal LLM role, the D/S/P/R/E/V/O function, contribution and endpoint
separately. Note whether an evaluated choice, feedback-driven revision or
substantive decision handoff occurred. Distinguish a model that only generates
code from a model controlling orders or generating an input for a simulator.
Record funding, net cash performance and incident/retest evidence separately.
Code teams only after task labels are frozen. Absence of affiliation or a
failed author identity search is unresolved, not a pure-tech classification.
For the nested screen, require an evaluated LLM choice of tool or action,
revision based on observations, or substantive handoff to another decision
stage. Exclude isolated forecasts, static LLM features, one-pass code
generation and policies entirely controlled by non-language models.
Flag boundary cases for arbitration rather than inferring an employer's role.
For each report primarily evaluating offline trading decisions, execution
mechanics or an interactive market, record three separate items. Does
quantity affect the trader's unit cost or fill fraction beyond flat fees?
Does an action change the market seen by subsequent orders? Is another
participant's execution compared with and without a focal order? Use
positive, unclear or not_located with page references for each. Distinguish
evaluated generator behavior from downstream policy tests. Keep
feedback_audit.psv masked until both readers have finished.
Use D data and market infrastructure; S signals; P portfolio; R risk;
E execution; V validation; O operations. Separate laboratory artifacts,
historical replay, interactive simulations, prospective paper trading and
live claims. Funded capital requires its own affirmative evidence.

For any eligible agent report, assess the next fields independently of its
primary role and endpoint. Record yes, unclear or not_located with PDF pages
and a short rationale per field. Does the model control orders or portfolio
actions directly, by delegation or by generating a standing rule? Separately
mark whether model factors instead feed a fixed allocation procedure. Does
shared matching in the evaluated agent run change another participant's
opportunity? Are economic returns evaluated, including group or factor
portfolios? Is another trader's execution compared with and without a
particular order from a matched state? A documented software feature is
not an evaluated intervention. Do not consult overlap_audit.psv first.

context.csv: N = 18 Anthology cases; V = 26 journal/web comparisons;
U = 26 unlinked supplemental titles to check for eligibility and duplication.
For these groups preserve the source and evidence depth. Never pool them with
the nested screen unless a harmonized search and screening plan is run.

metrics.csv: a separate researcher should recompute the listed checks from raw
inputs without consulting reported outputs. Record the program/version,
unit, counts, value, discrepancies and any uncertainty. The input directories
are relative to qtagentbench/results/. Report indeterminate requests explicitly.
No generated worksheet, software check or model output supplies human sign-off.

For reports claiming their own live orders or a real account, check the
opening and closing balances, all dated fills, fees, funding and external
flows (including explicit zeros) before crediting a reconciled ledger.
Distinguish percentages relative to an index, estimates, paper balances
and realized account cash. Require a dated live incident, an applied remedy
and a linked retest for an operating lesson. Record unassessed fields
separately from an explicit negative. Do not consult operations_audit.psv
or targeted_retrieval.psv before recording independent judgments.
Keep agent_crosscode.psv and unmarked_audit.psv masked as well.
For the controller calculation check the full product of decoder ranges,
not just one- and two-field changes. Establish a lower bound for the
specified menu separately from constructing a set of that size. For
event attribution, distinguish changing the status of an observed event
from changing the quantities traded or observing a new market day.
