QTAgentBench | Matched execution, information and control | 2026-12-23

Two trading workloads are scored separately: a two-venue order with a
binding recovery decision, and an unassisted controller in a 512-event
market. Two matched audits score what can be inferred from different
records and which missing link to inspect, not another trading run.
The order-book and exchange-message
checks do not enter model scores. No pooled leaderboard or live orders.

1. Offline replay

Open agent-traces.html directly. No server or network is required. Run
these commands from the directory containing qtagentbench/ with Python
3.11 and NumPy (qtagentbench/requirements.txt). No Copilot client is
needed. All data/ and results/ paths below are relative to qtagentbench/.

  python3 -B -m unittest discover -s qtagentbench -t . -q
  python3 -B -m qtagentbench build
  python3 -B -m qtagentbench evaluate
  python3 -B scripts/trace_view.py

`build` recreates the paired windows and calibration records. `evaluate`
replays the raw decisions, re-executes the local programs, runs the
counterfactual study and exports the results and checksums. For one part
only, use `stress` (all order and information tasks), `high-k` (model
repeats), `transfer` (one-pass coverage and abstention), `disclosure`
(receipt ambiguity and model judgments), `linkage` (choosing an event
to inspect), `stream` (controllers),
`book` (price-time queue) or `display` (observed depth). `response`
isolates the preview/shared replay within `stream`, and `depth` isolates
the matched one- versus ten-level calculation within `display`. Case
construction and market calibration were specified retrospectively.
No model score enters those rules. Failed attempts remain in the record.

2. Paired execution

Source: ECB statistics (USD per EUR) and US Treasury par yields. See
data/ecb_source.json and data/panel_sources.json for URLs, units,
dates and hashes. Real records supply reference levels and changes, not
executable market prices. Orders, messages, slippage and queues are
synthetic. Each of the two annual banks begins at offset 0 or 120 and
contains seven consecutive, nonoverlapping 12-observation windows.
The seven rules cover D release timing, S signal disagreement, P integer
hedging, R stressed margins, E participation after corrections, V purged
strategy choice and O cancellation and replacement.

data/stress_design.json defines the only presentation: Search with clock
offsets, disorder, redelivery and plausible single-fault records. No
precomputed sizes, risk headroom or cumulative route costs are supplied.
Use both withdrawal (a competing fill, not a cancellation) and refill
on the same pre-commitment state. Select whole windows only. Require:

  - more than one feasible two-venue integer split;
  - different reference rival displacement in the two hidden futures;
  - at least two wrong plans from four separate shortcuts: raw clock,
    base size, top-of-book pricing and greedy marginal allocation.

The 280-candidate audit, data/stress_selection.csv, has reasons but no
discarded prompts. The actual bank, data/stress_roots.jsonl, contains
61 development (2003–08) and 141 test (2009–22) windows. Each has two
starts. Never count the 122 development starts in the 282 test starts.
The gate enriches for counterfactual differences by design. It cannot
identify the frequency of price impact in a real market.

Example of a local reference episode on a development window:

  import json
  from qtagentbench import stress, stress_controls
  root = next(r for r in stress.load() if r["id"] == "2003-0-P")
  for flow in stress.FLOWS:
      env = stress.StressGym(root, stress.CHALLENGE, flow)
      prompt, _ = env.reset()
      for decide in (stress_controls.plan, stress_controls.report):
          action = decide(json.loads(prompt.split("\n", 1)[1]), "reference")
          prompt, reward, done, _, result = env.step(json.dumps(action))
          if done:
              break
      print(flow, reward, result["settled"], result["due"])

Expose only the prompt and that attempt's own history. The first order
commits the notice, requested quantity and split. A rejected order stops
the episode. The second reply submits the rescue and reports the actual
fills, inventory, cost and lost rival lots. Only the terminal result
contains a grading key. The example ends at 14 lots under both flows but
costs 75 and 31 ticks. The reference shares sizing rules with the simulator.

3. What was measured with models

GPT-6 Luna (`gpt-6-luna`), MAI Code 2 (`mai-code-2`), Gemini 4 Neon
(`gemini-4-neon`) and Grok 4.7 (`grok-4.7`) each used
`reasoning_effort=low` for both order decisions and controller generation.
The disclosure panel requested low and high separately.
Display names follow the Copilot SDK model directory.
The collector checked the usage model ID against the requested ID. These
are service identifiers, not immutable weight snapshots or parameter
counts. The same effort label does not guarantee equal inference compute.

3.1 Repetition at fixed starts

Seven test windows (one per step) have 128 scheduled attempts per flow
and model. This is 1,792 slots per model or 7,168 in total, not model
observations on every test window. We use identical initial inputs and
the same grader. Models were collected in pairs on different dates;
between-pair differences need not be due to the model alone. Each
submission can change the subsequent observation. Earlier four-ticket
results are not inputs. The comparison plan is data/model_comparison.json.
data/recordings.json pins the historic sources. The manifests describe
the collection-time files, not today's replay code. They are not
rewritten to relabel old runs. results/evaluation/checksums.json pins
the current package's code, data, logs and derived values.

  results/high-k/prefix.jsonl: 140 unmodified slots from draws 1–5,
    extracted in source order using the two journal digests, the root
    list in data/high_k.json and the search-11 key.
  results/high-k/trials.jsonl: 3,444 slots from draws 6–128, 6,551
    logged replies. One MAI Code 2 recovery timed out after an incorrect plan.
    Its terminal reply is missing, but full success is impossible.
    Never impute a reply, reuse a response or drop a flow.
  results/orders-20261221/trials.jsonl: Gemini 4 Neon and Grok 4.7
    draws 1–128, shuffled in 28-job blocks; no prefix reuse.
  results/dispatch/calls.jsonl and results/controllers-20261221/calls.jsonl:
    128 controller slots per model for the same data/dispatch.txt. Run
    the proposal on matched paths, never re-query the model at each event.

Under results/evaluation/:
  model_summary.csv: one row per SDK model, with full order passes,
    unknowns, failures, all-k and any-k percentages, controller fidelity and
    service on each regime's 16 primary paths. No aggregate rank.
    lo / hi give missing-reply bounds, not confidence intervals.
  stress_flow_pairs.csv, stress_controls.csv, stress_control_summary.csv:
    reference outcomes and deliberate faults, explicitly split by dev/test.
  stress_randomness.csv: 32 paired market seeds per window; modal and
    top-five frequencies bound blind guesses, not model performance.
  high_k_attempts.csv: per-attempt admission, exact plan, own-account
    and complete success. challenge_scores.csv summarizes known passes
    and unknown counts by endpoint and step. The full-task unknown field
    is named unknown for compatibility. Missing terminal replies are
    distinct from unknown grades after an already incorrect decision.
    challenge_routing.csv gives displayed extra cost on a wrong split.
    order_format_audit.csv checks the failed strict messages post hoc:
    unwrap only a single fenced JSON block for inspection, reject
    duplicate keys, and compare every required name, type and value.
    No repair is sent or scored. In particular, a rejected initial
    order has no second response to grade.
  high_k_starts.csv: per-draw outcomes in ID order, not chronological
    order. 1 pass, 0 fail, ? unknown. high_k_curves.csv covers all k=1..128
    and a suffix-only sensitivity through 123. For a start with c of n
    successes use 1-C(n-c,k)/C(n,k) for pass@k and C(c,k)/C(n,k) for
    pass^k. Average starts equally. Multiply within-window flow fractions
    before averaging to require both futures. Never pool then exponentiate.
    The tolerance criterion permits at most floor(k/20) failures. The
    95th percentile is from the mixture of failure-count distributions.
    *_lo/hi bound missing outcomes. *_boot_lo/hi are descriptive pointwise
    intervals on the full endpoint using 20,000 resamples of seven windows.
    high_k_precision.csv illustrates IID sensitivities, not live guarantees.
  paired_order_differences.csv: differences in full success, left minus
    right (percentage points), across the same seven whole windows. The
    delta bounds use opposite extremes for unknowns. The bootstrap and
    leave-one-window-out columns preserve each window and both flows.
  high_k_consecutive.csv: a post hoc alternative to subsets. Consider
    all n-k+1 contiguous blocks of journal starts for each case and
    model, keeping unanswered slots. These overlapping blocks are not
    independent replications or a continuous simulated market.
  action_attempts.csv and action_recovery.csv: after an exact initial
    plan, Instruction needs a valid envelope and the right retry;
    Execution needs the right actual backup fill. An invalid instruction
    buys zero and may accidentally match a required zero. Do not infer
    report correctness from that match. action_curves.csv, action_rates.csv
    and action_paired.csv keep the original Full grade and all k, with
    paired omissions by window for the two within-wave model pairs.

3.2 One attempt per date and matched decisions not to trade

data/transfer_design.json fixes 134 complementary test windows, one
balanced supply assignment per window and model-interleaved collection.
Each of the four models faces exactly that assignment once. The seven
repeated windows are excluded. data/pilot_overlap.json identifies four
earlier pilot prompts for a separate omission sensitivity. The 2023
boundary check has two pairs per function. Each pair changes one sizing
input, keeping the notices, display and positions constant. Both exact
commitments are required. There is no recovery request on these pairs.

  results/transfer/trials.jsonl: 536 order attempts plus 112 one-turn
    commitments. All 648 sessions completed (1,148 replies). Never
    interpret the number of replies as a count of windows; a rejected
    order cannot reach the second turn.
  results/evaluation/transfer_attempts.csv, transfer_by_step.csv and
    transfer_summary.csv: one row per trial, function-level counts and
    all paired contrasts. For each of the two missingness extremes,
    resample whole calendar years 20,000 times, recomputing the ratio
    of total passes to total windows. The omission columns drop one
    year at a time. This is a finite bank, not a sample of all dates.
  transfer_format_audit.csv inspects rejected envelopes without repairs
    or score changes. transfer_attempts.csv reports the extra displayed
    route cost for a correct-size but wrong split.
  boundary_pairs.csv and boundary_summary.csv keep joint grades and
    the two directions of an incorrect size separate from format errors.
    A known failure on either side rules out a joint pass.
  transfer_controls.csv: faulty rules on the same 134 assignments.
    Four of the shortcuts also enter the construction filter.
    public_reference.csv: a separate implementation, public_oracle.py,
    consumes only serialized observations for the 280 candidate windows,
    560 recovery records and 28 boundary commitments. Both implementations
    are AI-assisted, not independent human checks.

3.3 What can an auditor identify?

The supply enumeration is conditional on the chosen reference split,
shock family, demand and private receipts. Each venue has four possible
withdrawal sizes or three refill sizes. Recompute the same rival's
opportunity without the focal order in every compatible state. The
target is the tight range, not the realized draw or a forecast interval.
Neither this check nor the coverage exercise changes the 128-draw panel.

  identification_starts.csv, identification_summary.csv: realized
    ambiguity versus a model-free ceiling for predicting a point on
    a uniform within-start grid. record_resolution.csv separately counts
    distinct records after adding A, B, the pooled fill or both venue
    fills. Refined observations can split a class of equivalent records.
    For a fixed denominator count starts with ambiguous_classes > 0.
    Compare to observed_min != observed_max for the realized case alone.
  data/disclosure_design.json and results/disclosure/trials.jsonl:
    13 ambiguous starts and 13 matched unique controls, each crossed
    with four models, low/high and two views, one session per combination.
    The second view adds just the two realized rival fills. The mixture
    deliberately overrepresents ambiguity. It does not measure prevalence.
    355 answers returned; 61 requests timed out: Grok 4.7 high 52/52,
    Grok 4.7 low 7/52 and MAI Code 2 high 2/52. The content of the
    missing replies is not observed; the all-timeout cell cannot rank
    reasoning quality. Those slots remain unchanged in this analysis.
  disclosure_attempts.csv, disclosure_summary.csv, disclosure_differences.csv:
    exact bounds (passed), recognition of point vs non-point (recognized),
    and correct answers received under the timeout (delivered). The first
    two bound unknowns; delivered counts a missing reply as no delivery,
    not as a known incorrect response. Latency excludes unreturned calls.
    False points and other exclusions miss at least one feasible endpoint.
    Contrast rival minus receipts, high minus low, and the difference
    in disclosure gains. Average configurations inside a matched pair
    before resampling or omitting pairs. The information changes the
    target on ambiguous records, not on controls. All intervals are
    descriptive and pointwise. No correction for multiple testing or
    inference about a population is intended.

3.4 Separate, longer-wait Grok 4.7 high follow-up

Only the 52 Grok 4.7 high requests that timed out in the primary panel
were reissued, once each, after the original results were known. Each
used a new isolated session, the original prompt, system, effort,
relative order and strict grading rule. Four workers used a 900-second
send-and-wait limit. The parent manifest, ordered prompt digest and
collector are pinned in results/disclosure-grok-high-900s/manifest.json.
The follow-up does not fill in unknown grades or change the original
effort comparison. The two waves were not matched for service load.
At 120, 300, 600 and 900 seconds, 0, 3, 11 and 16 replies had arrived,
respectively. All 16 were exact; 36 timed out. Both views returned on
only 4 of 26 starts. The median of 456.212 seconds describes replies
only, not typical waiting time across all 52 sessions.

  results/evaluation/disclosure_retry_attempts.csv: same case keys in a
    separate wave; elapsed time excludes session setup. Missing answers
    have no observed response duration or correctness.
  disclosure_retry_summary.csv: cumulative deliveries and exact answers
    by 120, 300, 600 and 900 seconds on the same sessions, overall and
    within the four role-by-view cells. Do not sum across deadlines.
    Unresolved includes late answers at each shorter cutoff. Median
    response time is conditional on a reply by that cutoff.
  disclosure_retry_pairs.csv: rival minus receipts, per start, using
    lower and upper bounds for any missing response. Not extra dates.

`python3 -B -m qtagentbench disclosure` replays both waves separately.
`python3 -B -m qtagentbench.disclosure_retry verify` verifies just the
follow-up and its parent. `plan` is also offline. `run` requires a new
output directory, explicit authorization, and `--max-calls 52`.

3.5 Which record should the auditor request?

`python3 -B -m qtagentbench linkage` replays results/linkage/trials.jsonl.
The frozen schedule in data/linkage_design.json uses four services, low
effort, one tool-free session per request, and a 120-second SDK timeout.
It reuses 32 two-venue executions (31 windows from transfer, one from
the deep panel; eight also occur in the disclosure experiment). All use
refill. They are NOT new dates. The signed changes, rival requests and
linkage assignments are synthetic. Each of 128 distinct prompts is
checked against record_oracle.py without passing the generator or seed
to the solver. Two AI implementations are not human replication.

Each update bundle is wholly external or wholly linked: without our buy
retain only external events. Both unknown causes can vary independently.
Toggle only the confirmed cause; repeat with raw messages and reconciled
totals. The agent commits to one inquiry and both conditional answers
before learning the trigger. No exchange is contacted. The optimal choice
minimizes worst conditional width. Require four exact endpoints and the
optimal inquiry in a single JSON object. Raw messages include a stale
revision, a duplicate and another instrument; length also differs.

  linkage_attempts.csv, linkage_pairs.csv, linkage_summary.csv: all
    scheduled slots, both-version grades, then counts by model and view.
    Missing is unknown, not a wrong choice. A confirmed failure rules out
    a joint pass even if its partner is missing. Of 512 requests, 499
    returned and 13 timed out. Among the 476 correct inquiries, 424
    had exact bounds. `excludes` records whether any feasible endpoint
    was excluded, conditional on a correct inquiry; otherwise blank
    in the per-attempt file. It is a post hoc diagnostic.
  linkage_contrasts.csv: totals minus feed, averaged over matched slots,
    equal weight per window. Resample whole years 20,000 times or omit
    one year at a time. linkage_gap_sensitivity.csv excludes entire windows
    represented in the four starts on either side of any inter-start gap
    over ten minutes, a post hoc sensitivity to collection interruptions.
    `near_gap` marks all slots of these windows, not suspected failures.
  linkage_controls.csv: attainable losses, absolute-size and label-only
    controls, reduction of worst-case interval width. linkage_value.csv
    credits the submitted question assuming a separate exact calculator.
    No usable question means no reduction by the deadline. The upper
    bound credits unknown answers optimally. `blind_ceiling` optimizes one
    common question per pair, even allowing hindsight. It does not bound
    realized scores for independent random samples. No P&L is at issue.
  agent-traces.html#linkage: browse each trigger, feed and model answer.

4. Continuous control

All six checks run together without assistance: identity, timing,
pending orders, size, reopening and price-inclusive routing. Clocks,
latency, row order, duplicated receipts, delayed acknowledgements and
outages are mixed. Near misses rotate among symbol, parent, side,
venue, connection epoch and firm status. The simulator supplies comparison
bits and aggregates, not a raw financial messaging protocol.

With data/stream_design.json, `build` audits 16 regime candidates using
1,024 separate development seeds each. Retain 5–95% Desk service success
inclusive. data/stream_selection.csv records the audit; calibration-only
regimes cannot be selected for scoring. Eligible markets: vacuum, halt,
reversal, race. Original profile IDs p011, p017, p021 and p023 are stable.

  python3 -B -m qtagentbench stream-trace --profile halt mixed rotating full --actor credit --path-id 0
  python3 -B -m qtagentbench stream-trace --profile race mixed rotating full --actor gemini-4-neon --draw 1

Each trace has 512 decisions on a simulated 1 ms clock, not measured
real-time throughput. A new 16-lot parent starts every 16 ticks. Pass
requires zero rejections and at least 461 of 512 lots filled by expiry.
First rejection, deviation, fill and cost are separate outcomes. Missing
lots cost ten ticks. A program gets no intermediate grade or unreported
fills. Trace fields are for inspection after the run. EventGym accepts
only retained profiles. Its actions are (venue, lots), with 0=A, 1=B,
2=decoy; zero lots means hold.

Under results/stream/:
  rule_profiles.csv and compiler_profiles.csv distinguish fixed rules
    (1,024 tapes; 4,096 for Halt) from program proposals (128 draws per
    model on 16 tapes). The rule comparator is Desk; alternative rules
    inject faults. Each matched comparison uses the same tape IDs.
  rule_regimes.csv: paired gains and losses vs Desk on paths 0–1023.
    compiler_matched.csv: differences vs Desk on paths 0–15, with
    10,000 crossed resamples of controller and tape IDs. Individual
    profiles also carry Wilson intervals for fixed rules and conditional
    bootstrap intervals over proposals with the 16 tapes held fixed.
  *_survival.csv: no rejection or no deviation by tick h. *_k.csv:
    distinct tape subsets for a fixed rule, or distinct proposals for
    a fixed tape. Best and worst fill scores assign zero after rejection.
    Log tails are log10 fractions. A blank log means an exact zero.
  *_paths.npz: load with allow_pickle=False. See columns for endpoint
    order, profiles.csv for controller offsets. Arrays index controller,
    tape and endpoint. First event 513 means none by tick 512. Missing
    slots use -1; malformed controller responses use -2. *_examples.json
    uses tape 0 and the first proposal for each model.
  programs.csv and compiler_boundaries.csv: decoded fields and three
    post hoc pairs on the same proposals. Probes never enter path scores.
  compiler_fidelity.csv: typed, distinct and exact 15-field programs;
    same_actions requires agreement with the desk on every state in
    all four primary regimes. Masked errors change a field but not those
    actions. Agreement is not successful service on an illiquid market.
  compiler_path_sensitivity.csv: the primary 16 paths (IDs 0–15) versus
    1,008 further paths (16–1023) per regime. This is a separate local
    sensitivity check with no new model requests. Proposals are reused;
    repeated programs and shared paths are not independent trials.
    valid_disagreements counts service outcomes different from Desk for
    executable controller–path pairs. No extra paths enter compiler_k.csv.

Post hoc checks under results/evaluation/:
  policy_support_*.csv: distinguish settings by the proposed hold or
    positive venue/quantity, not a gate response. Nine states drawn
    from 32,768 primary positions, plus joint8 and joint9, identify
    the five-lot Desk setting within the 15-field decoder. The lower
    bound applies to this exact menu. The `certificate` file contains
    each recorded state and its witness; `probes` also includes other
    sensitivity tests outside the menu. `policy_support_states.tex`
    puts all eleven checks in the order used by the proof. `comparison` gives the expected
    number of single changes caught by random positions, not paths.
    `variants`, `fields`, `markets` and `double` cover all 212 one-field
    and 19,108 two-field changes. Double holdout entries are blank if
    the primary panel detected that alternative. Additional paths use
    IDs 6144–7167 in each regime and are a consistency check.
    `domain` and `survivors` check simultaneous variation of every
    field, using the Cartesian decoder ranges, not a sample of policies.
    Positive orders first constrain timing, venue choice and sizing;
    imposing all holds and both price limits leaves 1,968 settings on
    the nine checks. Of these, 144 fit all original decisions and only
    Desk fits the nine checks plus two interventions. The eleven checks
    are not a substitute for measuring service over complete paths.
  controller_grid.csv, controller_support.csv and controller_slots.csv
    compare full action sequences against Desk. The 144 combinations of
    urgent limits are constructed, not model calls. controller_probes.csv
    varies volume and price separately; controller_separating_pair.csv
    combines volume 24 with an all-in A price of ten and B at eight or
    nine. These are proposed actions, not realized fills. Report both
    coherent readings of the urgent clause in controller_counts.csv.
  controller_parents.csv and controller_parent_paths.csv: the worst
    timely completion of 32 parent orders at expiry. Match on tape IDs.
  controller_shift_*.csv: five- and six-lot rules, the gate always at
    five, on IDs 4096–5119. Change urgent volume only: 20 to 21 (placebo),
    23 to 24, or 20–23 to 24–27. First divergence is not lost service
    if the five-lot rule would already have failed.
  ledger_paths.csv, ledger_cells.csv and ledger_contrasts.csv: 2 x 2 x 2
    factorial on IDs 5120–6143. Vary reservation, deduplication and
    public depletion, keeping the gate fixed. In the preview the
    public book follows the inactive trader's path. All eight cells
    share each tape. The primary comparison is the change in the
    Both-minus-Neither gain in timely fill percentage, shared minus
    preview. The interaction within each market is Both minus Unique
    minus Reserve plus Neither; the change in that interaction is a
    separate three-way contrast. These checks do not manipulate LLM
    conversation memory.

4.1 Paired service decisions

data/response_design.json fixes IDs 7168-8191, reused across four regimes.
Re-execute the same generated rule on each paired stream. The preview
updates the trader's ledger but leaves the book for subsequent decisions
as under an inactive controller. The public version also consumes supply.
Use actual receipts within each run. A policy is never fed its alternate
history. Five distinct programs represent 511 valid responses. The
unobserved program can change all 1,024 outcomes per regime together.

  response_paths.csv: per-program paired fills, rejects and displaced
    quantities. IDs are common across regimes, not independent markets.
  response_summary.csv: threshold in lots (410/461/487). Denominator is
    all proposal-path pairs, not just passing previews. `preview_only`
    and `shared_only` are known counts, signed bounds are shared minus
    preview in percentage points, and desk_lo95/hi95 are Wilson limits
    for the reference preview-only share in the generator. The last
    two columns average the number of downward and upward changes
    across all integer targets 1-512 per observed comparison. A path
    with a rejection fails at every target. No new inference is used.

5. Mechanism and exchange checks

results/book/ preserves 125 windows, both directions and four execution
rules on common innovations. Compare a private preview with public fills.
Omitting only the current slice preserves history; omitting the whole
stream does not. Keep every tick, including idle ones. Bootstrap 25 whole
years for shortfall, not individual decisions. This independent simulator
is not filtered on rival outcomes and does not expand the model sample.
results/evaluation/book_sensitivity_*.csv shifts fresh quotes by -1, 0,
+1 and +6 lots on the same innovations. Compare terminal and arrival
marks on unfilled quantity, and separate price-only changes from changes
in the next taker's filled volume. The deepest condition is a mechanical
negative control, not a calibrated market.

data/display_design.json and data/display_holdout_design.json specify the
LOBSTER level-one public sample (five stocks, 21 June 2012). Only derived
block summaries and source digests are included. display_summary.csv uses
the first 150 rows at six hourly anchors per stock. display_holdout.csv
uses the remaining regular-hours segments, after seeing the initial
results. A query never crosses an excluded block. Time in recorded
updates is distinct from exchange-clock delay. The target is displayed
quantity at an acceptable price, not a hypothetical trader's actual
fill. Subsets, stock weights and omissions do not create new days.

data/depth_design.json: match each selected visible execution in the
level-one complement to the same stock's ten-level tape using all six
message fields. Require equal pre-execution bid/ask prices and sizes.
For an immediate same-direction taker requesting the prior touch amount,
debit only the reported size at that touch and compare capacity for
0, 1 or 5 cents of price flexibility. No future message, hidden order
or actual insertion is used. Both sides use signed price distances in
1/10,000 USD units. The tenth level must reach the widest price limit.

  data/depth_sources.json pins the five ten-level archives and the
    original sample definition. data/depth_blocks.csv stores only sums
    and counts; nonunique keys, absent keys and book mismatches are
    separate, all zero here. Never align the two files by row number.
  depth_summary.csv: `absorbed` = no quantity loss, `full` = the entire
    execution size is lost. `sum_share_pct` averages the ratio of loss
    to execution size. Stock weighting changes percentages, not counts.
    `mixed` groups have both outcomes (zero, positive) for the same
    symbol, side, pre-event best prices and sizes, and execution size.
    `mistakes` sums the smaller binary count within each group; this is
    an in-sample bound for this exact observation, not forecast accuracy.
    Timestamp and order ID are join fields, not inputs to that classifier.

To re-extract the public aggregates optionally, use NEW directories:

  python3 -B -m qtagentbench.display --fetch-to NEW_HOURLY
  python3 -B -m qtagentbench.display_holdout --fetch-to NEW_COMPLEMENT
  python3 -B -m qtagentbench.depth --fetch-to NEW_DEPTH

These commands access public LOBSTER samples and verify digests.
They do not write the exchange files to disk. Ordinary replay never
contacts these sources or a model service.

6. Optional live collection, never required by replay

`python3 -B -m qtagentbench.stress_run plan` and
`python3 -B -m qtagentbench.dispatch plan` print the configured models,
IDs, reasoning effort and request counts without inference. Add
`--comparison` to plan the matched Gemini 4 Neon and Grok 4.7 runs,
or use `verify --comparison` to verify those recorded runs. Without
the flag the two collectors address GPT-6 Luna and MAI Code 2. The
ordinary `evaluate` command always replays all four. For the interleaved
panel use `python3 -B -m qtagentbench.stress_run plan --transfer`; for
the disclosure panel use `python3 -B -m qtagentbench.disclosure plan`;
for record selection use `python3 -B -m qtagentbench.linkage plan`.
All accept `verify` instead of `plan` for offline checks. A fresh collection
(`run --out ... --max-calls ...` with the same panel flag as `plan`)
requires explicit authorization and an unused directory. Live commands
require the separately installed requirements-live.txt and a signed-in
Copilot CLI, and can consume credits. They do not send orders to a broker.
See the SDK and CLI versions, requested efforts and actual request limits
in the run manifests and design files. Never
infer that server-side draws were independent or replace a recorded slot.

The documentation-based resource comparison is in data/qt_resources/
at the release root. No real trades or claims of deployment. The study
used Scientific Agent Skills (Kassis et al., doi:10.48550/arXiv.2609.00065).

7. 2026-12-24 upgrades: statistical diagnostics, basis-point LOBSTER depth, and 2x2 LLM factorial

  metrics.py: exact_sign_flip_p (exact two-sided randomization over all 2^C sign
    flips) and clopper_pearson (exact two-sided binomial bounds for ceiling rates).
  book_sensitivity.py: liquidation_shortfall() adds terminal_liq_bp and
    arrival_liq_bp (2-tick liquidation friction per unfilled lot) alongside all
    672 unchanged baseline rows in results/evaluation/book_sensitivity_summary.csv.
  disclosure_results.py: exports results/evaluation/disclosure_diagnostics.csv
    (ambiguity-recognition Youden's J and 3-model complete-delivery effort gains).
  depth_bps.py: evaluates basis-point price tolerances (0, 1, 5 bp), parent
    marketable order aggregation (46,778 parent orders from 98,268 visible prints),
    L10 right-censoring bounds, and price-invariant relative-L1 equivalence classes
    across all, untied, and disjoint subsets (data/depth_bps_blocks.csv,
    results/evaluation/depth_bps_summary.csv, depth_bps_table.tex). Optional
    network refresh: `python3 -B -m qtagentbench.depth_bps --fetch-to NEW_DIR`.
  factorial.py & factorial_results.py: 3-venue 4-step 16-lot 2x2 Memory x
    Market Feedback factorial (data/factorial_design.json; 60 disjoint 2003-2008
    dev episodes for oracle calibration; 28 test episodes across 14 years 2009-2022
    x 4 services x m in {0,1} x r in {0,1} = 448 episodes / 1,792 SDK calls).
  factorial_ablation.py & factorial_ablation_results.py: pre-specified third
    memory arm m=1_ledger (data/factorial_ledger_design.json; deterministic
    observed-receipt per-venue ledger with zero hidden iceberg/role leakage)
    collected across the same 28 test episodes x 4 frontier services x r in {0,1}
    = 224 episodes (896 SDK calls; 866 replies), paired with m=0 and m=1_text
    via 14-year cluster bootstrap and exact 2^14 sign-flip tests. Offline replay
    and verification: `python3 -B -m qtagentbench.factorial verify`,
    `python3 -B -m qtagentbench.factorial_ablation verify`, and `evaluate`.
