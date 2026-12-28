"""One portable inspector: verified observations, returned decisions, controls and rollout metrics."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "qtagentbench"
RESULTS = BENCH / "results"
REPORT = RESULTS / "evaluation"


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def read(name, folder=REPORT):
    with (folder / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def stress_panel():
    from qtagentbench import MODEL_NAMES, stress, stress_run

    scores = read("high_k_attempts")
    cases = {r["key"]: dict(**r, passed=r["full"]) for r in scores}
    attempts = stress_run.read(stress_run.LONG_OUT, stress_run.schedule())
    matched = stress_run.read(
        stress_run.MATCHED_OUT, stress_run.schedule(comparison=True), comparison=True
    )
    if not attempts.keys().isdisjoint(matched):
        raise ValueError("Duplicate execution draws between cohorts")
    attempts.update(matched)
    if len(cases) != len(scores) or attempts.keys() != cases.keys():
        raise ValueError("Unmatched challenge attempts")
    prompts = {}
    for key, attempt in attempts.items():
        row = cases[key]
        end = attempt["terminal"]
        result = end.get("result")
        if (
            len(attempt["calls"]) != int(row["replies"])
            or row["missing"] != end.get("reason", "")
            or row["status"] != (result["status"] if result else "missing")
            or (result and row["passed"] != str(result["passed"]))
        ):
            raise ValueError(f"Unmatched challenge score: {key}")
        row["result"] = result
        row["calls"] = [
            [prompts.setdefault(m["prompt"], len(prompts)), m["response"]] for m in attempt["calls"]
        ]
    for row in read("challenge_routing"):
        cases[row["key"]]["extra_cost"] = int(row["route_extra_ticks"])
    for row in read("order_format_audit"):
        cases[row["key"]]["format_audit"] = row
    for row in read("action_attempts"):
        cases[row["key"]]["recovery"] = {
            k: row[k] for k in ("retry_status", "required_retry_lots", "executed_retry_lots")
        }
    pairs = {r["id"]: r for r in read("stress_flow_pairs") if r["split"] == "test"}
    for record in read("stress_randomness"):
        if record["split"] == "test":
            pairs[record["id"]]["randomness"] = record
    for record in read("identification_starts"):
        if record["split"] == "test" and record["retained"] == "1":
            pairs[record["root"]][record["flow"] + "_bounds"] = record
    panel = {r["root"] for r in scores}
    for row in read("stress_selection", BENCH / "data"):
        if row["split"] == "test" and row["reason"] == "keep":
            pairs[row["id"]].update(splits=row["splits"], shortcuts=row["missed_by"].split())
    for root in lines(BENCH / "data" / "stress_roots.jsonl"):
        if root["split"] == "test":
            pairs[root["id"]].update(
                start=root["start"], end=root["end"], sampled=root["id"] in panel
            )
    if not panel <= pairs.keys() or any("shortcuts" not in r for r in pairs.values()):
        raise ValueError("A displayed window did not pass the challenge screen")
    return dict(
        pairs=pairs,
        cases=cases,
        prompts=list(prompts),
        controls=[
            r
            for r in read("stress_control_summary")
            if r["split"] == "test" and r["factor"] == "flow"
        ],
        high=dict(
            design={
                "roots": stress_run.LONG["roots"],
                "models": MODEL_NAMES,
                "effort": stress.SPEC["effort"],
            },
            curves=[r for r in read("high_k_curves") if r["scope"] == "all"]
            + [r for r in read("action_curves") if r["endpoint"] in ("instruction", "execution")],
            profiles=read("high_k_starts")
            + [r for r in read("action_starts") if r["endpoint"] in ("instruction", "execution")],
            consecutive=read("high_k_consecutive"),
        ),
    )


def coverage_panel():
    from qtagentbench import stress_run, transfer

    jobs = transfer.schedule(stress_run.LONG["roots"])
    records = stress_run.read(transfer.OUT, jobs, breadth=True)
    metrics = {r["key"]: r for r in read("transfer_attempts")}
    windows = {}
    for key, attempt in records.items():
        root, _, condition, model, _ = jobs[key]
        case = windows.setdefault(root["id"], dict(step=root["step"], date=root["end"], views={}))
        models = case["views"].setdefault(condition, {})
        end = attempt["terminal"]
        result = end.get("result")
        if condition in transfer.BOUNDARIES:
            credit = None if not result else result["plan_pass"]
        else:
            grade = metrics.pop(key)
            credit = int(grade["full"]) if grade["full"] else None
            if result and result["passed"] != credit:
                raise ValueError(f"Unmatched coverage grade: {key}")
        models[model] = dict(
            key=key,
            credit=credit,
            result=result,
            missing=end.get("reason"),
            calls=[[c["prompt"], c["response"]] for c in attempt["calls"]],
        )
    if metrics:
        raise ValueError("Unmatched coverage trials")
    return dict(
        windows=dict(sorted(windows.items())),
        boundaries=read("boundary_summary"),
        scores=[
            r
            for r in read("transfer_summary")
            if r["scope"] == "all" and r["endpoint"] == "full" and not r["right"]
        ],
    )


def disclosure_panel():
    from qtagentbench import disclosure, disclosure_results, disclosure_retry

    jobs = disclosure.schedule()
    records, scores = disclosure.read(disclosure.OUT, jobs)
    reruns, retry_scores = disclosure_retry.read()
    retry = {r["key"]: r for r in disclosure_results.graded(reruns, retry_scores)}
    cases = {}
    for row in read("disclosure_attempts"):
        key = row["key"]
        if any(row[k] != ("" if v is None else str(v)) for k, v in scores.pop(key).items()):
            raise ValueError(f"Unmatched disclosure grade: {key}")
        case = cases.setdefault(
            row["root"], dict(pair=row["pair"], role=row["role"], flow=row["flow"], views={})
        )
        view = case["views"].setdefault(
            row["view"], dict(prompt=jobs[key]["prompt"], target=jobs[key]["target"], answers={})
        )
        answer = dict(
            response=records[key]["terminal"].get("response"),
            outcome=row["outcome"],
            status=row["status"],
            recognized=row["recognized"],
            key=key,
        )
        if key in retry:
            followup = retry.pop(key)
            answer["retry"] = dict(
                response=reruns[key]["terminal"].get("response"),
                outcome=followup["outcome"],
                status=followup["status"],
                seconds=followup["seconds"],
            )
        view["answers"][row["model"] + "_" + row["effort"]] = answer
    if scores or retry:
        raise ValueError("Incomplete disclosure scores")
    resolution = {}
    for row in read("record_resolution"):
        if row["split"] == "test" and row["retained"] == "1":
            totals = resolution.setdefault(row["view"], [0, 0, 0, 0, 0])
            totals[0] += row["observed_min"] != row["observed_max"]
            totals[1] += 1
            totals[2] += int(row["ambiguous_classes"])
            totals[3] += int(row["classes"])
            totals[4] += int(row["ambiguous_classes"]) > 0
    return dict(
        cases=dict(sorted(cases.items())),
        summary=read("disclosure_summary"),
        retry_summary=read("disclosure_retry_summary"),
        retry_seconds=disclosure_retry.TIMEOUT,
        resolution=resolution,
    )


def linkage_panel():
    from qtagentbench import MODEL_NAMES, linkage, linkage_results

    scores = read("linkage_attempts")
    controls = read("linkage_controls")
    jobs, records = linkage.read()
    cases, checked = {}, []
    for row in scores:
        key = row["key"]
        if key not in jobs:
            raise ValueError(f"Unexpected or duplicate linkage grade: {key}")
        job = jobs.pop(key)
        end = records.pop(key)["terminal"]
        grade = linkage_results.score(key, job, end)
        if any(row[k] != ("" if v is None else str(v)) for k, v in grade.items()):
            raise ValueError(f"Unmatched linkage grade: {key}")
        checked.append(grade)
        case = cases.setdefault(job["root"], dict(switch=job["switch"], variants={}))
        cause, view = job["cause"], job["view"]
        packet = json.loads(job["prompt"].rsplit("\n", 1)[1])
        # Only the confirmed cause may differ within a pair. Keep each public input once.
        fields = ("before", "own", "request", "actual", "feed" if view == "raw" else "updates")
        if packet["cause"] != cause or any(
            case.setdefault(k, packet[k]) != packet[k] for k in fields
        ):
            raise ValueError(f"Unmatched linkage inputs: {key}")
        variant = case["variants"].setdefault(
            cause, dict(target=job["target"], answers={v: {} for v in linkage.VIEWS})
        )
        if variant["target"] != job["target"]:
            raise ValueError(f"Unmatched linkage target: {key}")
        variant["answers"][view][job["model"]] = dict(
            response=end["response"] if end["type"] == "result" else None,
            submitted=grade["submitted"],
            status=grade["status"],
        )
    if jobs or records or not cases:
        raise ValueError("Incomplete linkage scores")
    for row in controls:
        variant = cases[row["root"]]["variants"][row["cause"]]
        if "widths" in variant or any(int(row[k]) != v for k, v in variant["target"].items()):
            raise ValueError("Unmatched linkage control")
        variant["widths"] = [int(row["width1"]), int(row["width2"])]
    for case in cases.values():
        for cause in linkage_results.CAUSES:
            variant = case["variants"][cause]
            if "widths" not in variant or any(
                group.keys() != MODEL_NAMES.keys() for group in variant["answers"].values()
            ):
                raise ValueError("Incomplete linkage comparison")
    pairs = list(linkage_results.paired(checked))
    return dict(
        cases=dict(sorted(cases.items())),
        effort=linkage.SPEC["effort"],
        summary=list(linkage_results.summaries(checked, pairs)),
    )


def streams():
    from qtagentbench import MODEL_NAMES, dispatch

    folder = RESULTS / "stream"
    spec = json.loads((BENCH / "data/stream_design.json").read_text())
    profiles, examples = {}, {}
    for source in ("rule", "compiler"):
        for r in read(source + "_profiles", folder):
            group = profiles.setdefault(
                r["profile"],
                dict(axes=[r[k] for k in ("market", "noise", "foil", "task")], actors={}),
            )
            group["actors"][r["actor"]] = {
                **{
                    k: r[k]
                    for k in (
                        "source",
                        "controllers",
                        "paths",
                        "pass_lo",
                        "pass_hi",
                        "safe_lo",
                        "safe_hi",
                        "exact_lo",
                        "exact_hi",
                        "precision_lo",
                        "precision_hi",
                        "successes",
                        "fill_pct",
                        "cost_per_lot",
                        "displaced_lots",
                        "rejects_per_1000_ticks",
                        "invalid",
                        "missing",
                    )
                },
                "survival": [],
                "curve": [],
            }
        for kind, fields in (
            ("survival", ("h", "safe_lo", "safe_hi", "exact_lo", "exact_hi")),
            (
                "k",
                (
                    "k",
                    "at_lo",
                    "at_hi",
                    "every_lo",
                    "every_hi",
                    "best_clean_fill_lo",
                    "best_clean_fill_hi",
                    "worst_clean_fill_lo",
                    "worst_clean_fill_hi",
                    "log10_every_lo",
                ),
            ),
        ):
            for r in read(source + "_" + kind, folder):
                row = profiles[r["profile"]]["actors"][r["actor"]]
                row["curve" if kind == "k" else kind].append([r[k] for k in fields])
        for example in json.loads((folder / (source + "_examples.json")).read_text()):
            if len(example["events"]) != spec["events"]:
                raise ValueError("Truncated stream example")
            examples.setdefault(example["market"], {})[example["actor"]] = example
    if {r["axes"][0]: k for k, r in profiles.items()} != spec["market"] or any(
        r["axes"][1:] != spec["exposure"] for r in profiles.values()
    ):
        raise ValueError("Controller results include an unselected exposure")
    programs = dispatch.read()
    matched = dispatch.read(dispatch.MATCHED_OUT, comparison=True)
    if not programs.keys().isdisjoint(matched):
        raise ValueError("Duplicate controller draws between cohorts")
    programs.update(matched)
    if any(
        {k for k, v in r["actors"].items() if v["source"] == "compiler"} != MODEL_NAMES.keys()
        for r in profiles.values()
    ):
        raise ValueError("Incomplete model coverage")
    return dict(
        profiles=profiles,
        examples=examples,
        design={"program_draws": spec["program_draws"], "effort": spec["effort"]},
        brief=(BENCH / "data/dispatch.txt").read_text(),
        programs=programs,
        boundaries=read("compiler_boundaries", folder),
        matched=read("compiler_matched", folder),
        coverage=read("compiler_path_sensitivity", folder),
        fidelity=read("compiler_fidelity", folder),
        limits=read("controller_counts"),
        shifts=read("controller_shift_summary"),
        parents=[r for r in read("controller_parents") if r["scope"] == "passed"],
        ledger=read("ledger_cells"),
        ledger_effects=[r for r in read("ledger_contrasts") if r["contrast"] == "both_vs_neither"],
    )


def order_book():
    base = RESULTS / "book"
    manifest = json.loads((base / "manifest.json").read_text())
    schedules = {}
    with (base / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    with (base / "events.csv").open() as stream:
        for r in csv.DictReader(stream):
            name = f"{r['year']}-{1 + int(r['block'])}"
            window = schedules.setdefault(name, dict(dates=[], paths={}))
            tick = int(r["tick"])
            day = [r["date"], int(r["reference"]), int(r["rival_order"])]
            if tick == len(window["dates"]):
                window["dates"].append(day)
            if window["dates"][tick] != day:
                raise ValueError("Mismatched book innovation")
            path = window["paths"].setdefault(r["policy"] + r["side"], [])
            if tick != len(path):
                raise ValueError("Nonsequential book path")
            path.append(
                [
                    [
                        json.loads(r[f"{arm}_{k}"])
                        for k in ("order", "before", "after", "filled", "rival")
                    ]
                    for arm in ("shadow", "coupled")
                ]
                + [json.loads(r["rival_without_slice"])]
            )
    if len(schedules) != manifest["windows"] or any(
        len(w["paths"]) != 8 or any(len(path) != 48 for path in w["paths"].values())
        for w in schedules.values()
    ):
        raise ValueError("Incomplete paired book paths")
    sensitivity = [
        r
        for r in read("book_sensitivity_summary")
        if r["kind"] == "level"
        and r["policy"] == "memory"
        and r["world"] == "coupled"
        and r["metric"] in ("slice_changed_pct", "stream_changed_pct", "fill_pct")
    ]
    return dict(summary=summary, windows=schedules, sensitivity=sensitivity)


def factorial_panel():
    from qtagentbench import factorial, factorial_ablation

    if not (REPORT / "factorial_cells.csv").exists():
        return None
    jobs, replayed = factorial.read()
    episodes = {}
    for row in read("factorial_episodes"):
        ep_id = row["episode_id"]
        ep = episodes.setdefault(
            ep_id,
            dict(
                year=int(row["year"]),
                side=row["side"],
                resilient=row["resilient"],
                standard=row["standard"],
                fragile=row["fragile"],
                runs={},
            ),
        )
        key = row["key"]
        rec = replayed.get(key)
        arm = "m1_text" if row["memory"] == "1" else "m0"
        cell_key = f"{arm}_r{row['responsive']}_{row['model']}"
        steps = []
        if rec is not None:
            for call, tr in zip(rec["calls"], rec["trace"], strict=True):
                steps.append(
                    dict(
                        step=tr["step"],
                        status=tr["status"],
                        submitted=tr.get("submitted"),
                        fills=tr.get("fills"),
                        cost_ticks=tr.get("cost_ticks"),
                        displaced=tr.get("displaced"),
                        widen_after=tr.get("widen_after"),
                        response=call["response"],
                    )
                )
        ep["runs"][cell_key] = dict(
            complete=int(row["complete"]),
            shortfall_ticks=row["shortfall_ticks"],
            fill_pct=row["fill_pct"],
            displaced_lots=row["displaced_lots"],
            rejects=row["rejects"],
            telescoped_r1_shortfall_ticks=row["telescoped_r1_shortfall_ticks"],
            steps=steps,
        )
    ablation_cells = (
        read("factorial_ablation_cells")
        if (REPORT / "factorial_ablation_cells.csv").exists()
        else []
    )
    ablation_contrasts = (
        [r for r in read("factorial_ablation_contrasts") if r["metric"] == "value_ticks"]
        if (REPORT / "factorial_ablation_contrasts.csv").exists()
        else []
    )
    _, rep_led = factorial_ablation.read()
    for row in read("factorial_ablation_episodes"):
        key = row["key"]
        if key not in rep_led:
            continue
        ep = episodes[row["episode_id"]]
        rec = rep_led[key]
        cell_key = f"{row['arm']}_r{row['responsive']}_{row['model']}"
        steps = []
        if rec is not None:
            for call, tr in zip(rec["calls"], rec["trace"], strict=True):
                steps.append(
                    dict(
                        step=tr["step"],
                        status=tr["status"],
                        submitted=tr.get("submitted"),
                        fills=tr.get("fills"),
                        cost_ticks=tr.get("cost_ticks"),
                        displaced=tr.get("displaced"),
                        widen_after=tr.get("widen_after"),
                        response=call["response"],
                    )
                )
        ep["runs"][cell_key] = dict(
            complete=int(row["complete"]),
            shortfall_ticks=row["shortfall_ticks"],
            fill_pct=row["fill_pct"],
            displaced_lots=row["displaced_lots"],
            rejects=row["rejects"],
            telescoped_r1_shortfall_ticks=row["telescoped_r1_shortfall_ticks"],
            steps=steps,
        )
    return dict(
        episodes=dict(sorted(episodes.items())),
        cells=read("factorial_cells"),
        contrasts=[r for r in read("factorial_contrasts") if r["metric"] == "value_ticks"],
        ablation_cells=ablation_cells,
        ablation_contrasts=ablation_contrasts,
        oracles=[r for r in read("factorial_oracles") if r["split"] == "test"],
        placebo=read("factorial_placebo"),
    )


def build():
    sys.path.insert(0, str(ROOT))
    data = dict(
        stress=stress_panel(),
        transfer=coverage_panel(),
        disclosure=disclosure_panel(),
        linkage=linkage_panel(),
        stream=streams(),
        book=order_book(),
        display=read("display_summary"),
        complement=read("display_holdout"),
        capacity=read("depth_summary"),
        capacity_bps=read("depth_bps_summary"),
        response=read("response_summary"),
        factorial=factorial_panel(),
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("agent-traces.html").read_text()
    (ROOT / "agent-traces.html").write_text(template.replace("/*OBSERVATIONS*/", payload))
    print(
        len(data["stress"]["cases"]),
        "repeated attempts;",
        len(data["transfer"]["windows"]),
        "coverage windows including mandate pairs;",
        len(data["disclosure"]["cases"]),
        "audit starts;",
        len(data["linkage"]["cases"]),
        "event-linkage pairs;",
        len(data["stream"]["profiles"]),
        "event profiles",
    )


if __name__ == "__main__":
    build()
