"""Recompute challenge results from the frozen bank and the observed responses only."""

import csv
import json
from collections import Counter

from . import (
    MODEL_NAMES,
    book,
    book_sensitivity,
    controller_audit,
    depth,
    depth_bps,
    disclosure_results,
    display,
    display_holdout,
    exhibits,
    factorial_ablation_results,
    factorial_results,
    high_k,
    identification,
    ledger,
    linkage_results,
    policy_support,
    response,
    stream_results,
    stress,
    stress_controls,
    transfer_results,
)
from .analysis import save
from .datasets import CAPTURE, DATA, digest

ROOT = DATA.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "evaluation"


def tex(name, rows):
    (OUTPUT / name).write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows))


def model_summary():
    """Keep the two tasks side by side, without a pooled score."""
    with (OUTPUT / "challenge_scores.csv").open() as f:
        counts = {r["model"]: r for r in csv.DictReader(f) if r["step"] == "all"}
    with (OUTPUT / "high_k_curves.csv").open() as f:
        curves = {
            (r["model"], r["k"]): r
            for r in csv.DictReader(f)
            if r["scope"] == "all" and r["endpoint"] == "full"
        }
    with (OUTPUT / "order_format_audit.csv").open() as f:
        formats = Counter(r["model"] for r in csv.DictReader(f))
    with (RESULTS / "stream/compiler_fidelity.csv").open() as f:
        fidelity = {r["model"]: r for r in csv.DictReader(f)}
    with (RESULTS / "stream/compiler_profiles.csv").open() as f:
        service = {(r["actor"], r["market"]): r for r in csv.DictReader(f)}
    for model, name in MODEL_NAMES.items():
        c = counts[model]
        row = dict(
            model_id=model,
            name=name,
            reasoning_effort=stress.SPEC["effort"],
            order_windows=curves[model, "1"]["roots"],
            order_attempts=c["slots"],
            confirmed_passes=c["full"],
            unresolved=c["unknown"],
            confirmed_failures=int(c["slots"]) - int(c["full"]) - int(c["unknown"]),
            format_failures=formats[model],
        )
        for k in ("1", "5", "100", "128"):
            for bound in ("lo", "hi"):
                row[f"order_all_{k}_{bound}_pct"] = curves[model, k][f"every_{bound}"]
                if k != "1":
                    row[f"order_any_{k}_{bound}_pct"] = curves[model, k][f"at_{bound}"]
        row.update({f"controller_{key}": v for key, v in fidelity[model].items() if key != "model"})
        for market in stream_results.SPEC["market"]:
            for bound in ("lo", "hi"):
                row[f"service_{market}_{bound}_pct"] = service[model, market][f"pass_{bound}"]
        yield row


def evaluate(part="all"):
    if part not in (
        "all",
        "stress",
        "high-k",
        "transfer",
        "disclosure",
        "linkage",
        "stream",
        "response",
        "book",
        "display",
        "depth",
        "factorial",
    ):
        raise ValueError(f"Unknown challenge evaluation: {part}")
    OUTPUT.mkdir(exist_ok=True)
    if part in ("all", "stress"):
        stress_controls.evaluate(OUTPUT)
    if part in ("all", "stress", "disclosure"):
        identification.analyze(OUTPUT)
        disclosure_results.resolution_audit(OUTPUT)
        disclosure_results.analyze(OUTPUT)
        tex("disclosure_table.tex", exhibits.disclosure(OUTPUT))
        tex("disclosure_retry_table.tex", exhibits.disclosure_retry(OUTPUT))
    if part in ("all", "stress", "linkage"):
        linkage_results.analyze(OUTPUT)
        tex("linkage_table.tex", exhibits.linkage(OUTPUT))
    if part in ("all", "stress", "high-k"):
        high_k.analyze(OUTPUT, tex)
        tex("action_table.tex", exhibits.actions(OUTPUT))
    if part in ("all", "stress", "transfer"):
        transfer_results.analyze(OUTPUT)
        tex("transfer_table.tex", exhibits.coverage(OUTPUT))
        tex("transfer_contrasts.tex", exhibits.comparisons(OUTPUT))
        tex("transfer_by_step.tex", exhibits.functions(OUTPUT))
    if part in ("all", "stream"):
        stream_results.analyze(tex)
        controller_audit.analyze(OUTPUT)
        policy_support.analyze(OUTPUT)
        tex("policy_support_table.tex", exhibits.policy_support(OUTPUT))
        tex("policy_support_states.tex", exhibits.state_checks(OUTPUT))
        ledger.analyze(OUTPUT)
        tex("limits_table.tex", exhibits.limits(OUTPUT))
        tex("ledger_table.tex", exhibits.ledger(OUTPUT))
    if part in ("all", "stream", "response"):
        response.analyze(OUTPUT)
        tex("response_table.tex", exhibits.response(OUTPUT))
    if part in ("all", "book"):
        book.analyze()
        book_sensitivity.analyze(OUTPUT)
        tex("supply_table.tex", exhibits.supply(OUTPUT))
        tex("book_merged_table.tex", exhibits.book_merged(OUTPUT))
    if part in ("all", "display"):
        display.analyze(OUTPUT)
        display_holdout.analyze(OUTPUT)
        tex("display_table.tex", exhibits.display(OUTPUT))
        tex("display_holdout_table.tex", exhibits.display_holdout(OUTPUT))
    if part in ("all", "display", "depth"):
        depth.analyze(OUTPUT)
        tex("depth_table.tex", exhibits.depth(OUTPUT))
        depth_bps.analyze(OUTPUT)
        tex("depth_bps_table.tex", exhibits.depth_bps(OUTPUT))
    if part in ("all", "factorial"):
        factorial_results.analyze(OUTPUT)
        factorial_ablation_results.analyze(OUTPUT)
        tex("factorial_cells_table.tex", exhibits.factorial_cells(OUTPUT))
        tex("factorial_telescoping_table.tex", exhibits.factorial_telescoping(OUTPUT))
        tex("factorial_placebo_table.tex", exhibits.factorial_placebo_table(OUTPUT))
        tex("factorial_ablation_table.tex", exhibits.factorial_ablation(OUTPUT))
    if part == "all":
        save(OUTPUT / "model_summary.csv", list(model_summary()))
        files = list(ROOT.glob("*.py"))
        for directory in (
            DATA,
            OUTPUT,
            *(RESULTS / k for k in (*CAPTURE["manifests"], "stream", "book")),
        ):
            files.extend(
                p
                for p in directory.iterdir()
                if p.suffix in (".csv", ".json", ".jsonl", ".txt", ".npz", ".tex")
                and p.name != "checksums.json"
            )
        (OUTPUT / "checksums.json").write_text(
            json.dumps({str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}, indent=2)
            + "\n"
        )


if __name__ == "__main__":
    evaluate()
