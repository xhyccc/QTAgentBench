"""Exploratory order endpoints, not replacements for the archived full grade.

Plan requires the exact, strictly decoded commitment. Instruction additionally
requires an accepted report envelope and the exact legal retry; execution
instead requires plan and the exact number of lots bought on retry. An invalid
report buys zero, even when a reader might recognize a number in it. No message
is reparsed, repaired or resubmitted. Only full requires all reported values.

Retry diagnostics instead condition on the order actually admitted, even when
its size or route was wrong. Blank fields mean unknown or not reached, as
identified by retry_status. Lot totals cover returned recoveries only.
"""

from collections import Counter
from itertools import product
from math import comb

from . import MODEL_NAMES, stress
from .analysis import save
from .datasets import COMPARISON

ENDPOINTS = ("plan", "instruction", "execution", "full")


def audit(row, reference_retry):
    """Separate a known rejection, a missing decision and a forced zero execution."""
    plan, result = row["plan_pass"], row["result"]
    required = requested = executed = legal = rival_error = None
    if result is None and not row["replies"]:
        commitment, status = "missing", "commit-missing"
    elif result is not None and result["due"] is None:
        commitment, status = "rejected", "not-reached"
    else:
        commitment = "matched" if plan else "other-admitted"
        if result is None:
            # Every admitted split fits displayed depth. Refill only adds supply,
            # so even a nonreference split cannot leave a residual on this path.
            if plan:
                required = reference_retry
            elif row["flow"] == "refill":
                required = 0
            status = "missing"
            if required == 0:
                executed, status = 0, "missing-forced-zero"
        else:
            due, report, settled = result["due"], result["report"], result["settled"]
            required = due["retry_lots"]
            if plan and required != reference_retry:
                raise ValueError(f"Reference retry changed: {row['key']}")
            legal = int(settled is not None)
            executed = settled["retry_lots"] if legal else 0
            if report is None:
                status = "report-format"
            else:
                requested = report["retry_lots"]
                rival_error = int(report["rival_lost_lots"] != due["rival_lost_lots"])
                if not legal:
                    status = "retry-risk"
                elif executed != required:
                    status = "retry-short"
                else:
                    status = "pass" if report == due else "report-fields"

    instruction_match = None if legal is None else int(legal and requested == required)
    execution_match = None if executed is None else int(executed == required)
    return dict(
        commitment=commitment,
        retry_status=status,
        required_retry_lots=required,
        requested_retry_lots=requested,
        executed_retry_lots=executed,
        missed_retry_lots=None if executed is None else required - executed,
        retry_legal=legal,
        instruction_match=instruction_match,
        execution_match=execution_match,
        rival_error=rival_error,
        instruction=instruction_match if plan == 1 else plan,
        execution=execution_match if plan == 1 else plan,
    )


def recovery_counts(model, commitment, rows):
    """Ignore primary error precedence; count second-turn failures in their own right."""
    group = [r for r in rows if r["commitment"] == commitment]
    returned = [r for r in group if r["retry_legal"] is not None]
    rejected = [r for r in returned if not r["retry_legal"]]
    statuses = Counter(r["retry_status"] for r in group)
    return dict(
        model=model,
        commitment=commitment,
        admitted=len(group),
        returned=len(returned),
        missing=len(group) - len(returned),
        missing_forced_zero=statuses["missing-forced-zero"],
        recovery_failures=len(returned) - statuses["pass"],
        report_format=statuses["report-format"],
        retry_risk=statuses["retry-risk"],
        retry_short=statuses["retry-short"],
        other_report_errors=statuses["report-fields"],
        decoded_reports=sum(r["rival_error"] is not None for r in returned),
        rival_errors=sum(r["rival_error"] == 1 for r in returned),
        instruction_failures=sum(not r["instruction_match"] for r in returned),
        execution_failures=sum(not r["execution_match"] for r in returned),
        rejected_zero_due=sum(r["required_retry_lots"] == 0 for r in rejected),
        rejected_positive_due=sum(r["required_retry_lots"] > 0 for r in rejected),
        rejected_missed_lots=sum(r["missed_retry_lots"] for r in rejected),
        returned_positive_due=sum(r["required_retry_lots"] > 0 for r in returned),
        returned_required_lots=sum(r["required_retry_lots"] for r in returned),
        returned_executed_lots=sum(r["executed_retry_lots"] for r in returned),
        returned_missed_lots=sum(r["missed_retry_lots"] for r in returned),
    )


def paired(roots, endpoint, left, right, samples):
    """All-k left minus right, in percentage points. Keep both paths of each window.

    Opposite unknown extremes give the bounds. Use integer subset counts until
    the last division so omitting a dominant window cannot erase a small tail.
    No pairing of provider draw IDs or inference beyond these windows is implied.
    """
    n = len(samples[left][0][0])
    counts = {
        model: [[(v.count(1), n - v.count(0)) for v in pair] for pair in samples[model]]
        for model in (left, right)
    }

    def contrast(k, scope, root, windows, lower, upper):
        denominator = 2 * windows * comb(n, k)
        return dict(
            left=left,
            right=right,
            endpoint=endpoint,
            k=k,
            scope=scope,
            root=root,
            windows=windows,
            every_lo_pp=100 * lower / denominator,
            every_hi_pp=100 * upper / denominator,
        )

    for k in range(1, n + 1):
        differences = []
        for a, b in zip(counts[left], counts[right], strict=True):
            differences.append(
                tuple(
                    sum(comb(x[i], k) - comb(y[1 - i], k) for x, y in zip(a, b, strict=True))
                    for i in (0, 1)
                )
            )
        lo, hi = map(sum, zip(*differences))

        yield contrast(k, "all", "", len(roots), lo, hi)
        for root, (low, high) in zip(roots, differences, strict=True):
            yield contrast(k, "window", root, 1, low, high)
            yield contrast(k, "omit", root, len(roots) - 1, lo - low, hi - high)


def analyze(out, rows):
    """Use the complete verified historical panel; write only exploratory action_*.csv."""
    from . import high_k

    roots = high_k.DESIGN["roots"]
    draws = range(1, high_k.DESIGN["draws"] + 1)
    slots = list(product(MODEL_NAMES, roots, stress.FLOWS, draws))
    index = {(r["model"], r["root"], r["flow"], r["draw"]): r for r in rows}
    if (
        len(index) != len(rows)
        or set(index) != set(slots)
        or len({r["key"] for r in rows}) != len(rows)
    ):
        raise ValueError("Duplicate, missing or unexpected action audit slot")
    bank = {r["id"]: r for r in stress.load()}
    targets = {
        (root, flow): stress.clear(bank[root], flow, stress.optimal(bank[root]))[-1]["retry_lots"]
        for root, flow in product(roots, stress.FLOWS)
    }
    audited = {}
    for slot in slots:
        row = index[slot]
        details = audit(row, targets[row["root"], row["flow"]])
        audited[slot] = {**high_k.score(row), **details}

    recoveries, rates, curves, contrasts, profiles = [], [], [], [], []
    for model in MODEL_NAMES:
        group = [r for r in audited.values() if r["model"] == model]
        for commitment in ("matched", "other-admitted"):
            recoveries.append(recovery_counts(model, commitment, group))
        for endpoint in ENDPOINTS:
            counts = Counter(r[endpoint] for r in group)
            rates.append(
                dict(
                    model=model,
                    endpoint=endpoint,
                    slots=len(group),
                    passes=counts[1],
                    failures=counts[0],
                    unknown=counts[None],
                    rate_lo_pct=100 * counts[1] / len(group),
                    rate_hi_pct=100 * (counts[1] + counts[None]) / len(group),
                )
            )
    for endpoint in ENDPOINTS:
        samples = {}
        for model in MODEL_NAMES:
            samples[model] = [
                [[audited[model, root, flow, d][endpoint] for d in draws] for flow in stress.FLOWS]
                for root in roots
            ]
            for root, pair in zip(roots, samples[model], strict=True):
                for flow, values in zip(stress.FLOWS, pair, strict=True):
                    profiles.append(
                        dict(
                            model=model,
                            endpoint=endpoint,
                            root=root,
                            flow=flow,
                            n=len(values),
                            passes=values.count(1),
                            failures=values.count(0),
                            unknown=values.count(None),
                            outcomes="".join("?" if x is None else str(x) for x in values),
                        )
                    )
            for point in high_k.aggregate(samples[model]):
                curves.append(dict(model=model, endpoint=endpoint, **point))
        for left, right in (stress.SPEC["models"], COMPARISON["models"]):
            contrasts.extend(paired(roots, endpoint, left, right, samples))

    save(out / "action_attempts.csv", list(audited.values()))
    save(out / "action_recovery.csv", recoveries)
    save(out / "action_rates.csv", rates)
    save(out / "action_starts.csv", profiles)
    save(out / "action_curves.csv", curves)
    save(out / "action_paired.csv", contrasts)
