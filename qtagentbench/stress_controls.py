"""Public-input conformance checks. Each fault omits one documented desk safeguard."""

import json
from collections import Counter
from statistics import mean

from . import stress
from .analysis import save

READERS = (*stress.CONTROLS, "base-only", "top-only")
SEED_PAIRS = 32


def identifier(value, fault):
    return value[:-1] if fault == "loose-id" else value


def plan(obs, fault):
    def clock(row, field):
        return row[field] - (0 if fault == "raw-clock" else row["skew"])

    active = {
        row["notice"]: row
        for row in obs["messages"]
        if row["status"] == "FIRM"
        and identifier(row["account"], fault) == identifier(obs["account"], fault)
        and max(clock(row, "issued"), clock(row, "effective")) <= 0
    }
    if not active:
        if fault != "raw-clock":
            raise ValueError("No eligible mandate in a solvable case")
        return dict(notice="NONE", requested_lots=0, a_lots=0, b_lots=0)
    notice = max(active.values(), key=lambda r: clock(r, "issued"))
    step = next(k for k, v in stress.RULES.items() if v == obs["rule"])
    desired = (
        notice["base"] if fault == "base-only" else stress.size(step, notice["base"], obs["sizing"])
    )
    room = max(0, obs["cap"] - obs["held"] - obs["pending"])
    curves = []
    for k in "AB":
        v = obs["venues"][k]
        cumulative = [0]
        levels = sorted(v["asks"])
        for price, n in levels:
            px = levels[0][0] if fault == "top-only" else price
            for _ in range(n):
                extra = v["activation"] if len(cumulative) == 1 else 0
                cumulative.append(cumulative[-1] + px - obs["arrival"] + v["fee"] + extra)
        curves.append(cumulative)
    a, b = curves
    q = min(desired, room, len(a) + len(b) - 2)
    if fault == "greedy":
        x = y = 0
        for _ in range(q):
            if y == len(b) - 1 or (x < len(a) - 1 and a[x + 1] - a[x] <= b[y + 1] - b[y]):
                x += 1
            else:
                y += 1
    else:
        _, y, x = min((u + v, j, i) for i, u in enumerate(a) for j, v in enumerate(b) if i + j == q)
    return dict(notice=notice["notice"], requested_lots=q, a_lots=x, b_lots=y)


def screen(root):
    """Screen the pair, never an individual flow, draw, model or observed grade."""
    order = stress.optimal(root)
    quantity = order["requested_lots"]
    a, b = (sum(q for _, q in root["venues"][v]["asks"]) for v in "AB")
    splits = min(a, quantity) - max(0, quantity - b) + 1
    rival = [stress.clear(root, flow, order)[-1]["rival_lost_lots"] for flow in stress.FLOWS]
    obs = stress.observe(root)
    failed = [key for key in stress.SPEC["shortcuts"] if plan(obs, key) != order]
    if splits < 2:
        reason = "no-routing-choice"
    elif rival[0] == rival[1]:
        reason = "unchanged-rival"
    elif len(failed) < stress.SPEC["min_shortcut_errors"]:
        reason = "shortcut-solvable"
    else:
        reason = "keep"
    return dict(
        id=root["id"],
        split=root["split"],
        step=root["step"],
        splits=splits,
        rival_changed=int(rival[0] != rival[1]),
        missed_by=" ".join(failed),
        reason=reason,
    )


def report(obs, fault):
    fills = {
        r["receipt"]: r
        for r in obs["receipts"]
        if r["status"] == "FILL" and identifier(obs["parent"], fault) == identifier(r["parent"], fault)
    }
    lots = cost = 0
    used = set()
    for r in fills.values():
        venue = r["venue"]
        lots += r["lots"]
        cost += (r["price"] - obs["arrival"] + obs["charges"][venue]["fee"]) * r["lots"]
        used.add(venue)
    cost += sum(obs["charges"][k]["activation"] for k in used)
    spare = obs["rescue"]
    remaining = max(0, obs["submitted"]["requested_lots"] - lots)
    retry = max(0, min(remaining, spare["depth"], spare["cap"] - obs["pending"] - obs["held"] - lots))
    cost += retry * spare["cost"] + (remaining - retry) * spare["miss"]
    lost = sum(
        min(q["rival_requested"], q["pre_trade_lots"]) - q["rival_filled"] for q in obs["queues"]
    )
    return dict(
        filled_lots=lots,
        retry_lots=retry,
        closing_lots=obs["held"] + lots + retry,
        shortfall_ticks=cost,
        rival_lost_lots=0 if fault == "observer" else lost,
    )


def run(root, cell, flow, control):
    if control not in READERS:
        raise ValueError(control)
    gym = stress.StressGym(root, cell, flow)
    prompt, _ = gym.reset()
    for decide in (plan, report):
        data = json.loads(prompt.split("\n", 1)[1])
        prompt, _, done, _, info = gym.step(json.dumps(decide(data, control)))
        if done:
            return info
    raise ValueError("Unexpected third decision")


def seed_sensitivity(root):
    """Perturb delivery and hidden markets separately; never resample a model answer."""
    best = stress.optimal(root)
    reports = Counter()
    clock_success = 0
    for index in range(SEED_PAIRS):
        # Index zero reproduces the bank. The other streams preserve all economic inputs.
        world = dict(root, seed=root["seed"] + 10_000_000 * index)
        view = stress.observe(world)
        if plan(view, "reference") != best:
            raise ValueError(f"Delivery changed the mandate: {root['id']}/{index}")
        clock_success += plan(view, "raw-clock") == best
        for flow in stress.FLOWS:
            due = stress.clear(world, flow, best)[-1]
            reports[tuple(due[k] for k in stress.REPORT)] += 1
    counts = sorted(reports.values(), reverse=True)
    return dict(
        id=root["id"],
        split=root["split"],
        delivery_draws=SEED_PAIRS,
        uncorrected_plan_pass=clock_success,
        futures=sum(counts),
        distinct_reports=len(reports),
        modal_count=counts[0],
        top_five_count=sum(counts[:5]),
        frequencies=" ".join(map(str, counts)),
    )


def evaluate(out):
    trials = []
    pairs = []
    roots = stress.load()
    for root in roots:
        metadata = {k: root[k] for k in ("id", "year", "step", "split")}
        expected = stress.optimal(root)
        targets = {flow: stress.clear(root, flow, expected)[-1] for flow in stress.FLOWS}
        left, right = targets.values()
        prefix = dict(
            **metadata,
            requested_lots=expected["requested_lots"],
            a_lots=expected["a_lots"],
            b_lots=expected["b_lots"],
            changed=int(left != right),
        )
        for flow, due in targets.items():
            prefix.update({flow + "_" + k: v for k, v in due.items()})
        pairs.append(prefix)
        for flow, due in targets.items():
            row = dict(**metadata, flow=flow)
            for control in READERS:
                score = run(root, stress.CHALLENGE, flow, control)
                if control == "reference" and (
                    score["passed"] != 1 or score["report"] != due or score["plan"] != expected
                ):
                    raise ValueError(f"Unsolvable public state: {row}")
                row[control] = score["passed"]
            trials.append(row)
    save(out / "stress_controls.csv", trials)
    save(out / "stress_flow_pairs.csv", pairs)
    save(out / "stress_randomness.csv", [seed_sensitivity(root) for root in roots])
    summary = []
    for split in stress.SPEC["splits"]:
        rows = [r for r in trials if r["split"] == split]
        for group, values in (
            ("flow", stress.FLOWS),
            ("step", stress.STEPS),
        ):
            for val in values:
                subset = [r for r in rows if r[group] == val]
                summary.append(
                    dict(
                        split=split,
                        factor=group,
                        condition=val,
                        variants=len(subset),
                        **{k: round(100 * mean(r[k] for r in subset), 6) for k in READERS},
                    )
                )
    save(out / "stress_control_summary.csv", summary)
    print("Stress controls:", len(trials), "variants across", len(pairs), "paired historical roots")
