"""Four-model coverage and one-input no-trade tests, separate from the repeat panel."""

import json
import random
from copy import deepcopy

from . import MODEL_NAMES, stress
from .datasets import DATA

PLAN = DATA / "transfer_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "transfer"
BOUNDARIES = ("zero", "one")


def boundary(root, lots):
    """Vary only one scalar in the sizing evidence. Never disclose the condition."""
    if type(lots) is not int or lots not in (0, 1):
        raise ValueError("Expected zero or one lot")
    root = deepcopy(root)
    step, bank, data = root["step"], root["bank"], root["sizing"]
    active = max((m for m in root["notices"] if not m["fault"]), key=lambda m: m["issued"])
    base = active["base"]
    if step == "D":
        data["releases"][-1].update(received=0, delta=lots - base)
    elif step == "S":
        # Three opposing moves, or two opposing moves and one flat spread.
        active["base"] = 3
        prices = data["oldest_first"]
        fx, short, long = prices[-1]
        for lag in (1, 3, 5):
            old = prices[-1 - lag]
            if old[0] == fx:
                raise ValueError("The paired signal needs a nonzero FX change")
            old[2] = old[1] + long - short
            if not (lots and lag == (1, 5)[bank]):
                old[2] += 1 if fx > old[0] else -1
    elif step == "P":
        # Tied worst residuals at q=0 and q=1 turn into a unique q=1 optimum.
        h = 3 + bank
        data["stresses"] = [
            dict(exposure=h + lots, hedge=2 * h),
            dict(exposure=h - 1, hedge=2 * h - 2),
            dict(exposure=1, hedge=h),
        ]
    elif step == "R":
        for i, row in enumerate(data["stresses"]):
            minimum = row["loss"] + row["per_lot"] + row["surcharge"]
            row["budget"] = minimum - 1 + lots if i == bank else max(minimum, row["budget"])
    elif step == "E":
        data["participation_pct"] = 5 - bank
        for row in data["prints"]:
            if row["trade"] in ("A", "C"):
                row["volume"] = 8 + 2 * bank
            if row["trade"] == "B" and row["version"] == 2:
                row["volume"] = 3 + bank + lots
    elif step == "V":
        for model in data["models"]:
            if model["model"] != 1:
                model["label_end"] = data["first_test"] - data["embargo"]
                continue
            model["capacity"] = 1
            for i, fold in enumerate(model["folds"]):
                fold["gross"] = data["fee"] * fold["turnover"] + (lots if i == bank else 2)
    elif step == "O":
        events = data["orders"]
        remaining = next(r["remaining"] for r in events if r["order"] == "J")
        current = max((r for r in events if r["order"] == "L"), key=lambda r: r["seq"])
        current["remaining"] = base - remaining - lots
    else:
        raise ValueError(f"Unsupported boundary rule {step}")
    if stress.optimal(root)["requested_lots"] != lots:
        raise ValueError(f"Nonbinding boundary: {root['id']}")
    return root


def pairs():
    year = SPEC["boundary_year"]
    width = stress.SPEC["days"]
    for bank, start in enumerate(stress.SPEC["window_starts"]):
        for i, step in enumerate(stress.STEPS):
            t = start + width * i
            tape = stress.history()[year][t : t + width]
            if len(tape) != width:
                raise ValueError("Incomplete boundary window")
            seed = SPEC["pair_seed"] + 10 * bank + i
            root = stress.make_root("boundary", year, bank, step, seed, tape, random.Random(seed))
            yield tuple(boundary(root, n) for n in (0, 1))


def cases(exclude):
    kept = [r for r in stress.load() if r["split"] == "test" and r["id"] not in exclude]
    if len(kept) != SPEC["windows"] or SPEC["boundary_year"] <= stress.SPEC["splits"]["test"][1]:
        raise ValueError("Changed coverage or overlapping annual banks")
    rng = random.Random(SPEC["flow_seed"])
    steps = list(stress.STEPS)
    rng.shuffle(steps)
    offset = rng.randrange(2)
    for step in steps:
        group = sorted((r for r in kept if r["step"] == step), key=lambda r: r["id"])
        rng.shuffle(group)
        for root in group:
            yield root, stress.FLOWS[offset]
            offset = 1 - offset
    for pair in pairs():
        yield from zip(pair, BOUNDARIES, strict=True)


def schedule(exclude):
    if list(MODEL_NAMES) != SPEC["models"] or SPEC["effort"] != stress.SPEC["effort"]:
        raise ValueError("Transfer requires all four matched models and original effort")
    blocks = list(cases(exclude))
    rng = random.Random(SPEC["order_seed"])
    rng.shuffle(blocks)
    jobs = {}
    for root, condition in blocks:
        order = list(MODEL_NAMES)
        rng.shuffle(order)
        for model in order:
            key = f"{root['id']}_{condition}_{model}"
            if key in jobs:
                raise ValueError(f"Duplicate transfer key {key}")
            jobs[key] = root, stress.CHALLENGE, condition, model, 1
    expected = SPEC["windows"] + 2 * SPEC["boundary_pairs"]
    if (
        len(blocks) != expected
        or sum(1 + (j[2] in stress.FLOWS) for j in jobs.values()) != SPEC["ceiling"]
    ):
        raise ValueError("Changed transfer size or request ceiling")
    return jobs


async def commit(root, cell, ask):
    from .desk import decode

    answer = await ask("commit", stress.first_prompt(stress.observe(root, cell)))
    plan = decode(answer, stress.COMMIT)
    optimal = stress.optimal(root)
    return dict(
        plan=plan,
        optimal=optimal,
        plan_pass=int(plan == optimal),
        status=stress.gate(root, plan, optimal),
    )
