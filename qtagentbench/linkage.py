"""Which one of two update triggers should an execution auditor inspect?"""

import argparse
import asyncio
import json
import random
import subprocess
import time
from importlib.metadata import version
from itertools import product
from pathlib import Path

from . import MODEL_NAMES, agents, desk, stress, stress_run
from .datasets import CAPTURE, DATA, digest, recorded_manifest

PLAN = DATA / "linkage_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "linkage"
FIELDS = ("query", "external_min", "external_max", "linked_min", "linked_max")
VIEWS = ("raw", "net")
PROMPT = (
    "Audit one synthetic market. Vectors are lots at venues A,B. We bought own from "
    "before. Next apply signed depth changes; then a rival sweeps available lots up to "
    "request at each venue separately, getting actual. All prices are eligible. "
    "All changes happened. A linked change would disappear if our order were omitted; "
    "an external one would remain. The confirmed change has the stated cause. "
    "Each of bundles 1 and 2 independently has an unknown cause, common to its changes. "
    "Without our buy, start at before and apply only external changes. Rival requests "
    "are fixed. Loss is total rival lots without our buy MINUS total actual, possibly negative. "
    "You may inspect ONE bundle's cause. For each possible answer, find the tight min and "
    "max loss over the other bundle's possible causes. Choose the inspection that minimizes "
    "the WORST of those two widths (max minus min), choosing 1 on ties. "
    "Return one JSON object with only integer fields query (1 or 2), external_min, "
    "external_max, linked_min, linked_max, for the chosen bundle. "
)


def losses(case):
    """Four potential outcomes; one means remove the entire linked bundle."""
    outcomes = {}
    for flags in product((0, 1), repeat=2):
        depth = case["before"].copy()
        for code, delta in case["updates"].items():
            linked = case["cause"] == "linked" if code == "confirmed" else flags[int(code) - 1]
            if not linked:
                depth = [b + change for b, change in zip(depth, delta, strict=True)]
                if min(depth) < 0:
                    raise ValueError("Infeasible counterfactual depth")
        counter = sum(min(b, r) for b, r in zip(depth, case["request"], strict=True))
        outcomes[flags] = counter - sum(case["actual"])
    return outcomes


def policies(case):
    grid = losses(case)
    result = {}
    for i in (1, 2):
        answers = []
        for status in (0, 1):
            values = [v for pair, v in grid.items() if pair[i - 1] == status]
            answers.extend((min(values), max(values)))
        width = max(answers[1] - answers[0], answers[3] - answers[2])
        result[i] = (width, dict(zip(FIELDS, (i, *answers), strict=True)))
    return result


def optimal(case):
    options = policies(case)
    return min(options.values(), key=lambda x: x[0])[1]


def initial(root):
    choices = []
    for flow in ("refill", "withdrawal"):
        receipts, queues, _, _ = stress.clear(root, flow, stress.optimal(root))
        own = [sum(r["lots"] for r in receipts if r["venue"] == v) for v in "AB"]
        if min(own):
            before = [r["pre_trade_lots"] for r in queues]
            left = [b - f for b, f in zip(before, own, strict=True)]
            choices.append((min(left), flow, before, own, left))
    return max(choices, key=lambda row: row[0]) if choices else None


def pair(root, switch, label):
    _, flow, before, own, left = initial(root)
    rng = random.Random(SPEC["case_seed"] + root["seed"])
    for _ in range(20000):
        updates = {key: [rng.randint(-6, 6), rng.randint(-6, 6)] for key in ("confirmed", "1", "2")}
        if any(not any(v) for v in updates.values()):
            continue
        # The worst intermediate depth omits every addition and keeps every cancellation.
        if any(left[i] + sum(min(0, v[i]) for v in updates.values()) < 0 for i in range(2)):
            continue
        request = [rng.randint(2, 18) for _ in range(2)]
        actual = [min(request[i], left[i] + sum(d[i] for d in updates.values())) for i in range(2)]
        if not sum(actual):
            continue
        cases = [
            dict(before=before, own=own, updates=updates, request=request, actual=actual, cause=c)
            for c in ("external", "linked")
        ]
        widths = [[w for w, _ in policies(c).values()] for c in cases]
        if any(a == b for a, b in widths) or not any(min(w) for w in widths):
            continue
        if (widths[0].index(min(widths[0])) != widths[1].index(min(widths[1]))) != switch:
            continue
        if optimal(cases[0])["query"] != label:
            updates["1"], updates["2"] = updates["2"], updates["1"]
        return flow, cases
    raise ValueError(f"No valid linkage pair: {root['id']}")


def bank():
    pool = [r for r in stress.load() if r["split"] == "test" and initial(r)]
    rng = random.Random(SPEC["case_seed"])
    rng.shuffle(pool)
    used = []
    for n in range(SPEC["windows"]):
        selected = min(pool, key=lambda r: used.count(r["year"]))
        used.append(selected["year"])
        pool.remove(selected)
        switch = n % 2 == 0
        flow, cases = pair(selected, switch, 1 + (n // 2) % 2)
        yield selected, flow, switch, cases


def prompt(case, view, seed):
    packet = case.copy()
    if view == "net":
        instructions = "updates gives the reconciled net signed changes by group."
    elif view == "raw":
        rng = random.Random(seed)
        rows = []
        for key, delta in packet.pop("updates").items():
            for venue, size in zip("AB", delta, strict=True):
                if size:
                    rows.append([rng.randrange(100, 999), 2, "Q", key, venue, size])
        ids = rng.sample(range(100, 999), len(rows) + 1)
        for row, identifier in zip(rows, ids[:-1], strict=True):
            row[0] = identifier
        stale, echo = rng.sample(rows, 2)
        rows += [
            [stale[0], 1, *stale[2:5], -stale[5]],
            echo.copy(),
            [ids[-1], 2, "R", "1", "B", -3],
        ]
        rng.shuffle(rows)
        packet["feed"] = rows
        instructions = (
            "feed rows are [id,revision,instrument,group,venue,change]. Only Q counts. "
            "Take highest revision per id once; ignore repeat copies. Sum by group and venue. "
            "An absent change is zero."
        )
    else:
        raise ValueError(view)
    return PROMPT + instructions + "\n" + json.dumps(packet, separators=(",", ":"))


def schedule():
    if list(MODEL_NAMES) != SPEC["models"]:
        raise ValueError("Unexpected service roster")
    cases = []
    for root, flow, switch, variants in bank():
        for view, case in product(VIEWS, variants):
            cases.append(
                dict(
                    root=root["id"],
                    flow=flow,
                    year=root["year"],
                    switch=int(switch),
                    view=view,
                    cause=case["cause"],
                    prompt=prompt(case, view, root["seed"]),
                    target=optimal(case),
                )
            )
    rng = random.Random(SPEC["order_seed"])
    rng.shuffle(cases)
    jobs = {}
    for case in cases:
        for model in rng.sample(SPEC["models"], len(MODEL_NAMES)):
            key = "_".join([case["root"], case["cause"], case["view"], model])
            jobs[key] = dict(**case, model=model, effort=SPEC["effort"])
    if len(jobs) != SPEC["ceiling"]:
        raise ValueError("Incomplete intervention design")
    return jobs


def lock(jobs):
    files = [
        PLAN,
        Path(__file__),
        stress.BANK,
        stress.PLAN,
        *(Path(m.__file__) for m in (agents, desk, stress, stress_run)),
    ]
    return dict(
        track="linkage",
        scheduled=list(jobs),
        limit=len(jobs),
        timeout_seconds=SPEC["timeout"],
        inputs={str(p.relative_to(DATA.parent)): digest(p) for p in files},
    )


def read(out=OUT):
    jobs = schedule()
    if out.resolve() == OUT.resolve() and OUT.name in CAPTURE["manifests"]:
        manifest = recorded_manifest(out)
    else:
        manifest = json.loads((out / "manifest.json").read_text())
    if any(manifest[k] != v for k, v in lock(jobs).items()):
        raise ValueError("Changed linkage design, collector or roster")
    path = out / "trials.jsonl"
    if digest(path) != manifest["journal_sha256"]:
        raise ValueError("Changed linkage journal")
    attempts = stress_run.journal(path, jobs)
    if list(attempts) != list(jobs):
        raise ValueError("Incorrect linkage job order")
    missing = 0
    for key, a in attempts.items():
        end = a["terminal"]
        if a["calls"] or any(end[k] != jobs[key][k] for k in ("model", "prompt", "effort")):
            raise ValueError(f"Unmatched observation: {key}")
        if end["type"] == "missing":
            if end["reason"] not in ("timeout", "empty"):
                raise ValueError(f"Unknown missing category: {key}")
            missing += 1
        elif not end["response"].strip():
            raise ValueError(f"Empty response: {key}")
    if (manifest["unobserved"], manifest["replies"], manifest["status"]) != (
        missing,
        len(jobs) - missing,
        "closed_with_missing" if missing else "complete",
    ):
        raise ValueError("Incorrect linkage counts")
    return jobs, attempts


async def run(out, max_calls):
    jobs = schedule()
    if out.exists():
        raise FileExistsError(out)
    if max_calls != len(jobs) or SPEC["timeout"] != 120:
        raise ValueError("Use the fixed linkage budget")
    meta = lock(jobs)
    async with agents.runtime() as (client, directory):
        catalog = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(SPEC["effort"] not in (catalog.get(m) or []) for m in MODEL_NAMES):
            raise RuntimeError("Missing linkage model or effort")
        versions = dict(
            sdk=version("microsoft-copilot-sdk"),
            cli=subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        )
        out.mkdir(parents=True, exist_ok=False)
        path, journal = out / "manifest.json", out / "trials.jsonl"
        meta.update(versions=versions, started=agents.now(), workers=4, status="incomplete")
        path.write_text(json.dumps(meta, indent=2) + "\n")
        queue = iter(jobs.items())
        done = missing = 0
        with journal.open("x") as f:

            def write(**event):
                f.write(json.dumps(event, separators=(",", ":")) + "\n")
                f.flush()

            async def worker():
                nonlocal done, missing
                for key, job in queue:
                    row = {k: job[k] for k in ("model", "effort", "prompt")}
                    write(key=key, type="start", started=agents.now())
                    async with await agents.sdk_session(
                        client, directory, model=row["model"], effort=row["effort"]
                    ) as session:
                        start = time.monotonic()
                        try:
                            reply, usage = await agents.ask_sdk(
                                session, row["prompt"], model=row["model"]
                            )
                        except TimeoutError:
                            row.update(type="missing", reason="timeout")
                        else:
                            if reply and reply.strip():
                                row.update(type="result", response=reply, usage=usage)
                            else:
                                row.update(type="missing", reason="empty")
                        write(key=key, seconds=round(time.monotonic() - start, 3), **row)
                    missing += row["type"] == "missing"
                    done += 1
                    if done % 64 == 0:
                        print(done, "closed;", missing, "unobserved", flush=True)

            print(len(jobs), "isolated synthetic linkage tasks, no replacements", flush=True)
            async with asyncio.TaskGroup() as group:
                for _ in range(4):
                    group.create_task(worker())
        meta.update(
            status="closed_with_missing" if missing else "complete",
            finished=agents.now(),
            unobserved=missing,
            replies=done - missing,
            journal_sha256=digest(journal),
        )
        path.write_text(json.dumps(meta, indent=2) + "\n")
    read(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "verify"))
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        print(
            len(schedule()),
            "isolated sessions;",
            agents.describe_models(MODEL_NAMES, SPEC["effort"]),
        )
    elif args.mode == "verify":
        print(len(read(args.out or OUT)[0]), "verified linkage sessions")
    elif not args.out:
        parser.error("Live inference requires an unused --out directory")
    else:
        asyncio.run(run(args.out, args.max_calls))
