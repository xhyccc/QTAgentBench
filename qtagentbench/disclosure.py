"""Matched disclosure experiment. Only the explicit run command contacts Copilot."""

import argparse
import asyncio
import json
import random
import subprocess
import time
from importlib.metadata import version
from itertools import product
from pathlib import Path

from . import MODEL_NAMES, agents, desk, identification, stress, stress_run
from .datasets import CAPTURE, DATA, digest, recorded_manifest

PLAN = DATA / "disclosure_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "disclosure"


def matched():
    roots = sorted((r for r in stress.load() if r["split"] == "test"), key=lambda r: r["id"])
    pool, uncertain = [], []
    for r, flow in product(roots, sorted(stress.FLOWS)):
        target = identification.bounds(identification.ticket_for(r, flow))
        group = pool if target["min_lots"] == target["max_lots"] else uncertain
        group.append((r, flow))
    used = {r["id"] for r, _ in uncertain}
    if len(uncertain) != SPEC["pairs"] or len(used) != len(uncertain):
        raise ValueError("Unexpected ambiguity cohort")
    for root, flow in uncertain:
        size = stress.optimal(root)["requested_lots"]
        control = min(
            (r for r, f in pool if f == flow and r["step"] == root["step"] and r["id"] not in used),
            key=lambda r: (
                abs(size - stress.optimal(r)["requested_lots"]),
                abs(root["year"] - r["year"]),
                r["id"],
            ),
        )
        used.add(control["id"])
        yield root, control, flow


def schedule():
    if SPEC["models"] != list(MODEL_NAMES):
        raise ValueError("Disclosure model roster changed")
    blocks = [
        (a["id"], role, r, flow)
        for a, b, flow in matched()
        for role, r in (("ambiguous", a), ("point", b))
    ]
    rng = random.Random(SPEC["order_seed"])
    rng.shuffle(blocks)
    jobs = {}
    for pair, role, r, flow in blocks:
        cases = {}
        for view in SPEC["views"]:
            ticket = identification.ticket_for(r, flow, public=view == "rival")
            cases[view] = (identification.prompt(ticket), identification.bounds(ticket))
        choices = list(product(MODEL_NAMES, SPEC["efforts"], SPEC["views"]))
        rng.shuffle(choices)
        for model, effort, view in choices:
            prompt, target = cases[view]
            key = f"{r['id']}_{flow}_{model}_{effort}_{view}"
            jobs[key] = dict(
                pair=pair,
                role=role,
                root=r["id"],
                step=r["step"],
                flow=flow,
                model=model,
                effort=effort,
                view=view,
                prompt=prompt,
                target=target,
            )
    if len(jobs) != SPEC["ceiling"]:
        raise ValueError("Incomplete disclosure roster")
    return jobs


def lock(jobs):
    files = [
        PLAN,
        stress.BANK,
        stress.PLAN,
        Path(__file__),
        *(Path(m.__file__) for m in (agents, desk, stress, identification)),
    ]
    return dict(
        track="disclosure",
        scheduled=list(jobs),
        limit=len(jobs),
        inputs={str(p.relative_to(DATA.parent)): digest(p) for p in files},
    )


def verify_attempt(key, job, terminal):
    base = {k: v for k, v in job.items() if k not in ("prompt", "target")}
    answer = None
    if terminal["type"] == "missing":
        if terminal["reason"] not in ("interruption", "timeout", "empty"):
            raise ValueError(f"Unexpected missing reason {key}")
        passed = None
        status = terminal["reason"]
    else:
        if (
            terminal["type"] != "result"
            or not terminal["response"].strip()
            or any(job[k] != terminal[k] for k in ("model", "effort", "prompt"))
        ):
            raise ValueError(f"Mismatched disclosure response {key}")
        answer = desk.decode(terminal["response"], job["target"])
        passed = int(answer == job["target"])
        status = "pass" if passed else "bounds" if answer else "format"
    return dict(
        key=key,
        **base,
        **job["target"],
        status=status,
        passed=passed,
        answer_min=answer["min_lots"] if answer else None,
        answer_max=answer["max_lots"] if answer else None,
    )


def read(out, jobs, *, closed=True):
    if out.resolve() == OUT.resolve() and OUT.name in CAPTURE["manifests"]:
        if not closed:
            raise ValueError("Cannot reopen the archived disclosure trial")
        m = recorded_manifest(out)
    else:
        m = json.loads((out / "manifest.json").read_text())
    if any(m[k] != v for k, v in lock(jobs).items()):
        raise ValueError("Disclosure inputs or schedule changed")
    path = out / "trials.jsonl"
    if closed and digest(path) != m["journal_sha256"]:
        raise ValueError("Changed disclosure journal")
    attempts = stress_run.journal(path, jobs, closed=closed)
    if list(attempts) != list(jobs)[: len(attempts)]:
        raise ValueError("Disclosure jobs started out of order")
    rows = {}
    for key, a in attempts.items():
        if a["calls"]:
            raise ValueError("Only one terminal event per disclosure job is permitted")
        if a["terminal"] is not None:
            rows[key] = verify_attempt(key, jobs[key], a["terminal"])
    if closed:
        missing = sum(r["passed"] is None for r in rows.values())
        if (m["status"], m["unobserved"], m["replies"]) != (
            "closed_with_missing" if missing else "complete",
            missing,
            len(jobs) - missing,
        ):
            raise ValueError("Disclosure manifest counts disagree")
    return attempts, rows


async def run(out, workers, max_calls, *, resume=False):
    jobs = schedule()
    path = out / "manifest.json"
    prior = {}
    m = lock(jobs)
    if resume:
        m = json.loads(path.read_text())
        if m["status"] != "incomplete":
            raise ValueError("Only an interrupted disclosure run can continue")
        prior, _ = read(out, jobs, closed=False)
    elif out.exists():
        raise FileExistsError(out)
    remaining = [k for k in jobs if k not in prior]
    if not 1 <= workers <= 4 or max_calls < len(remaining):
        raise ValueError(f"Choose 1--4 workers and a ceiling of at least {len(remaining)}")
    async with agents.runtime() as (client, directory):
        available = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(
            not set(SPEC["efforts"]) <= set(available.get(model) or []) for model in MODEL_NAMES
        ):
            raise RuntimeError("Unavailable disclosure model or effort")
        versions = dict(
            sdk=version("microsoft-copilot-sdk"),
            cli=subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        )
        if resume and versions != m["versions"]:
            raise ValueError("Changed SDK or CLI")
        out.mkdir(parents=True, exist_ok=resume)
        m.setdefault("waves", []).append(
            dict(started=agents.now(), workers=workers, previous=len(prior))
        )
        m.update(status="incomplete", versions=versions)
        path.write_text(json.dumps(m, indent=2) + "\n")
        journal = out / "trials.jsonl"
        queue = iter(remaining)
        with journal.open("a" if resume else "x") as f:

            def write(key, kind, **values):
                f.write(
                    json.dumps(dict(key=key, type=kind, **values), separators=(",", ":")) + "\n"
                )
                f.flush()

            for key, trial in prior.items():
                if trial["terminal"] is None:
                    write(key, "missing", reason="interruption")
            done = 0

            async def worker():
                nonlocal done
                for key in queue:
                    job = jobs[key]
                    write(key, "start", started=agents.now())
                    async with await agents.sdk_session(
                        client, directory, model=job["model"], effort=job["effort"]
                    ) as session:
                        start = time.monotonic()
                        try:
                            answer, usage = await agents.ask_sdk(
                                session, job["prompt"], model=job["model"]
                            )
                        except TimeoutError:
                            write(key, "missing", reason="timeout")
                        else:
                            if not answer or not answer.strip():
                                write(key, "missing", reason="empty")
                            else:
                                write(
                                    key,
                                    "result",
                                    model=job["model"],
                                    effort=job["effort"],
                                    prompt=job["prompt"],
                                    response=answer,
                                    seconds=round(time.monotonic() - start, 3),
                                    usage=usage,
                                )
                    done += 1
                    if done % 50 == 0 or done == len(remaining):
                        print(f"{done}/{len(remaining)} disclosure slots closed", flush=True)

            print(f"{len(remaining)} single-turn synthetic requests, no replacement", flush=True)
            async with asyncio.TaskGroup() as group:
                for _ in range(workers):
                    group.create_task(worker())
        _, rows = read(out, jobs, closed=False)
        if len(rows) != len(jobs):
            raise ValueError("Disclosure panel incomplete")
        missing = sum(r["passed"] is None for r in rows.values())
        m.update(
            status="closed_with_missing" if missing else "complete",
            unobserved=missing,
            replies=len(rows) - missing,
            finished=agents.now(),
            journal_sha256=digest(journal),
        )
        path.write_text(json.dumps(m, indent=2) + "\n")
    read(out, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "continue", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.mode == "plan":
        print(
            len(schedule()), "single-turn calls;", SPEC["models"], SPEC["efforts"], "no inference"
        )
    elif args.mode == "verify":
        print(len(read(args.out or OUT, schedule())[1]), "verified disclosure slots")
    else:
        if not args.out:
            parser.error("Specify an unused directory for collection")
        asyncio.run(run(args.out, args.workers, args.max_calls, resume=args.mode == "continue"))
