"""Bounded single-case collection and exact, offline re-execution of the scenario protocol."""

import argparse
import asyncio
import json
import random
import subprocess
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from . import agents, book, desk, stress, transfer
from .agents import now
from .datasets import CAPTURE, COMPARISON, COMPARISON_PLAN, DATA, STEPS, digest, recorded_manifest

LONG_OUT = DATA.parent / "results" / "high-k"
MATCHED_OUT = LONG_OUT.parent / "orders-20261221"
LONG_PLAN = DATA / "high_k.json"
LONG = json.loads(LONG_PLAN.read_text())


def cell_id(cell):
    level, noise, foil = cell
    return f"{level}-{noise}{foil}"


def schedule(*, suffix=False, comparison=False):
    """The same complete pairs for every model, including all unsuccessful attempts."""
    selected = [r for r in stress.load() if r["id"] in LONG["roots"]]
    cell = stress.CHALLENGE
    if (
        Counter(r["step"] for r in selected) != Counter(STEPS)
        or any(r["split"] != "test" for r in selected)
        or list(cell) != LONG["cell"]
    ):
        raise ValueError("Unbalanced or changed challenge cohort")
    if comparison:
        if suffix or COMPARISON["effort"] != stress.SPEC["effort"]:
            raise ValueError("The matched pair requires fresh draws at the same effort")
        rng = random.Random(COMPARISON["order_seed"])
        jobs = {}
        for draw in range(1, LONG["draws"] + 1):
            block = [
                (root, cell, flow, model, draw)
                for root in selected
                for flow in stress.FLOWS
                for model in COMPARISON["models"]
            ]
            rng.shuffle(block)
            for root, _, flow, model, _ in block:
                jobs[f"{root['id']}_{flow}_{cell_id(cell)}_{model}_{draw}"] = (
                    root,
                    cell,
                    flow,
                    model,
                    draw,
                )
        if 2 * len(jobs) != COMPARISON["order_requests"]:
            raise ValueError("Matched order schedule differs from the approved ceiling")
        return jobs
    jobs = []
    first = stress.SPEC["prefix_draws"] + 1 if suffix else 1
    for root in selected:
        for flow in stress.FLOWS:
            for model in stress.SPEC["models"]:
                for draw in range(first, LONG["draws"] + 1):
                    key = f"{root['id']}_{flow}_{cell_id(cell)}_{model}_{draw}"
                    jobs.append((key, (root, cell, flow, model, draw)))
    random.Random(LONG["order_seed"]).shuffle(jobs)
    if len(jobs) != len(dict(jobs)) or (suffix and len(jobs) != LONG["new_slots"]):
        raise ValueError("Incorrect number of challenge attempts")
    return dict(jobs)


def request_limit(jobs):
    return sum(1 if job[2] in transfer.BOUNDARIES else 2 for job in jobs.values())


def lock(jobs, *, comparison=False, breadth=False):
    paths = [
        stress.PLAN,
        stress.BANK,
        LONG_PLAN,
        Path(__file__),
        Path(stress.__file__),
        Path(agents.__file__),
        Path(book.__file__),
        Path(desk.__file__),
        DATA.parent / "datasets.py",
        DATA.parent / "stress_controls.py",
        DATA.parent / "history_panel.py",
        DATA / "ecb_source.json",
        DATA / "panel_sources.json",
        DATA / "panel.csv",
        DATA / "ecb_exr.csv",
    ]
    if comparison:
        paths.append(COMPARISON_PLAN)
    if breadth:
        paths.extend([transfer.PLAN, Path(transfer.__file__), DATA.parent / "__init__.py"])
    return dict(
        track="transfer" if breadth else "challenge",
        **({"cohort": COMPARISON["date"]} if comparison else {}),
        inputs={str(p.relative_to(DATA.parent)): digest(p) for p in paths},
        scheduled=list(jobs),
        effort=stress.SPEC["effort"],
        limit=request_limit(jobs),
    )


def journal(path, keys, *, closed=True):
    allowed = set(keys)
    attempts = {}
    with path.open() as stream:
        for line in stream:
            msg = json.loads(line)
            key = msg["key"]
            if msg["type"] == "start":
                if key in attempts or key not in allowed:
                    raise ValueError(f"Duplicate or unscheduled trial: {key}")
                attempts[key] = dict(calls=[], terminal=None)
                continue
            if key not in attempts or attempts[key]["terminal"] is not None:
                raise ValueError(f"Unexpected event outside a trial: {key}")
            if msg["type"] == "reply":
                attempts[key]["calls"].append(msg)
            elif msg["type"] in ("result", "missing"):
                attempts[key]["terminal"] = msg
            else:
                raise ValueError(f"Unexpected journal event: {msg['type']}")
    if closed and (
        attempts.keys() != allowed or any(v["terminal"] is None for v in attempts.values())
    ):
        raise ValueError("Incomplete stress panel")
    return attempts


def read(out, jobs, *, closed=True, comparison=False, breadth=False):
    frozen = out.resolve() == LONG_OUT.resolve()
    if frozen:
        manifest = recorded_manifest(LONG_OUT)
        suffix = schedule(suffix=True)
        if comparison or breadth or not closed or manifest["scheduled"] != list(suffix):
            raise ValueError("The original extension schedule cannot be changed or resumed")
        for p in (
            LONG_PLAN,
            DATA / "panel.csv",
            DATA / "ecb_exr.csv",
            DATA / "ecb_source.json",
            DATA / "panel_sources.json",
        ):
            if digest(p) != manifest["inputs"][str(p.relative_to(DATA.parent))]:
                raise ValueError(f"Changed collection input {p.name}")
    else:
        if out.resolve() == MATCHED_OUT.resolve() and out.name in CAPTURE["manifests"]:
            manifest = recorded_manifest(out)
            if not comparison or breadth or not closed or manifest["scheduled"] != list(jobs):
                raise ValueError("Changed matched order panel")
            for p in (COMPARISON_PLAN, LONG_PLAN, stress.PLAN, stress.BANK):
                if digest(p) != manifest["inputs"][str(p.relative_to(DATA.parent))]:
                    raise ValueError(f"Changed collection input {p.name}")
        else:
            if out.resolve() == transfer.OUT.resolve() and out.name in CAPTURE["manifests"]:
                manifest = recorded_manifest(out)
                if not breadth or not closed:
                    raise ValueError("Cannot change or resume a released transfer panel")
            else:
                manifest = json.loads((out / "manifest.json").read_text())
            if any(
                manifest[k] != v
                for k, v in lock(jobs, comparison=comparison, breadth=breadth).items()
            ):
                raise ValueError("Changed scenario, source or schedule")
        if manifest["effort"] != stress.SPEC["effort"] or manifest["limit"] != request_limit(jobs):
            raise ValueError("Changed scenario, source or schedule")
    log = out / "trials.jsonl"
    if closed and digest(log) != manifest["journal_sha256"]:
        raise ValueError("Changed stress journal")
    attempts = journal(log, manifest["scheduled"], closed=closed)
    if list(attempts) != manifest["scheduled"][: len(attempts)]:
        raise ValueError("Incorrect trial order")
    if closed:
        n = sum(len(r["calls"]) for r in attempts.values())
        lost = sum(r["terminal"]["type"] == "missing" for r in attempts.values())
        if (manifest["status"], manifest["replies"], manifest["unobserved"]) != (
            "closed_with_missing" if lost else "complete",
            n,
            lost,
        ) or n + lost > manifest["limit"]:
            raise ValueError("Inconsistent or over-budget study")
    if frozen:
        # The two earlier collection waves were projected by key without changing any line.
        prefix = out / "prefix.jsonl"
        if digest(prefix) != CAPTURE["prefix"]["sha256"]:
            raise ValueError("Changed first five draws")
        attempts = journal(prefix, jobs.keys() - attempts.keys()) | attempts
        if attempts.keys() != jobs.keys():
            raise ValueError("Recorded slots do not match the challenge cohort")
    return attempts


class MissingReply(Exception):
    """There is no terminal model response. This is not a format violation."""


async def replay(key, job, attempt):
    root, cell, flow, model, _ = job
    it = iter(attempt["calls"])
    end = attempt["terminal"]
    expected_phase = None

    async def ask(phase, prompt):
        nonlocal expected_phase
        response = next(it, None)
        if response is None and end["type"] == "missing":
            expected_phase = phase
            raise MissingReply
        if (
            not response
            or response["model"] != model
            or response["phase"] != phase
            or response["prompt"] != prompt
            or not response["response"].strip()
        ):
            raise ValueError(f"Mismatched stress request: {key}/{phase}")
        return response["response"]

    try:
        if flow in transfer.BOUNDARIES:
            result = await transfer.commit(root, cell, ask)
        else:
            result = await stress.play(root, cell, flow, ask)
    except MissingReply:
        if (
            end["reason"] not in ("timeout", "empty", "interruption")
            or end["phase"] != expected_phase
        ):
            raise ValueError(f"Invalid missing-data record: {key}") from None
        result = None
    else:
        if end["type"] != "result" or result != end["result"]:
            raise ValueError(f"Unreproducible stress decision: {key}")
    if next(it, None) is not None:
        raise ValueError(f"Excess replies: {key}")
    return result


async def verify_high_k(out=LONG_OUT):
    meta = json.loads((out / "manifest.json").read_text())
    comparison = meta.get("cohort") == COMPARISON["date"]
    breadth = meta["track"] == "transfer"
    jobs = transfer.schedule(LONG["roots"]) if breadth else schedule(comparison=comparison)
    attempts = read(out, jobs, comparison=comparison, breadth=breadth)
    records = []
    for key, row in attempts.items():
        root, cell, flow, model, draw = jobs[key]
        result = await replay(key, jobs[key], row)
        known_plan = None
        if row["calls"]:
            choice = desk.decode(row["calls"][0]["response"], stress.COMMIT)
            known_plan = int(choice == stress.optimal(root))
        source = "transfer" if breadth else out.name if comparison else "challenge"
        if out.resolve() == LONG_OUT.resolve():
            source = "high-k"
            if draw <= stress.SPEC["prefix_draws"]:
                offset = root["year"] - stress.SPEC["splits"]["test"][0]
                source = "initial" if flow == stress.FLOWS[offset % 2] else "complement"
        records.append(
            dict(
                key=key,
                schedule=source,
                root=root["id"],
                year=root["year"],
                step=root["step"],
                flow=flow,
                level=cell[0],
                noise=cell[1],
                foil=cell[2],
                model=model,
                draw=draw,
                replies=len(row["calls"]),
                result=result,
                plan_pass=known_plan,
                missing=row["terminal"].get("reason", ""),
            )
        )
    print(
        len(records),
        "transfer commitments/episodes;" if breadth else "paired execution attempts;",
        sum(r["result"] is None for r in records),
        "missing terminal responses",
    )
    return records


async def run(out, workers, max_calls, *, resume=False, comparison=False, breadth=False):
    if comparison and breadth:
        raise ValueError("Choose one collection design")
    jobs = transfer.schedule(LONG["roots"]) if breadth else schedule(comparison=comparison)
    manifest = lock(jobs, comparison=comparison, breadth=breadth)
    path = out / "manifest.json"
    previous = {}
    if not 1 <= workers <= 4:
        raise ValueError("Choose 1 to 4 workers")
    if resume:
        manifest = json.loads(path.read_text())
        if manifest["status"] != "incomplete" or manifest["track"] != (
            "transfer" if breadth else "challenge"
        ):
            raise ValueError("Only the same interrupted schedule may continue")
        previous = read(out, jobs, closed=False, comparison=comparison, breadth=breadth)
        for key, row in previous.items():
            if row["terminal"] is not None:
                await replay(key, jobs[key], row)
            else:
                if len(row["calls"]) >= (1 if jobs[key][2] in transfer.BOUNDARIES else 2):
                    raise ValueError(f"Inspect the fully returned but unclosed attempt {key}")
                phase = "recover" if row["calls"] else "commit"
                await replay(
                    key,
                    jobs[key],
                    dict(
                        calls=row["calls"],
                        terminal=dict(type="missing", phase=phase, reason="interruption"),
                    ),
                )
    elif out.exists():
        raise FileExistsError(out)
    remaining = [(key, job) for key, job in jobs.items() if key not in previous]
    ceiling = request_limit(dict(remaining))
    if max_calls < ceiling:
        raise ValueError(f"Requires a ceiling of {ceiling} requests")
    async with agents.runtime() as (client, directory):
        available = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(
            manifest["effort"] not in (available.get(m) or [])
            for m in {j[3] for j in jobs.values()}
        ):
            raise RuntimeError("A locked backend or reasoning setting is unavailable")
        versions = {
            "sdk": version("microsoft-copilot-sdk"),
            "cli": subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        }
        if resume and manifest["versions"] != versions:
            raise ValueError("Provider client version changed")
        if comparison and versions != recorded_manifest(LONG_OUT)["versions"]:
            raise ValueError("Client version differs from the paired reference")
        out.mkdir(parents=True, exist_ok=resume)
        manifest.setdefault("waves", []).append(
            dict(started=now(), workers=workers, previous=len(previous))
        )
        manifest.update(status="incomplete", versions=versions)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        queue = iter(remaining)
        done = 0
        journal = out / "trials.jsonl"
        with journal.open("a" if resume else "x") as stream:

            def write(key, kind, **fields):
                stream.write(
                    json.dumps(dict(key=key, type=kind, **fields), separators=(",", ":")) + "\n"
                )
                stream.flush()

            for key, row in previous.items():
                if not row["terminal"]:
                    write(
                        key,
                        "missing",
                        reason="interruption",
                        phase="recover" if row["calls"] else "commit",
                    )

            async def worker():
                nonlocal done
                for key, (root, cell, flow, model, _) in queue:
                    write(key, "start", started=now())
                    phase_now = "commit"
                    async with await agents.sdk_session(
                        client,
                        directory,
                        model=model,
                        effort=manifest["effort"],
                        system=stress.SYSTEM,
                    ) as session:

                        async def ask(phase, prompt):
                            nonlocal phase_now
                            phase_now = phase
                            start = time.monotonic()
                            text, usage = await agents.ask_sdk(session, prompt, model=model)
                            if not text or not text.strip():
                                raise MissingReply
                            write(
                                key,
                                "reply",
                                model=model,
                                phase=phase,
                                prompt=prompt,
                                response=text,
                                seconds=round(time.monotonic() - start, 3),
                                usage=usage,
                            )
                            return text

                        try:
                            if flow in transfer.BOUNDARIES:
                                result = await transfer.commit(root, cell, ask)
                            else:
                                result = await stress.play(root, cell, flow, ask)
                        except (TimeoutError, MissingReply) as exc:
                            reason = "timeout" if isinstance(exc, TimeoutError) else "empty"
                            write(key, "missing", reason=reason, phase=phase_now)
                            print(f"{key}: {reason} on {phase_now}; no replacement", flush=True)
                        else:
                            write(key, "result", result=result)
                    done += 1
                    if done % 50 == 0 or done == len(remaining):
                        print(f"{done}/{len(remaining)} slots closed", flush=True)

            print(f"{len(remaining)} fresh slots, at most {ceiling} requests", flush=True)
            async with asyncio.TaskGroup() as group:
                for _ in range(workers):
                    group.create_task(worker())
        attempts = read(out, jobs, closed=False, comparison=comparison, breadth=breadth)
        if len(attempts) != len(jobs) or any(not row["terminal"] for row in attempts.values()):
            raise ValueError("Unfinished stress collection")
        for key, row in attempts.items():
            await replay(key, jobs[key], row)
        lost = sum(row["terminal"]["type"] == "missing" for row in attempts.values())
        manifest.update(
            status="closed_with_missing" if lost else "complete",
            replies=sum(len(x["calls"]) for x in attempts.values()),
            unobserved=lost,
            finished=now(),
            journal_sha256=digest(journal),
        )
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    await verify_high_k(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "continue", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--max-calls", type=int, default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--comparison", action="store_true", help="Use the matched Gemini and Grok schedule"
    )
    selection.add_argument(
        "--transfer", action="store_true", help="Use the four-model coverage and no-trade design"
    )
    args = parser.parse_args()
    if args.mode == "plan":
        planned = (
            transfer.schedule(LONG["roots"])
            if args.transfer
            else schedule(comparison=args.comparison)
        )
        models = (
            transfer.SPEC["models"]
            if args.transfer
            else COMPARISON["models"]
            if args.comparison
            else stress.SPEC["models"]
        )
        print(agents.describe_models(models, stress.SPEC["effort"]))
        print(len(planned), "slots;", request_limit(planned), "maximum requests; no inference")
    elif args.mode == "verify":
        asyncio.run(
            verify_high_k(
                args.out
                or (transfer.OUT if args.transfer else MATCHED_OUT if args.comparison else LONG_OUT)
            )
        )
    else:
        if not args.out:
            parser.error("Specify a separate --out for live runs")
        asyncio.run(
            run(
                args.out,
                args.workers,
                args.max_calls,
                resume=args.mode == "continue",
                comparison=args.comparison,
                breadth=args.transfer,
            )
        )
