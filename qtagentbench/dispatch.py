"""Collect one isolated controller compilation per draw. Never query a model inside a tick."""

import argparse
import asyncio
import json
import random
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from . import agents, desk, stream, stress_run
from .agents import now
from .datasets import CAPTURE, COMPARISON, COMPARISON_PLAN, DATA, digest, recorded_manifest

OUT = DATA.parent / "results" / "dispatch"
MATCHED_OUT = OUT.parent / "controllers-20261221"
PROMPT = DATA / "dispatch.txt"
SPEC = stream.SPEC


def decode(text):
    fields = stream.Program._fields
    obj = desk.decode(text, fields)
    if obj is None:
        return None
    binary = {"clock", "sequence", "unique", "reserve", "fees", "tie_b"}
    for name, value in obj.items():
        upper = 1 if name in binary else 63 if name == "guards" else 32 if name == "divisor" else 16
        if not int(name == "divisor") <= value <= upper:
            return None
    return stream.Program(**obj)


def schedule(*, comparison=False):
    if comparison:
        if COMPARISON["effort"] != SPEC["effort"]:
            raise ValueError("Mismatched controller reasoning effort")
        rng = random.Random(COMPARISON["program_seed"])
        jobs = {}
        for draw in range(1, SPEC["program_draws"] + 1):
            block = list(COMPARISON["models"])
            rng.shuffle(block)
            for model in block:
                jobs[f"{model}_{draw}"] = (model, draw)
        if len(jobs) != COMPARISON["controller_requests"]:
            raise ValueError("Matched controller schedule differs from the approved ceiling")
        return jobs
    jobs = [
        (f"{model}_{draw}", (model, draw))
        for model in SPEC["program_models"]
        for draw in range(1, SPEC["program_draws"] + 1)
    ]
    random.Random(SPEC["program_seed"]).shuffle(jobs)
    if len(jobs) != len(dict(jobs)):
        raise ValueError("Duplicate compiler slot")
    return dict(jobs)


def budget():
    root = stress_run.LONG_OUT
    prior = recorded_manifest(root)
    if prior["status"] not in ("complete", "closed_with_missing"):
        raise ValueError("The large-k collection must be closed first")
    if digest(root / "trials.jsonl") != prior["journal_sha256"]:
        raise ValueError("Changed high-k response journal")
    # Allow for one unlogged request at every interrupted slot, even if never transmitted.
    return prior["limit"] - prior["replies"] - prior["unobserved"]


def lock(*, comparison=False):
    files = [
        PROMPT,
        stream.PLAN,
        Path(__file__),
        Path(stream.__file__),
        Path(agents.__file__),
        Path(desk.__file__),
        stress_run.LONG_OUT / "manifest.json",
    ]
    if comparison:
        files.append(COMPARISON_PLAN)
    return dict(
        track="dispatch",
        **({"cohort": COMPARISON["date"]} if comparison else {}),
        scheduled=list(schedule(comparison=comparison)),
        inputs={str(f.relative_to(DATA.parent)): digest(f) for f in files},
        remaining=COMPARISON["controller_requests"] if comparison else budget(),
        effort=SPEC["effort"],
    )


def read(out=OUT, *, closed=True, comparison=False):
    jobs = schedule(comparison=comparison)
    if out.resolve() == OUT.resolve():
        manifest = recorded_manifest(OUT)
        if comparison or not closed or manifest["scheduled"] != list(jobs) or manifest["remaining"] != budget():
            raise ValueError("Changed controller schedule or allowance")
        if digest(PROMPT) != manifest["inputs"]["data/dispatch.txt"]:
            raise ValueError("Changed controller prompt")
    elif out.resolve() == MATCHED_OUT.resolve() and out.name in CAPTURE["manifests"]:
        manifest = recorded_manifest(out)
        if not comparison or not closed or manifest["scheduled"] != list(jobs):
            raise ValueError("Changed matched controller panel")
        for p in (COMPARISON_PLAN, PROMPT, stream.PLAN):
            if digest(p) != manifest["inputs"][str(p.relative_to(DATA.parent))]:
                raise ValueError(f"Changed collection input {p.name}")
    else:
        manifest = json.loads((out / "manifest.json").read_text())
        if any(manifest[k] != v for k, v in lock(comparison=comparison).items()):
            raise ValueError("Altered controller study")
    if manifest["effort"] != SPEC["effort"]:
        raise ValueError("Unexpected reasoning effort")
    log = out / "calls.jsonl"
    if len(jobs) > manifest["remaining"] or (closed and digest(log) != manifest["journal_sha256"]):
        raise ValueError("Invalid controller budget or journal")
    attempts = {}
    with log.open() as f:
        for line in f:
            msg = json.loads(line)
            key = msg["key"]
            if msg["type"] == "start":
                if key not in jobs or key in attempts:
                    raise ValueError(f"Unexpected controller start {key}")
                attempts[key] = None
                continue
            if key not in attempts or attempts[key] is not None:
                raise ValueError(f"Unmatched controller answer {key}")
            if msg["type"] == "reply":
                if msg["model"] != jobs[key][0] or not msg["response"].strip():
                    raise ValueError(f"Invalid controller response {key}")
            elif msg["type"] != "missing" or msg["reason"] not in ("empty", "timeout", "interruption"):
                raise ValueError(f"Unexpected event for {key}")
            attempts[key] = msg
    if list(attempts) != list(jobs)[: len(attempts)]:
        raise ValueError("Changed controller order")
    if closed:
        if attempts.keys() != jobs.keys() or None in attempts.values():
            raise ValueError("Incomplete controller panel")
        missing = sum(v["type"] == "missing" for v in attempts.values())
        if (manifest["status"], manifest["unobserved"], manifest["replies"]) != (
            "closed_with_missing" if missing else "complete",
            missing,
            len(jobs) - missing,
        ):
            raise ValueError("Invalid controller counts")
    return attempts


def verify(out=OUT):
    comparison = json.loads((out / "manifest.json").read_text()).get("cohort") == COMPARISON["date"]
    jobs = schedule(comparison=comparison)
    records = []
    for key, msg in read(out, comparison=comparison).items():
        model, draw = jobs[key]
        missing = msg["type"] == "missing"
        program = None if missing else decode(msg["response"])
        records.append(
            dict(
                key=key,
                model=model,
                draw=draw,
                program=program,
                status="missing" if missing else "invalid" if program is None else "valid",
            )
        )
    return records


async def collect(out, workers, max_calls, *, resume=False, comparison=False):
    jobs = schedule(comparison=comparison)
    manifest = lock(comparison=comparison)
    path = out / "manifest.json"
    prior = json.loads((stress_run.LONG_OUT / "manifest.json").read_text())
    if not 1 <= workers <= 4 or len(jobs) > manifest["remaining"]:
        raise ValueError("Insufficient reserved slots or invalid worker count")
    previous = {}
    if resume:
        manifest = json.loads(path.read_text())
        if manifest["status"] != "incomplete":
            raise ValueError("Cannot repeat a closed compilation")
        previous = read(out, closed=False, comparison=comparison)
    elif out.exists():
        raise FileExistsError(out)
    if max_calls < len(jobs) - len(previous):
        raise ValueError("Not enough calls for all untouched slots")
    prompt = PROMPT.read_text()
    async with agents.runtime() as (client, directory):
        versions = dict(
            sdk=version("microsoft-copilot-sdk"),
            cli=subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        )
        if versions != prior["versions"] or (resume and manifest["versions"] != versions):
            raise ValueError("Compilation client differs from the high-k client")
        available = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(SPEC["effort"] not in (available.get(m) or []) for m in {j[0] for j in jobs.values()}):
            raise RuntimeError("Requested compiler model or effort unavailable")
        out.mkdir(exist_ok=resume, parents=True)
        manifest.setdefault("waves", []).append(
            dict(started=now(), previous=len(previous), workers=workers)
        )
        manifest.update(status="incomplete", versions=versions)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        pending = iter([key for key in jobs if key not in previous])
        log = out / "calls.jsonl"
        with log.open("a" if resume else "x") as f:

            def write(key, kind, **fields):
                f.write(json.dumps(dict(key=key, type=kind, **fields)) + "\n")
                f.flush()

            for key, row in previous.items():
                if row is None:
                    write(key, "missing", reason="interruption")

            async def worker():
                for key in pending:
                    model, _ = jobs[key]
                    write(key, "start", started=now())
                    async with await agents.sdk_session(
                        client, directory, model=model, effort=SPEC["effort"]
                    ) as session:
                        start = time.monotonic()
                        try:
                            text, usage = await agents.ask_sdk(session, prompt, model=model)
                        except TimeoutError:
                            write(key, "missing", reason="timeout")
                        else:
                            if text and text.strip():
                                write(
                                    key,
                                    "reply",
                                    model=model,
                                    response=text,
                                    usage=usage,
                                    seconds=round(time.monotonic() - start, 3),
                                )
                            else:
                                write(key, "missing", reason="empty")

            async with asyncio.TaskGroup() as group:
                for _ in range(workers):
                    group.create_task(worker())
        records = read(out, closed=False, comparison=comparison)
        if len(records) != len(jobs) or None in records.values():
            raise ValueError("Incomplete compilation")
        lost = sum(r["type"] == "missing" for r in records.values())
        manifest.update(
            status="closed_with_missing" if lost else "complete",
            unobserved=lost,
            replies=len(records) - lost,
            finished=now(),
            journal_sha256=digest(log),
        )
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified compilation slots:", len(verify(out)), "unobserved:", lost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "continue", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--comparison", action="store_true", help="Use the matched Gemini and Grok schedule")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--max-calls", type=int, default=0)
    opts = parser.parse_args()
    if opts.mode == "plan":
        models = COMPARISON["models"] if opts.comparison else SPEC["program_models"]
        print(agents.describe_models(models, SPEC["effort"]))
        print(len(schedule(comparison=opts.comparison)), "compiler slots; one request per slot")
    elif opts.mode == "verify":
        print("Verified controller proposals:", len(verify(opts.out or (MATCHED_OUT if opts.comparison else OUT))))
    else:
        if not opts.out:
            parser.error("Specify a separate --out for live runs")
        asyncio.run(collect(opts.out, opts.workers, opts.max_calls, resume=opts.mode == "continue",
                            comparison=opts.comparison))
