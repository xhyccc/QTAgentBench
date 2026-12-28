"""One post hoc Grok 4.7 high-effort wave, separate from the sealed 120 s panel."""

import argparse
import asyncio
import hashlib
import json
import math
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from . import agents, disclosure
from .datasets import CAPTURE, digest, recorded_manifest

MODEL, EFFORT = "grok-4.7", "high"
TIMEOUT = 900
WORKERS = 4
OUT = disclosure.OUT.parent / "disclosure-grok-high-900s"


def schedule():
    original = disclosure.schedule()
    _, scores = disclosure.read(disclosure.OUT, original)
    jobs = {k: j for k, j in original.items() if (j["model"], j["effort"]) == (MODEL, EFFORT)}
    if len(jobs) != 52 or any(scores[k]["status"] != "timeout" for k in jobs):
        raise ValueError("Expected exactly the 52 timed-out Grok high disclosure requests")
    return jobs


def lock(jobs):
    prompts = json.dumps([[k, j["prompt"]] for k, j in jobs.items()], separators=(",", ":"))
    return dict(
        **disclosure.lock(jobs),
        arm=OUT.name,
        parent_sha256=CAPTURE["manifests"]["disclosure"],
        collector_sha256=digest(Path(__file__)),
        ordered_prompts_sha256=hashlib.sha256(prompts.encode()).hexdigest(),
        model=MODEL,
        effort=EFFORT,
        timeout_seconds=TIMEOUT,
        workers=WORKERS,
    )


def read(out=OUT):
    jobs = schedule()
    if out.resolve() == OUT.resolve() and OUT.name in CAPTURE["manifests"]:
        manifest = recorded_manifest(out)
    else:
        manifest = json.loads((out / "manifest.json").read_text())
    if any(manifest[k] != v for k, v in lock(jobs).items()):
        raise ValueError("Changed Grok retry design or source")
    records, scores = disclosure.read(out, jobs)
    for key, record in records.items():
        end = record["terminal"]
        seconds = end["seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid wait time for {key}")
        if end["type"] == "result" and end["usage"]["model"] != MODEL:
            raise ValueError(f"Unexpected usage model for {key}")
    return records, scores


async def request(session, prompt):
    # agents.ask_sdk has a fixed deadline and is hash-locked by the original experiments.
    usage = []

    def observe(event):
        if event.type.value == "assistant.usage":
            usage.append(event.data)

    unsubscribe = session.on(observe)
    start = time.monotonic()
    try:
        reply = await session.send_and_wait(prompt, timeout=TIMEOUT, max_tool_turns=1)
    except TimeoutError:
        return dict(type="missing", reason="timeout", seconds=round(time.monotonic() - start, 3))
    finally:
        unsubscribe()
    seconds = round(time.monotonic() - start, 3)
    if not reply or not usage or any(u.model != MODEL for u in usage):
        raise RuntimeError("Missing SDK usage or unexpected retry model identity")
    if not reply.data.content or not reply.data.content.strip():
        return dict(type="missing", reason="empty", seconds=seconds)
    return dict(
        type="result",
        model=MODEL,
        effort=EFFORT,
        prompt=prompt,
        response=reply.data.content,
        seconds=seconds,
        usage=dict(
            model=usage[0].model,
            input=sum(u.input_tokens for u in usage),
            output=sum(u.output_tokens for u in usage),
        ),
    )


async def run(out, max_calls):
    jobs = schedule()
    if out.exists():
        raise FileExistsError(out)
    if max_calls != len(jobs):
        raise ValueError("The retry requires an explicit ceiling of 52 calls")
    manifest = lock(jobs)
    async with agents.runtime() as (client, directory):
        models = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if EFFORT not in (models.get(MODEL) or []):
            raise RuntimeError("Grok 4.7 high is not available")
        versions = dict(
            sdk=version("microsoft-copilot-sdk"),
            cli=subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        )
        if versions != recorded_manifest(disclosure.OUT)["versions"]:
            raise ValueError("SDK or CLI differs from the parent disclosure experiment")
        out.mkdir(parents=True, exist_ok=False)
        path, journal = out / "manifest.json", out / "trials.jsonl"
        manifest.update(status="incomplete", versions=versions, started=agents.now())
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        queue = iter(jobs.items())
        done = missing = 0
        with journal.open("x") as stream:

            def write(key, **event):
                stream.write(json.dumps(dict(key=key, **event), separators=(",", ":")) + "\n")
                stream.flush()

            async def worker():
                nonlocal done, missing
                for key, job in queue:
                    write(key, type="start", started=agents.now())
                    async with await agents.sdk_session(
                        client, directory, model=MODEL, effort=EFFORT
                    ) as session:
                        end = await request(session, job["prompt"])
                        write(key, **end)
                    done += 1
                    missing += end["type"] == "missing"
                    if done == 1 or done % 4 == 0:
                        print(f"{done}/{len(jobs)} closed; {missing} unanswered", flush=True)

            print(
                f"{len(jobs)} isolated {MODEL} {EFFORT} requests; {TIMEOUT}s deadline", flush=True
            )
            async with asyncio.TaskGroup() as group:
                for _ in range(WORKERS):
                    group.create_task(worker())
        if done != len(jobs):
            raise ValueError("Incomplete Grok retry wave")
        manifest.update(
            status="closed_with_missing" if missing else "complete",
            unobserved=missing,
            replies=done - missing,
            finished=agents.now(),
            journal_sha256=digest(journal),
        )
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    read(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-calls", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "plan":
        print(MODEL, EFFORT, len(schedule()), "slots;", TIMEOUT, "seconds; no inference")
    elif args.mode == "verify":
        print(len(read(args.out or OUT)[1]), "verified retry slots")
    else:
        if not args.out:
            parser.error("Specify a new --out directory")
        asyncio.run(run(args.out, args.max_calls))
