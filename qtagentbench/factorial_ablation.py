"""Structured venue-ledger ablation arm (m=1_ledger) paired with the sealed 2x2 factorial."""

import argparse
import asyncio
import json
import random
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from . import MODEL_NAMES, agents, desk, factorial
from .datasets import CAPTURE, DATA, digest, recorded_manifest

PLAN = DATA / "factorial_ledger_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "factorial-ledger"

LEDGER_PROMPT_HEADER = factorial.PROMPT_HEADER.replace(
    "If prior_note is provided, it is your own reflection written at the previous step. ",
    "venue_ledger summarizes your own prior cumulative submitted lots, cumulative fills, "
    "steps hit, last aggression, current quote widening, and last fill ratio at each venue "
    "computed strictly from your observed receipts (prior_note is always null). ",
)
assert LEDGER_PROMPT_HEADER != factorial.PROMPT_HEADER


class LedgerEnv:
    """Wraps factorial.MarketEnv to supply a purely public-receipt venue_ledger (no hidden state)."""

    def __init__(self, ep: factorial.Episode, *, responsive: bool, deep: bool = False):
        self.env = factorial.MarketEnv(ep, responsive=responsive, deep=deep)

    def venue_ledger(self) -> dict[str, dict]:
        stats = {
            v: {
                "cum_submitted": 0,
                "cum_fills": 0,
                "steps_hit": 0,
                "last_agg": None,
                "last_widen": self.env.widen[v],
                "last_fill_ratio": None,
            }
            for v in factorial.VENUES
        }
        for rec in self.env.trace:
            if rec["status"] != "ACCEPTED":
                continue
            for v in factorial.VENUES:
                q, agg = rec["submitted"][v]
                f = rec["fills"][v]
                if q > 0:
                    stats[v]["cum_submitted"] += q
                    stats[v]["cum_fills"] += f
                    stats[v]["steps_hit"] += 1
                    stats[v]["last_agg"] = agg
                    stats[v]["last_fill_ratio"] = round(f / q, 2)
        return stats

    def observation(self) -> dict:
        obs = self.env.observation(None)
        obs["venue_ledger"] = self.venue_ledger()
        return obs

    def prompt(self) -> str:
        return LEDGER_PROMPT_HEADER + json.dumps(self.observation(), separators=(",", ":"))

    def step(self, raw_action: dict | None) -> dict:
        return self.env.step(raw_action)

    def summary(self) -> dict:
        return self.env.summary()


def schedule(episodes: list[factorial.Episode] | None = None) -> dict:
    if list(MODEL_NAMES) != SPEC["models"]:
        raise ValueError("Unexpected service roster")
    eps = factorial.test_episodes() if episodes is None else episodes
    jobs = []
    for ep in eps:
        for responsive in (0, 1):
            for model in SPEC["models"]:
                key = f"{ep.episode_id}_m1ledger_r{responsive}_{model}"
                jobs.append((key, (ep, responsive, model)))
    random.Random(SPEC["order_seed"]).shuffle(jobs)
    return dict(jobs)


def lock(jobs: dict) -> dict:
    files = [
        PLAN,
        factorial.PLAN,
        Path(__file__),
        Path(factorial.__file__),
        Path(agents.__file__),
        Path(desk.__file__),
        DATA / "ecb_exr.csv",
    ]
    return {
        "track": "factorial-ledger",
        "scheduled": list(jobs),
        "limit": len(jobs) * factorial.SPEC["steps"],
        "timeout_seconds": SPEC["timeout"],
        "effort": SPEC["effort"],
        "inputs": {str(p.relative_to(DATA.parent)): digest(p) for p in files},
    }


async def run(out: Path, max_calls: int, *, workers: int = 8):
    jobs = schedule()
    if out.exists():
        raise FileExistsError(out)
    expected_calls = len(jobs) * factorial.SPEC["steps"]
    if max_calls != expected_calls:
        raise ValueError(f"Expected --max-calls {expected_calls}, got {max_calls}")
    meta = lock(jobs)
    async with agents.runtime() as (client, directory):
        catalog = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(SPEC["effort"] not in (catalog.get(m) or []) for m in MODEL_NAMES):
            raise RuntimeError("Missing factorial-ledger model or effort")
        versions = {
            "sdk": version("microsoft-copilot-sdk"),
            "cli": subprocess.check_output(["copilot", "--version"], text=True).splitlines()[0],
        }
        out.mkdir(parents=True, exist_ok=False)
        manifest_path, journal_path = out / "manifest.json", out / "trials.jsonl"
        meta.update(versions=versions, started=agents.now(), workers=workers, status="incomplete")
        manifest_path.write_text(json.dumps(meta, indent=2) + "\n")
        queue = iter(jobs.items())
        done_jobs = replies = unobserved = 0
        with journal_path.open("x") as f:

            def write(**event):
                f.write(json.dumps(event, separators=(",", ":")) + "\n")
                f.flush()

            async def worker():
                nonlocal done_jobs, replies, unobserved
                for key, (ep, responsive, model) in queue:
                    write(key=key, type="start", started=agents.now())
                    env = LedgerEnv(ep, responsive=bool(responsive))
                    missing_step = None
                    for step_num in range(1, factorial.SPEC["steps"] + 1):
                        prompt_text = env.prompt()
                        async with await agents.sdk_session(
                            client, directory, model=model, effort=SPEC["effort"]
                        ) as session:
                            t0 = time.monotonic()
                            try:
                                text, usage = await factorial._ask_with_timeout(
                                    session, prompt_text, model=model, timeout=SPEC["timeout"]
                                )
                            except (TimeoutError, RuntimeError) as exc:
                                reason = "timeout" if isinstance(exc, TimeoutError) else "error"
                                write(
                                    key=key,
                                    type="step_missing",
                                    step=step_num,
                                    model=model,
                                    effort=SPEC["effort"],
                                    reason=reason,
                                    seconds=round(time.monotonic() - t0, 3),
                                    prompt=prompt_text,
                                )
                                unobserved += 1
                                missing_step = step_num
                                break
                            elapsed = round(time.monotonic() - t0, 3)
                            if not text or not text.strip():
                                write(
                                    key=key,
                                    type="step_missing",
                                    step=step_num,
                                    model=model,
                                    effort=SPEC["effort"],
                                    reason="empty",
                                    seconds=elapsed,
                                    prompt=prompt_text,
                                )
                                unobserved += 1
                                missing_step = step_num
                                break
                            replies += 1
                            action = factorial.decode_action(text)
                            step_rec = env.step(action)
                            write(
                                key=key,
                                type="reply",
                                step=step_num,
                                model=model,
                                effort=SPEC["effort"],
                                seconds=elapsed,
                                usage=usage,
                                prompt=prompt_text,
                                response=text,
                                step_result=step_rec,
                            )
                    if missing_step is not None:
                        write(key=key, type="missing", reason="timeout_or_empty", step=missing_step)
                    else:
                        write(key=key, type="result", summary=env.summary())
                    done_jobs += 1
                    if done_jobs % 32 == 0 or done_jobs == len(jobs):
                        print(
                            f"{done_jobs}/{len(jobs)} ledger episodes closed; {replies} replies; {unobserved} missing",
                            flush=True,
                        )

            print(
                f"{len(jobs)} isolated 4-step factorial-ledger episodes ({expected_calls} max calls), {workers} workers",
                flush=True,
            )
            async with asyncio.TaskGroup() as group:
                for _ in range(workers):
                    group.create_task(worker())
        meta.update(
            status="closed_with_missing" if unobserved else "complete",
            finished=agents.now(),
            replies=replies,
            unobserved=unobserved,
            episodes_closed=done_jobs,
            journal_sha256=digest(journal_path),
        )
        manifest_path.write_text(json.dumps(meta, indent=2) + "\n")


def read(out: Path = OUT):
    jobs = schedule()
    if out.resolve() == OUT.resolve() and out.name in CAPTURE["manifests"]:
        manifest = recorded_manifest(out)
    else:
        manifest = json.loads((out / "manifest.json").read_text())
    expected_lock = lock(jobs)
    if any(manifest[k] != v for k, v in expected_lock.items()):
        raise ValueError("Changed factorial-ledger design, collector or roster")
    journal_path = out / "trials.jsonl"
    if digest(journal_path) != manifest["journal_sha256"]:
        raise ValueError("Changed factorial-ledger journal")
    attempts = {}
    with journal_path.open() as f:
        for line in f:
            msg = json.loads(line)
            key = msg["key"]
            if msg["type"] == "start":
                if key in attempts or key not in jobs:
                    raise ValueError(f"Duplicate or unscheduled ledger episode: {key}")
                attempts[key] = {"calls": [], "missing": None, "terminal": None}
            elif msg["type"] == "reply":
                attempts[key]["calls"].append(msg)
            elif msg["type"] == "step_missing":
                attempts[key]["missing"] = msg
            elif msg["type"] in ("result", "missing"):
                attempts[key]["terminal"] = msg
            else:
                raise ValueError(f"Unknown event type: {msg['type']}")
    if list(attempts) != list(jobs):
        raise ValueError("Incorrect factorial-ledger episode order")
    replayed = {}
    replies = missing = 0
    for key, (ep, responsive, model) in jobs.items():
        rec = attempts[key]
        env = LedgerEnv(ep, responsive=bool(responsive))
        for idx, call in enumerate(rec["calls"], 1):
            expected_prompt = env.prompt()
            if (
                call["step"] != idx
                or call["model"] != model
                or call["effort"] != SPEC["effort"]
                or call["prompt"] != expected_prompt
            ):
                raise ValueError(f"Mismatched ledger prompt or metadata: {key} step {idx}")
            action = factorial.decode_action(call["response"])
            step_rec = env.step(action)
            if step_rec != call["step_result"]:
                raise ValueError(f"Unreproducible ledger step outcome: {key} step {idx}")
            replies += 1
        if rec["missing"] is not None:
            missing += 1
            if rec["terminal"]["type"] != "missing":
                raise ValueError(f"Expected missing terminal: {key}")
            replayed[key] = None
        else:
            if len(rec["calls"]) != factorial.SPEC["steps"] or rec["terminal"]["type"] != "result":
                raise ValueError(f"Incomplete ledger episode: {key}")
            summary = env.summary()
            if summary != rec["terminal"]["summary"]:
                raise ValueError(f"Unreproducible ledger terminal summary: {key}")
            replayed[key] = {"summary": summary, "trace": env.env.trace, "calls": rec["calls"]}
    if (manifest["replies"], manifest["unobserved"]) != (replies, missing):
        raise ValueError("Inconsistent factorial-ledger manifest counts")
    return jobs, replayed


def main():
    parser = argparse.ArgumentParser(description="Structured venue-ledger ablation arm (m=1_ledger)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("verify")
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--max-calls", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.cmd == "plan":
        jobs = schedule()
        print(
            f"factorial-ledger: {len(jobs)} episodes ({len(jobs) * factorial.SPEC['steps']} calls), "
            f"effort={SPEC['effort']}, timeout={SPEC['timeout']}s"
        )
    elif args.cmd == "verify":
        jobs, replayed = read()
        ok = sum(v is not None for v in replayed.values())
        print(f"{len(jobs)} verified factorial-ledger episodes ({ok} complete)")
    elif args.cmd == "run":
        asyncio.run(run(args.out, args.max_calls, workers=args.workers))


if __name__ == "__main__":
    main()
