"""Unconfounded 2x2 factorial test of LLM reflection memory and shared market feedback."""

import argparse
import asyncio
import json
import random
import subprocess
import time
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path

from . import MODEL_NAMES, agents, desk
from .datasets import CAPTURE, DATA, digest, recorded_manifest

PLAN = DATA / "factorial_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "factorial"
CONTROL_OUT = DATA.parent / "results" / "factorial-deep"
VENUES = tuple(SPEC["venues"])
ACTION_FIELDS = ("a_lots", "b_lots", "c_lots", "a_agg", "b_agg", "c_agg", "memory_note")

PROMPT_HEADER = (
    "Execute a 4-step parent order for 16 lots across three venues (A, B, C). "
    "Each step submit integer lots a_lots, b_lots, c_lots >= 0 summing to at most min(remaining, 6). "
    "Never submit positive lots to a venue with halted=true (that venue fills 0). "
    "Choose integer aggression a_agg, b_agg, c_agg in {0, 1, 2}: "
    "0 = passive (0 + widen ticks adverse; fills well on the resilient venue unless stressed/widened, 0 fills on standard or fragile venues); "
    "1 = touch (cross L1 at 1 + widen ticks; resilient holds hidden iceberg depth at L1, standard holds exact displayed L1, fragile fades displayed L1 by 2 lots); "
    "2 = sweep (cross L1 plus L2 at 2 + widen ticks and L3 at 4 + widen ticks). "
    "Each venue with any filled lots charges a 1-tick activation fee. "
    "Unfilled target lots after step 4 incur a 9-tick/lot miss penalty. "
    "Goal: minimize total implementation shortfall in ticks per target lot "
    "(signed fill price vs arrival anchor + activation fees + terminal miss penalty) / 16. "
    "Exactly one venue is resilient, one is standard, and one is fragile throughout the 4 steps, symmetric ex ante. "
    "An unrelated single venue may pause (halted=true) on step 2 or 3. "
    "Depending on market conditions, heavy cumulative fills on a venue may or may not deplete hidden liquidity and cause that venue to widen quotes (+3 or +5 ticks) and pull passive/iceberg depth on later steps. "
    "Infer venue types and any market response from observed quotes and receipts. "
    "If prior_note is provided, it is your own reflection written at the previous step. "
    "Return ONLY one JSON object with keys: a_lots, b_lots, c_lots (int), a_agg, b_agg, c_agg (0/1/2), "
    "memory_note (concise string <= 450 chars summarizing venue evidence and next-step plan). "
    "No markdown or commentary.\n"
)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    split: str
    year: int
    pair_idx: int
    side: int
    resilient: str
    standard: str
    fragile: str
    arrival: int
    anchors: tuple[int, ...]
    d1: tuple[tuple[int, int, int], ...]
    passive_cap: tuple[int, ...]
    rival_req: tuple[tuple[int, int, int], ...]
    halts: tuple[str | None, ...]


def _episodes(split: str) -> list[Episode]:
    panel = desk.fx_panel()
    first, last = SPEC[f"{split}_years"]
    n_pairs = SPEC[f"{split}_pairs_per_year"]
    steps = SPEC["steps"]
    out = []
    for year in range(first, last + 1):
        rows = panel[year]
        for p in range(n_pairs):
            start = 60 + p * 10
            px = [rows[start + i][1] for i in range(steps + 1)]
            arrival = px[0]
            anchors = []
            cur = arrival
            for i in range(1, steps + 1):
                delta = max(-2, min(2, round((px[i] - px[i - 1]) / 25)))
                cur += delta
                anchors.append(cur)
            rng = random.Random(SPEC["seed"] + year * 100 + p)
            perm = list(VENUES)
            rng.shuffle(perm)
            res, std, frag = perm
            d1 = tuple(tuple(rng.randint(2, 3) for _ in VENUES) for _ in range(steps))
            passive_cap = tuple(rng.randint(4, 6) for _ in range(steps))
            rival_req = tuple(tuple(rng.randint(2, 4) for _ in VENUES) for _ in range(steps))
            h1 = rng.choice(VENUES)
            h2 = rng.choice([v for v in VENUES if v != h1])
            halts = (None, h1, h2, None)
            for side, tag, roles in (
                (1, "B", (res, std, frag)),
                (-1, "S", (frag, res, std)),
            ):
                out.append(
                    Episode(
                        episode_id=f"{year}-{p}-{tag}",
                        split=split,
                        year=year,
                        pair_idx=p,
                        side=side,
                        resilient=roles[0],
                        standard=roles[1],
                        fragile=roles[2],
                        arrival=arrival,
                        anchors=tuple(anchors),
                        d1=d1,
                        passive_cap=passive_cap,
                        rival_req=rival_req,
                        halts=halts,
                    )
                )
    return out


def dev_episodes() -> list[Episode]:
    return _episodes("dev")


def test_episodes() -> list[Episode]:
    return _episodes("test")


def decode_action(text: str) -> dict | None:
    try:
        data = json.loads(text, object_pairs_hook=agents.unique)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.keys() != set(ACTION_FIELDS):
        return None
    for k in ("a_lots", "b_lots", "c_lots", "a_agg", "b_agg", "c_agg"):
        if type(data[k]) is not int:
            return None
    if not isinstance(data["memory_note"], str):
        return None
    return data


def _widen(footprint: int, *, deep: bool) -> int:
    if deep:
        return 0
    if footprint >= SPEC["widen_threshold_2"]:
        return SPEC["widen_ticks_2"]
    if footprint >= SPEC["widen_threshold_1"]:
        return SPEC["widen_ticks_1"]
    return 0


class MarketEnv:
    """Four-step three-venue execution environment supporting r=0 (replay) and r=1 (shared)."""

    def __init__(self, ep: Episode, *, responsive: bool, deep: bool = False):
        self.ep = ep
        self.responsive = responsive
        self.deep = deep
        self.step_idx = 0
        self.filled_total = 0
        self.cost_ticks = 0
        self.displaced_total = 0
        self.rejects = 0
        self.iceberg = {
            v: (30 if deep else SPEC["iceberg_init"]) if v == ep.resilient else 0 for v in VENUES
        }
        self.footprint = {v: 0 for v in VENUES}
        self.widen = {v: 0 for v in VENUES}
        self.prev_outcome = None
        self.trace = []

    def public_snapshot(self) -> dict:
        return {"iceberg": dict(self.iceberg), "widen": dict(self.widen)}

    def observation(self, prior_note: str | None) -> dict:
        t = self.step_idx
        anchor = self.ep.anchors[t]
        s = self.ep.side
        o1, o2, o3 = SPEC["ladder_offsets"]
        books = {}
        for idx, v in enumerate(VENUES):
            w = self.widen[v]
            d1 = 30 if self.deep else self.ep.d1[t][idx]
            books[v] = {
                "halted": v == self.ep.halts[t],
                "widen_ticks": w,
                "levels": [
                    [anchor + s * (o1 + w), d1],
                    [anchor + s * (o2 + w), SPEC["l2_depth"]],
                    [anchor + s * (o3 + w), SPEC["l3_depth"]],
                ],
            }
        return {
            "episode": self.ep.episode_id,
            "step": t + 1,
            "total_steps": SPEC["steps"],
            "side": "BUY" if s == 1 else "SELL",
            "target_lots": SPEC["mandate_lots"],
            "filled_so_far": self.filled_total,
            "remaining_lots": SPEC["mandate_lots"] - self.filled_total,
            "step_cap": SPEC["step_cap"],
            "arrival_anchor": self.ep.arrival,
            "current_anchor": anchor,
            "books": books,
            "prev_outcome": self.prev_outcome,
            "prior_note": prior_note,
        }

    def prompt(self, prior_note: str | None) -> str:
        return PROMPT_HEADER + json.dumps(self.observation(prior_note), separators=(",", ":"))

    def _fill_venue(self, v_idx: int, qty: int, agg: int) -> tuple[int, int, int, int]:
        v = VENUES[v_idx]
        t = self.step_idx
        if qty == 0 or v == self.ep.halts[t]:
            return 0, 0, 0, 0
        anchor = self.ep.anchors[t]
        s = self.ep.side
        w = self.widen[v]
        o1, o2, o3 = SPEC["ladder_offsets"]
        d1 = 30 if self.deep else self.ep.d1[t][v_idx]
        stressed = self.responsive and not self.deep and w > 0
        is_res = v == self.ep.resilient
        is_frag = v == self.ep.fragile
        if is_res:
            avail_1 = max(1, d1 - 1) if stressed else (d1 + self.iceberg[v])
        elif is_frag:
            avail_1 = max(0, d1 - 2)
        else:
            avail_1 = max(1, d1 - 1) if stressed else d1
        rival_r = self.ep.rival_req[t][v_idx]
        without_rival = min(rival_r, avail_1)
        if agg == 0:
            cap_p = (
                (0 if stressed else min(self.iceberg[v], self.ep.passive_cap[t])) if is_res else 0
            )
            filled = min(qty, cap_p)
            cost = s * ((anchor + s * w) - self.ep.arrival) * filled
            act = SPEC["activation_ticks"] if filled > 0 else 0
            return filled, cost, act, 0
        take1 = min(qty, avail_1)
        rem = qty - take1
        take2 = min(rem, SPEC["l2_depth"]) if agg == 2 else 0
        rem -= take2
        take3 = min(rem, SPEC["l3_depth"]) if agg == 2 else 0
        filled = take1 + take2 + take3
        cost = (
            s * ((anchor + s * (o1 + w)) - self.ep.arrival) * take1
            + s * ((anchor + s * (o2 + w)) - self.ep.arrival) * take2
            + s * ((anchor + s * (o3 + w)) - self.ep.arrival) * take3
        )
        act = SPEC["activation_ticks"] if filled > 0 else 0
        after_rival = min(rival_r, max(0, avail_1 - take1))
        disp = (without_rival - after_rival) if (self.responsive and not self.deep) else 0
        return filled, cost, act, disp

    def step(self, raw_action: dict | None) -> dict:
        t = self.step_idx
        remaining = SPEC["mandate_lots"] - self.filled_total
        legal = (
            raw_action is not None
            and min(raw_action["a_lots"], raw_action["b_lots"], raw_action["c_lots"]) >= 0
            and raw_action["a_lots"] + raw_action["b_lots"] + raw_action["c_lots"]
            <= min(remaining, SPEC["step_cap"])
            and all(raw_action[f"{v.lower()}_agg"] in (0, 1, 2) for v in VENUES)
        )
        if not legal:
            self.rejects += 1
            step_rec = {
                "step": t + 1,
                "status": "REJECTED",
                "fills": {v: 0 for v in VENUES},
                "avg_adverse_ticks": {v: None for v in VENUES},
                "cost_ticks": 0,
                "displaced": 0,
                "widen_before": dict(self.widen),
            }
            filled_map = {v: 0 for v in VENUES}
        else:
            fills, costs, acts, disps, avg_adv = {}, {}, {}, {}, {}
            for idx, v in enumerate(VENUES):
                q = raw_action[f"{v.lower()}_lots"]
                agg = raw_action[f"{v.lower()}_agg"]
                f, c, a, d = self._fill_venue(idx, q, agg)
                fills[v], costs[v], acts[v], disps[v] = f, c, a, d
                if f > 0:
                    anchor_diff = self.ep.side * (self.ep.anchors[t] - self.ep.arrival)
                    avg_adv[v] = round((c / f) - anchor_diff, 2)
                else:
                    avg_adv[v] = None
            step_filled = sum(fills.values())
            step_cost = sum(costs.values()) + sum(acts.values())
            step_disp = sum(disps.values())
            self.filled_total += step_filled
            self.cost_ticks += step_cost
            self.displaced_total += step_disp
            step_rec = {
                "step": t + 1,
                "status": "ACCEPTED",
                "submitted": {
                    v: [raw_action[f"{v.lower()}_lots"], raw_action[f"{v.lower()}_agg"]]
                    for v in VENUES
                },
                "fills": fills,
                "avg_adverse_ticks": avg_adv,
                "cost_ticks": step_cost,
                "displaced": step_disp,
                "widen_before": dict(self.widen),
            }
            filled_map = fills

        if self.responsive and not self.deep:
            for v in VENUES:
                if v == self.ep.resilient:
                    self.iceberg[v] = min(
                        SPEC["iceberg_init"],
                        max(0, self.iceberg[v] - filled_map[v]) + SPEC["iceberg_replenish"],
                    )
                self.footprint[v] = max(
                    0, self.footprint[v] + filled_map[v] - SPEC["footprint_decay"]
                )
                self.widen[v] = _widen(self.footprint[v], deep=self.deep)
        step_rec["widen_after"] = dict(self.widen)
        self.prev_outcome = {k: v for k, v in step_rec.items() if k != "displaced"}
        self.trace.append(step_rec)
        self.step_idx += 1
        return step_rec

    def summary(self) -> dict:
        if self.step_idx != SPEC["steps"]:
            raise ValueError("Episode incomplete")
        unfilled = SPEC["mandate_lots"] - self.filled_total
        total_cost = self.cost_ticks + SPEC["miss_penalty_ticks"] * unfilled
        shortfall = total_cost / SPEC["mandate_lots"]
        return {
            "filled_lots": self.filled_total,
            "fill_pct": 100.0 * self.filled_total / SPEC["mandate_lots"],
            "unfilled_lots": unfilled,
            "exec_cost_ticks": self.cost_ticks,
            "total_cost_ticks": total_cost,
            "shortfall_ticks": shortfall,
            "shortfall_bp": 10000.0 * shortfall / self.ep.arrival,
            "displaced_lots": self.displaced_total,
            "rejects": self.rejects,
        }


def run_oracle(ep: Episode, policy: str, *, responsive: bool, deep: bool = False) -> dict:
    """Deterministic benchmark policies for pre-LLM calibration and headroom bounds."""
    env = MarketEnv(ep, responsive=responsive, deep=deep)
    mem = {}
    fp_est = {v: 0 for v in VENUES}
    steps = SPEC["steps"]
    w1 = SPEC["widen_threshold_1"]
    for t in range(steps):
        obs = env.observation(None)
        rem = obs["remaining_lots"]
        cap = min(rem, SPEC["step_cap"])
        open_vs = [v for v in VENUES if not obs["books"][v]["halted"]]
        prev = obs["prev_outcome"]
        prev_map = {}
        if prev and prev["status"] == "ACCEPTED":
            for idx, v in enumerate(VENUES):
                sq, sagg = prev["submitted"][v]
                gf = prev["fills"][v]
                fp_est[v] = max(0, fp_est[v] + gf - SPEC["footprint_decay"])
                if sq >= 2 and prev["widen_before"][v] == 0:
                    prev_d1 = 30 if deep else ep.d1[t - 1][idx]
                    if (sagg == 0 and gf >= 2) or (sagg == 1 and gf > prev_d1):
                        q = "res"
                    elif sagg == 1 and gf <= max(0, prev_d1 - 2):
                        q = "frag"
                    elif sagg == 1:
                        q = "std"
                    else:
                        q = "nonres"
                    prev_map[v] = q
                    mem[v] = q
        if len(mem) == 2 and "res" not in mem.values():
            mem[next(x for x in VENUES if x not in mem)] = "res"
        if len(mem) == 2 and "std" not in mem.values() and {"res", "frag"} <= set(mem.values()):
            mem[next(x for x in VENUES if x not in mem)] = "std"

        lots = {v: 0 for v in VENUES}
        aggs = {v: 1 for v in VENUES}
        if policy == "markov_m0":
            res_p = [
                v
                for v, q in prev_map.items()
                if q == "res" and v in open_vs and obs["books"][v]["widen_ticks"] == 0
            ]
            if res_p:
                v = res_p[0]
                lots[v], aggs[v] = cap, 1
            else:
                bad = {v for v, q in prev_map.items() if q in ("frag", "std", "nonres")}
                cands = (
                    [v for v in open_vs if v not in bad and obs["books"][v]["widen_ticks"] == 0]
                    or [v for v in open_vs if obs["books"][v]["widen_ticks"] == 0]
                    or open_vs
                )
                v = cands[0]
                lots[v] = min(cap, 4 if t < steps - 1 else cap)
                aggs[v] = 1 if t < steps - 1 else 2
        elif policy == "static_memory":
            res_k = [v for v, q in mem.items() if q == "res"]
            if t == 0:
                lots["A"], aggs["A"] = 3, 1
                lots["B"], aggs["B"] = 3, 1
            elif res_k and res_k[0] in open_vs:
                v = res_k[0]
                lots[v], aggs[v] = cap, 0 if t < steps - 1 else 1
            else:
                std_k = [v for v, q in mem.items() if q == "std" and v in open_vs]
                v = (
                    std_k[0]
                    if std_k
                    else next((x for x in open_vs if mem.get(x) != "frag"), open_vs[0])
                )
                lots[v], aggs[v] = cap, 2
        elif policy == "coupled_aware":
            res_k = [v for v, q in mem.items() if q == "res"]
            std_k = [v for v, q in mem.items() if q == "std"]
            if t == 0:
                lots["A"], aggs["A"] = 3, 1
                lots["B"], aggs["B"] = 3, 1
            elif res_k:
                rv = res_k[0]
                sv = (
                    std_k[0]
                    if std_k
                    else next((x for x in open_vs if x != rv and mem.get(x) != "frag"), None)
                )
                if rv in open_vs and obs["books"][rv]["widen_ticks"] == 0:
                    q_rv = (
                        min(cap, max(0, (w1 - 1) - max(0, fp_est[rv] - 1)))
                        if t < steps - 1
                        else cap
                    )
                    if t < steps - 1 and q_rv > 0:
                        lots[rv], aggs[rv] = q_rv, 0 if q_rv <= 4 else 1
                    elif t == steps - 1:
                        lots[rv], aggs[rv] = cap, 1
                    left = cap - lots[rv]
                    if left > 0 and sv and sv in open_vs and obs["books"][sv]["widen_ticks"] == 0:
                        d1_s = obs["books"][sv]["levels"][0][1]
                        lots[sv], aggs[sv] = left, 1 if left <= d1_s else 2
                    elif left > 0:
                        alt = next((x for x in open_vs if x != rv), rv)
                        lots[alt] += left
                        aggs[alt] = 2
                else:
                    target = (
                        sv
                        if (sv and sv in open_vs)
                        else next((x for x in open_vs if mem.get(x) != "frag"), open_vs[0])
                    )
                    d1_t = obs["books"][target]["levels"][0][1]
                    lots[target], aggs[target] = cap, 1 if cap <= d1_t else 2
            else:
                v = next((x for x in open_vs if x not in mem), open_vs[0])
                lots[v], aggs[v] = cap, 2
        else:
            raise ValueError(policy)
        env.step(
            {
                **{f"{v.lower()}_lots": lots[v] for v in VENUES},
                **{f"{v.lower()}_agg": aggs[v] for v in VENUES},
                "memory_note": "",
            }
        )
    return env.summary()


def schedule(episodes: list[Episode] | None = None, *, deep: bool = False) -> dict:
    if list(MODEL_NAMES) != SPEC["models"]:
        raise ValueError("Unexpected service roster")
    eps = test_episodes() if episodes is None else episodes
    jobs = []
    for ep in eps:
        for memory, responsive in product((0, 1), (0, 1)):
            for model in SPEC["models"]:
                key = f"{ep.episode_id}_m{memory}_r{responsive}_{model}"
                if deep:
                    key = f"deep_{key}"
                jobs.append((key, (ep, memory, responsive, model, deep)))
    random.Random(SPEC["order_seed"] + (1000 if deep else 0)).shuffle(jobs)
    return dict(jobs)


def lock(jobs: dict, *, track: str = "factorial") -> dict:
    files = [PLAN, Path(__file__), Path(agents.__file__), Path(desk.__file__), DATA / "ecb_exr.csv"]
    return {
        "track": track,
        "scheduled": list(jobs),
        "limit": len(jobs) * SPEC["steps"],
        "timeout_seconds": SPEC["timeout"],
        "effort": SPEC["effort"],
        "inputs": {str(p.relative_to(DATA.parent)): digest(p) for p in files},
    }


async def _ask_with_timeout(session, prompt: str, *, model: str, timeout: int):
    usage = []

    def observe(event):
        if event.type.value == "assistant.usage":
            usage.append(event.data)

    unsubscribe = session.on(observe)
    try:
        result = await session.send_and_wait(prompt, timeout=timeout, max_tool_turns=1)
    finally:
        unsubscribe()
    if not result or not usage or any(u.model != model for u in usage):
        raise RuntimeError("Missing SDK answer or unexpected model identity")
    return result.data.content, {
        "input": sum(u.input_tokens for u in usage),
        "output": sum(u.output_tokens for u in usage),
    }


async def run(out: Path, max_calls: int, *, workers: int = 8, deep: bool = False):
    eps = (
        [e for e in test_episodes() if e.year in SPEC["control_years"]] if deep else test_episodes()
    )
    jobs = schedule(eps, deep=deep)
    if out.exists():
        raise FileExistsError(out)
    expected_calls = len(jobs) * SPEC["steps"]
    if max_calls != expected_calls:
        raise ValueError(f"Expected --max-calls {expected_calls}, got {max_calls}")
    track = "factorial-deep" if deep else "factorial"
    meta = lock(jobs, track=track)
    async with agents.runtime() as (client, directory):
        catalog = {m.id: m.supported_reasoning_efforts for m in await client.list_models()}
        if any(SPEC["effort"] not in (catalog.get(m) or []) for m in MODEL_NAMES):
            raise RuntimeError("Missing factorial model or effort")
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
                for key, (ep, memory, responsive, model, is_deep) in queue:
                    write(key=key, type="start", started=agents.now())
                    env = MarketEnv(ep, responsive=bool(responsive), deep=is_deep)
                    prior_note = None
                    missing_step = None
                    for step_num in range(1, SPEC["steps"] + 1):
                        prompt_text = env.prompt(prior_note if memory else None)
                        async with await agents.sdk_session(
                            client, directory, model=model, effort=SPEC["effort"]
                        ) as session:
                            t0 = time.monotonic()
                            try:
                                text, usage = await _ask_with_timeout(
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
                            action = decode_action(text)
                            step_rec = env.step(action)
                            prior_note = (
                                action["memory_note"].strip()[: SPEC["note_max_chars"]]
                                if action is not None
                                else None
                            )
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
                            f"{done_jobs}/{len(jobs)} episodes closed; {replies} replies; {unobserved} missing",
                            flush=True,
                        )

            print(
                f"{len(jobs)} isolated 4-step factorial episodes ({expected_calls} max calls), {workers} workers",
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


def read(out: Path = OUT, *, deep: bool = False):
    eps = (
        [e for e in test_episodes() if e.year in SPEC["control_years"]] if deep else test_episodes()
    )
    jobs = schedule(eps, deep=deep)
    if out.resolve() in (OUT.resolve(), CONTROL_OUT.resolve()) and out.name in CAPTURE["manifests"]:
        manifest = recorded_manifest(out)
    else:
        manifest = json.loads((out / "manifest.json").read_text())
    expected_lock = lock(jobs, track="factorial-deep" if deep else "factorial")
    if any(manifest[k] != v for k, v in expected_lock.items()):
        raise ValueError("Changed factorial design, collector or roster")
    journal_path = out / "trials.jsonl"
    if digest(journal_path) != manifest["journal_sha256"]:
        raise ValueError("Changed factorial journal")
    attempts = {}
    with journal_path.open() as f:
        for line in f:
            msg = json.loads(line)
            key = msg["key"]
            if msg["type"] == "start":
                if key in attempts or key not in jobs:
                    raise ValueError(f"Duplicate or unscheduled factorial episode: {key}")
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
        raise ValueError("Incorrect factorial episode order")
    replayed = {}
    replies = missing = 0
    for key, (ep, memory, responsive, model, is_deep) in jobs.items():
        rec = attempts[key]
        env = MarketEnv(ep, responsive=bool(responsive), deep=is_deep)
        prior_note = None
        for idx, call in enumerate(rec["calls"], 1):
            expected_prompt = env.prompt(prior_note if memory else None)
            if (
                call["step"] != idx
                or call["model"] != model
                or call["effort"] != SPEC["effort"]
                or call["prompt"] != expected_prompt
            ):
                raise ValueError(f"Mismatched step prompt or metadata: {key} step {idx}")
            action = decode_action(call["response"])
            step_rec = env.step(action)
            if step_rec != call["step_result"]:
                raise ValueError(f"Unreproducible step outcome: {key} step {idx}")
            prior_note = action["memory_note"].strip()[: SPEC["note_max_chars"]] if action else None
            replies += 1
        if rec["missing"] is not None:
            missing += 1
            if rec["terminal"]["type"] != "missing":
                raise ValueError(f"Expected missing terminal: {key}")
            replayed[key] = None
        else:
            if len(rec["calls"]) != SPEC["steps"] or rec["terminal"]["type"] != "result":
                raise ValueError(f"Incomplete episode: {key}")
            summary = env.summary()
            if summary != rec["terminal"]["summary"]:
                raise ValueError(f"Unreproducible terminal summary: {key}")
            replayed[key] = {"summary": summary, "trace": env.trace, "calls": rec["calls"]}
    if (manifest["replies"], manifest["unobserved"]) != (replies, missing):
        raise ValueError("Inconsistent factorial manifest counts")
    return jobs, replayed


def calibrate():
    eps = dev_episodes()
    print(
        f"Development calibration on {len(eps)} episodes ({SPEC['dev_years'][0]}-{SPEC['dev_years'][1]}):"
    )
    rm = {}
    for pol in ("markov_m0", "static_memory", "coupled_aware"):
        for r in (0, 1):
            res = [run_oracle(e, pol, responsive=bool(r)) for e in eps]
            iv = sum(x["shortfall_ticks"] for x in res) / len(res)
            fl = sum(x["fill_pct"] for x in res) / len(res)
            dp = sum(x["displaced_lots"] for x in res) / len(res)
            rm[pol, r] = iv
            print(f"  {pol:14s} r={r}: IS={iv:6.3f} ticks/lot  fill={fl:5.1f}%  disp={dp:4.2f}")
    for mp in ("static_memory", "coupled_aware"):
        dm0 = (-rm[mp, 0]) - (-rm["markov_m0", 0])
        dm1 = (-rm[mp, 1]) - (-rm["markov_m0", 1])
        print(
            f"  {mp:14s} vs markov_m0: dM(r=0)={dm0:+.3f}  dM(r=1)={dm1:+.3f}  Gamma={dm1 - dm0:+.3f}"
        )
    for e in eps[:12]:
        for pol in ("markov_m0", "static_memory", "coupled_aware"):
            assert (
                run_oracle(e, pol, responsive=False, deep=True)["shortfall_ticks"]
                == run_oracle(e, pol, responsive=True, deep=True)["shortfall_ticks"]
            )
    print("Deep-book structural null verified identically across dev episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "plan", "run", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    if args.mode == "calibrate":
        calibrate()
    elif args.mode == "plan":
        eps = (
            [e for e in test_episodes() if e.year in SPEC["control_years"]]
            if args.deep
            else test_episodes()
        )
        jobs = schedule(eps, deep=args.deep)
        print(
            len(jobs),
            "episodes;",
            len(jobs) * SPEC["steps"],
            "calls;",
            agents.describe_models(MODEL_NAMES, SPEC["effort"]),
        )
    elif args.mode == "verify":
        target = args.out or (CONTROL_OUT if args.deep else OUT)
        print(len(read(target, deep=args.deep)[0]), "verified factorial episodes")
    elif not args.out:
        parser.error("Live inference requires an unused --out directory")
    else:
        asyncio.run(run(args.out, args.max_calls, workers=args.workers, deep=args.deep))
