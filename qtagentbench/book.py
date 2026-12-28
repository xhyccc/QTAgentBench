"""Pegged price-time queues and a matched no-order counterfactual, entirely local."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .analysis import save
from .datasets import DATA, digest
from .desk import fx_panel
from .metrics import interval

PLAN = DATA / "book_design.json"
SPEC = json.loads(PLAN.read_text())
OUT = DATA.parent / "results" / "book"


@dataclass
class Order:
    owner: str
    price: int
    lots: int
    expiry: int


class Book:
    """Limits are signed tick offsets to a common moving reference, not historical quotes."""

    def __init__(self):
        self.bids = []
        self.asks = []
        self.posted = self.cancelled = self.matched = 0

    def expire(self, tick):
        for queue in (self.bids, self.asks):
            self.cancelled += sum(o.lots for o in queue if o.expiry <= tick)
            queue[:] = [o for o in queue if o.expiry > tick]

    def submit(self, side, qty, limit, *, owner="", expiry=0, shadow=False):
        """Match through the limit. Unfilled IOC quantity expires; a preview leaves queues intact."""
        if side not in (-1, 1) or type(qty) is not int or qty < 0 or type(limit) is not int:
            raise ValueError("Invalid order")
        if expiry < 0 or (expiry and (not owner or shadow)):
            raise ValueError("Resting orders require a named provider and a live queue")
        other, own = (self.asks, self.bids) if side == 1 else (self.bids, self.asks)
        trades = []
        for resting in other:
            if qty == 0 or side * (resting.price - limit) > 0:
                break
            size = min(qty, resting.lots)
            trades.append((resting.owner, resting.price, size))
            qty -= size
            if not shadow:
                resting.lots -= size
                self.matched += size
        if not shadow:
            other[:] = [o for o in other if o.lots]
            if expiry and qty:
                own.append(Order(owner, limit, qty, expiry))
                own.sort(key=lambda o: -side * o.price)  # Stable ties preserve arrival order.
                self.posted += qty
        return trades

    def quotes(self):
        if not self.bids or not self.asks or self.bids[0].price >= self.asks[0].price:
            raise ValueError("Empty or crossed reference market")
        return self.bids[0].price, self.asks[0].price

    def check(self):
        resting = sum(o.lots for o in self.bids + self.asks)
        if self.posted != self.cancelled + self.matched + resting:
            raise ValueError("Resting lots not conserved")


def windows():
    first, last = SPEC["years"]
    panel = fx_panel()
    width = SPEC["fixings"]
    for year in range(first, last + 1):
        for block in range(SPEC["windows_per_year"]):
            rows = panel[year][block * width : (block + 1) * width]
            if len(rows) != width:
                raise ValueError("Short reference window")
            yield year, block, rows


def innovations(year, block, rows):
    rng = random.Random(SPEC["seed"] + year * 100 + block)
    for prior, now in zip(rows, rows[1:-1]):
        trend = (now[1] > prior[1]) - (now[1] < prior[1])
        taker = 1 if rng.random() < 0.5 + 0.15 * trend else -1
        yield (
            rng.randint(1, 3),
            rng.randint(1, 3),
            taker,
            rng.randint(1, 4),
            rng.randint(1, 3),
            rng.randint(1, 3),
            rng.randint(1, 4),
        )


def instruction(policy, side, tick, quotes, short):
    if policy == "none":
        return 0, 0
    if policy == "schedule":
        return 2, 2 * side
    if policy == "burst":
        return (0 if tick % 2 else 4), 2 * side
    if policy not in ("touch", "memory"):
        raise ValueError(policy)
    cross = int(policy == "memory" and short)
    touch = quotes[1] if side == 1 else quotes[0]
    return 2, side * (min(3, side * touch) + cross)


def execution(trades):
    return sum(q for _, _, q in trades), sum(q * p for _, p, q in trades)


def simulate(rows, shocks, side, policy, world, shadow=None, *, deep=False):
    if world not in SPEC["worlds"] or (world == "shadow") != (shadow is None):
        raise ValueError("Missing or unexpected no-order reference")
    if len(rows) != SPEC["fixings"] or len(shocks) != len(rows) - 2:
        raise ValueError("Each decision needs one previous mark and one terminal mark")
    book = Book()
    for direction in (-1, 1):
        book.submit(direction, 1000, -direction * (1 if deep else 9), owner="reserve", expiry=len(rows))
    trace = []
    short = False
    for t, (bid, ask, taker, flow, mb, ma, life) in enumerate(shocks):
        book.expire(t)
        book.submit(1, bid, -1, owner=f"L{t}", expiry=t + life)
        book.submit(-1, ask, 1, owner=f"R{t}", expiry=t + life)
        before = book.quotes()
        if world in ("fixed", "response"):
            qty, limit = shadow[t]["order"]
        else:
            qty, limit = instruction(policy, side, t, before, short)
        # Hold the complete public history fixed and omit only this slice. Never show this to the policy.
        rival_without = execution(book.submit(taker, flow, 6 * taker, shadow=True))
        trades = book.submit(side, qty, limit, shadow=world == "shadow")
        filled, paid = execution(trades)
        short = filled < qty
        after = book.quotes()
        rival = execution(book.submit(taker, flow, 6 * taker))
        if (world == "shadow" or filled == 0) and rival != rival_without:
            raise ValueError("An uncommitted order changed the next transaction")
        if world == "fixed":
            center = shadow[t]["center"]
        else:
            mid = sum(book.quotes()) / 2
            center = max(-2, min(2, int(mid)))
        book.submit(1, mb, center - 1, owner=f"B{t}", expiry=t + 3)
        book.submit(-1, ma, center + 1, owner=f"A{t}", expiry=t + 3)
        book.check()
        trace.append(
            dict(
                order=(qty, limit),
                before=before,
                after=after,
                filled=filled,
                paid=paid,
                rival=rival,
                rival_without=rival_without,
                center=center,
                close=book.quotes(),
                trades=trades,
            )
        )
    if policy != "none" and sum(r["order"][0] for r in trace) != SPEC["parent_lots"]:
        raise ValueError("Submitted quantities must sum to the same mandate")
    return trace


def shortfall(rows, side, trace, *, mark_terminal=True):
    arrival = rows[1][1]
    target = SPEC["parent_lots"]
    cost = filled = 0
    for (_, px), event in zip(rows[1:-1], trace, strict=True):
        qty, limit = event["order"]
        got, paid = execution(event["trades"])
        if (got, paid) != (event["filled"], event["paid"]) or not 0 <= got <= qty:
            raise ValueError("Fill ledger does not reconcile")
        if any(side * (p - limit) > 0 or q <= 0 for _, p, q in event["trades"]):
            raise ValueError("Trade outside limit or nonpositive fill")
        cost += side * ((px - arrival) * got + paid) + SPEC["fee_ticks"] * got
        filled += got
    if mark_terminal:
        cost += side * (rows[-1][1] - arrival) * (target - filled)
    return 10000 * cost / (arrival * target)


def paired_window(year, block, rows, side):
    shocks = list(innovations(year, block, rows))
    baseline = simulate(rows, shocks, side, "none", "shadow")
    if baseline != simulate(rows, shocks, side, "none", "coupled", baseline):
        raise ValueError("No-order placebo failed")
    deep = simulate(rows, shocks, side, "memory", "shadow", deep=True)
    if deep != simulate(rows, shocks, side, "memory", "coupled", deep, deep=True):
        raise ValueError("Deep-queue placebo failed")
    for policy in SPEC["policies"]:
        ref = simulate(rows, shocks, side, policy, "shadow")
        if any(
            (a["close"], a["rival"]) != (b["close"], b["rival"])
            for a, b in zip(ref, baseline, strict=True)
        ):
            raise ValueError("Shadow orders contaminated public quotes")
        worlds = {"shadow": ref}
        for world in SPEC["worlds"][1:]:
            worlds[world] = simulate(rows, shocks, side, policy, world, ref)
        if len({path[0]["order"] for path in worlds.values()}) != 1:
            raise ValueError("Unmatched initial order")
        values = {name: shortfall(rows, side, path) for name, path in worlds.items()}
        live = worlds["coupled"]

        def fill_pct(trace):
            return 100 * sum(e["filled"] for e in trace) / SPEC["parent_lots"]

        record = dict(
            year=year,
            block=block,
            start=rows[0][0],
            end=rows[-1][0],
            side=side,
            policy=policy,
            **values,
            delta=values["coupled"] - values["shadow"],
            mechanical=values["fixed"] - values["shadow"],
            response_change=values["response"] - values["fixed"],
            policy_change=values["coupled"] - values["response"],
            arrival_delta=shortfall(rows, side, live, mark_terminal=False)
            - shortfall(rows, side, ref, mark_terminal=False),
            shadow_fill=fill_pct(ref),
            coupled_fill=fill_pct(live),
            immediate_ticks=mean(side * (sum(e["after"]) - sum(e["before"])) / 2 for e in live),
            rival_changed=100 * mean(x["rival"] != y["rival"] for x, y in zip(ref, live, strict=True)),
            slice_changed=100 * mean(x["rival"] != x["rival_without"] for x in live),
            mid_changed=100
            * mean(sum(x["close"]) != sum(y["close"]) for x, y in zip(ref, live, strict=True)),
        )
        yield record, worlds


def estimate(records, field):
    annual = defaultdict(list)
    for row in records:
        annual[row["year"]].append(row[field])
    values = [mean(v) for v in annual.values()]
    low, high = interval(values)
    return tuple(round(x, 6) for x in (mean(values), low, high))


def analyze(out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    records, events, interactions = [], [], []
    for year, block, rows in windows():
        noise = list(innovations(year, block, rows))
        for side in (1, -1):
            effects = {}
            for record, worlds in paired_window(year, block, rows, side):
                records.append(record)
                effects[record["policy"]] = record["delta"]
                for t, (day, px) in enumerate(rows[1:-1]):
                    point = dict(
                        year=year,
                        block=block,
                        side=side,
                        policy=record["policy"],
                        tick=t,
                        date=day,
                        reference=px,
                        bid_lots=noise[t][0],
                        ask_lots=noise[t][1],
                        rival_order=noise[t][2] * noise[t][3],
                        maker_bid=noise[t][4],
                        maker_ask=noise[t][5],
                        lifetime=noise[t][6],
                        rival_without_slice=json.dumps(
                            worlds["coupled"][t]["rival_without"], separators=(",", ":")
                        ),
                    )
                    for world, trace in worlds.items():
                        event = trace[t]
                        for key in (
                            "order",
                            "before",
                            "after",
                            "filled",
                            "paid",
                            "rival",
                            "center",
                            "close",
                        ):
                            point[f"{world}_{key}"] = json.dumps(event[key], separators=(",", ":"))
                    events.append(point)
            interactions.append(
                dict(year=year, block=block, side=side, gamma=effects["touch"] - effects["memory"])
            )
    summary = []
    columns = (
        "shadow",
        "coupled",
        "delta",
        "mechanical",
        "response_change",
        "policy_change",
        "arrival_delta",
        "shadow_fill",
        "coupled_fill",
        "immediate_ticks",
        "rival_changed",
        "slice_changed",
        "mid_changed",
    )
    for policy in SPEC["policies"]:
        subset = [r for r in records if r["policy"] == policy]
        for field in columns:
            value, lo, hi = estimate(subset, field)
            summary.append(dict(policy=policy, metric=field, estimate=value, lo95=lo, hi95=hi))
    value, lo, hi = estimate(interactions, "gamma")
    summary.append(dict(policy="memory-touch", metric="gamma", estimate=value, lo95=lo, hi95=hi))
    table = []
    for policy in SPEC["policies"]:
        rec = {r["metric"]: r for r in summary if r["policy"] == policy}
        vals = {k: r["estimate"] for k, r in rec.items()}
        table.append(
            " & ".join(
                [
                    policy.title(),
                    f"{vals['shadow_fill']:.1f}",
                    f"{vals['coupled_fill']:.1f}",
                    f"{vals['slice_changed']:.1f}",
                    f"{vals['rival_changed']:.1f}",
                    f"{vals['immediate_ticks']:.2f}",
                    f"{vals['delta']:+.2f}",
                    f"[{rec['delta']['lo95']:+.2f}, {rec['delta']['hi95']:+.2f}]",
                    f"{vals['arrival_delta']:+.2f}",
                ]
            )
            + r" \\"
        )
    (out / "summary.tex").write_text("\n".join(table) + "\n")
    for key, rows in (
        ("paths", records),
        ("events", events),
        ("interaction", interactions),
        ("summary", summary),
    ):
        save(out / f"{key}.csv", rows)
    inputs = [
        PLAN,
        Path(__file__),
        DATA / "ecb_exr.csv",
        DATA / "ecb_source.json",
        *(DATA.parent / f"{module}.py" for module in ("desk", "metrics")),
    ]
    manifest = dict(
        windows=len(interactions) // 2,
        decisions=len(events),
        years=len({r["year"] for r in records}),
        inputs={p.name: digest(p) for p in inputs},
        outputs={p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in (".csv", ".tex")},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        manifest["windows"],
        "paired FX windows;",
        len(events),
        "policy-side decision points;",
        summary[-1],
    )


if __name__ == "__main__":
    analyze()
