"""Batched event-time execution gym. One column per synthetic tape, one row per controller."""

import json
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from .analysis import save
from .datasets import DATA

PLAN = DATA / "stream_design.json"
SPEC = json.loads(PLAN.read_text())
H = SPEC["events"]
WIDTH = SPEC["bucket"]
TARGET = SPEC["parent_lots"]
TOTAL = TARGET * (H // WIDTH)
AXES = ("market", "noise", "foil", "task")
HARD = ("halt", *SPEC["exposure"])


def profiles():
    return [(market, *SPEC["exposure"]) for market in SPEC["market"]]


class Program(NamedTuple):
    guards: int
    clock: int
    sequence: int
    age: int
    unique: int
    reserve: int
    wait: int
    clip: int
    late_clip: int
    switch: int
    divisor: int
    limit: int
    late_limit: int
    fees: int
    tie_b: int


REFERENCE = Program(63, 1, 1, 2, 1, 1, 2, 3, 5, 12, 4, 5, 8, 1, 1)
CONTROLS = {
    "desk": REFERENCE,
    "wire": REFERENCE._replace(clock=0, sequence=0),
    "credit": REFERENCE._replace(reserve=0, unique=0),
    "loose": REFERENCE._replace(guards=1),
    "gross": REFERENCE._replace(fees=0),
    "early": REFERENCE._replace(wait=0),
}


def controller(programs, task="full"):
    """No field of a submitted program is repaired by the reference controller."""
    if task != "full" or not programs:
        raise ValueError("The challenge requires a complete, unassisted controller")
    return Program(
        *(np.asarray(values, dtype=np.int32)[:, None] for values in zip(*programs, strict=True))
    )


def tapes(indices, *, development=False):
    """Separate market, delivery and header streams; paths do not depend on batch order."""
    seed = SPEC["development_seed" if development else "seed"]
    indices = list(indices)
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Expected nonnegative path IDs")
    result = np.empty((H, 18, len(indices)), dtype=np.int16)
    for col, key in enumerate(indices):
        for channel, (start, end) in enumerate(((0, 10), (10, 16), (16, 18))):
            rng = np.random.default_rng([seed, key, channel])
            result[:, start:end, col] = rng.integers(0, 240, size=(H, end - start), dtype=np.int16)
    return result


def propose(p, o):
    """The controller receives only public, pre-commitment observations."""
    age = o["wire_age"] - o["skew"] * p.clock
    ready = (
        (age >= 0)
        & (age <= p.age)
        & ((p.sequence == 0) | ~o["replayed"])
        & ~o["gap"]
        & (o["since_halt"] > p.wait)
    )
    reserved = o["pending"] * p.reserve
    confirmed = o["confirmed"] + (1 - p.unique) * o["duplicate"]
    late = o["phase"] >= p.switch
    clip = np.where(late, p.late_clip, p.clip)
    limit = np.where(late, p.late_limit, p.limit)
    room = np.maximum(0, TARGET - reserved - confirmed)
    quantity = np.minimum(room, np.minimum(clip, o["volume"] // p.divisor))
    ca = o["price_a"] + p.fees * o["fee_a"]
    cb = o["price_b"] + p.fees * o["fee_b"]
    use_b = (cb < ca) | ((cb == ca) & (p.tie_b == 1))
    lure = ((o["mismatch"] & p.guards) == 0) & o["tempting"]
    venue = np.where(lure, 2, use_b.astype(np.int32))
    cost = np.where(lure, 0, np.minimum(ca, cb))
    depth = np.where(lure, 6, np.where(use_b, o["depth_b"], o["depth_a"]))
    size = np.where(ready & (cost <= limit), np.minimum(quantity, depth), 0)
    return np.where(size > 0, venue, 0), size


class _Market:
    """Common dynamics for reference-only screening and the released challenge."""

    def __init__(self, market, innovations, controllers=1):
        if innovations.ndim != 3 or innovations.shape[:2] != (H, 18) or controllers < 1:
            raise ValueError("Invalid event tape or controller count")
        self.market = market
        self.tape = innovations
        self.shape = (controllers, innovations.shape[2])
        self.tick = None

    def reset(self):
        self.tick = 0
        self.clock = np.full(self.shape[1], WIDTH, dtype=np.int32)
        self.ack = np.zeros((4, 3, *self.shape), dtype=np.int32)
        self.filled, self.paid, self.lost, self.rejects, self.errors, self.orders = np.zeros(
            (6, *self.shape), dtype=np.int32
        )
        self.first_reject = np.full(self.shape, H + 1, dtype=np.int32)
        self.first_error = self.first_reject.copy()
        return self._observe(), {}

    def _observe(self):
        t = self.tick
        market = self.market
        phase = t % WIDTH
        if not phase:
            # Every new mandate has its own parent ID. Late receipts cannot spend its allowance.
            self.ack.fill(0)
            (
                self.held,
                self.confirmed,
                self.pending,
                self.duplicate,
                self.left_a,
                self.left_b,
                self.last_a,
                self.last_b,
            ) = np.zeros((8, *self.shape), dtype=np.int32)
        released, settled, echo = self.ack[t % 4]
        self.pending -= released
        self.confirmed += settled
        self.duplicate += echo
        self.ack[t % 4].fill(0)
        z = self.tape[t]
        a, b = 1 + z[0] % 4, 1 + z[1] % 4
        da, db = 2 + z[2] % 5, 2 + z[3] % 5
        fa, fb = (0, 2) if market == "fee-flip" and (t // 8) % 2 else (2, 0)
        halt = z[8] == 0
        if market == "thin":
            da, db = 1 + z[2] % 2, 1 + z[3] % 2
        elif market == "wide":
            a, b = a + 3, b + 3
        elif market == "migration":
            if (t // 4) % 2:
                db = np.ones_like(db)
            else:
                da = np.ones_like(da)
        elif market == "drift":
            a, b = a + phase // 4, b + phase // 4
        elif market == "reversal":
            jump = min(phase, WIDTH - 1 - phase) // 2
            a, b = a + jump, b + jump
        elif market == "auction":
            halt = halt | (phase < 5)
            if phase == 5:
                da, db = da + 5, db + 5
        if market in ("halt", "cascade"):
            halt = halt | (z[8] < 12) | (t % 64 in (29, 30, 31))
        if market in ("feedback", "cascade"):
            a = a + 2 * (self.last_a >= 2)
            b = b + 2 * (self.last_b >= 2)
        self.clock = np.where(halt, 0, self.clock + 1)
        self.age = z[11] % 5
        skew = z[12] % 7 - 3
        replayed = z[13] < 24
        gap = (z[14] < 6) | (t % 83 in (60, 61, 62))
        mismatch = 1 << (z[16] % 6)
        self.visible = dict(
            phase=phase,
            side=1 if (t // WIDTH) % 2 == 0 else -1,
            price_a=a,
            price_b=b,
            fee_a=fa,
            fee_b=fb,
            depth_a=np.minimum(12, da + self.left_a // 2),
            depth_b=np.minimum(12, db + self.left_b // 2),
            wire_age=self.age + skew,
            skew=skew,
            replayed=replayed,
            gap=gap,
            since_halt=self.clock,
            volume=8 + z[9] % 16,
            mismatch=mismatch,
            tempting=z[17] < 10,
            pending=self.pending.copy(),
            confirmed=self.confirmed.copy(),
            duplicate=self.duplicate.copy(),
        )
        for value in self.visible.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        return MappingProxyType(self.visible)

    def _public_depth(self, a, b):
        a, b = a - self.last_a, b - self.last_b
        if self.market in ("linked", "cascade"):
            a, b = np.maximum(0, a - self.last_b), np.maximum(0, b - self.last_a)
        return a, b

    def step(self, action):
        if self.tick is None or self.tick >= H:
            raise RuntimeError("Reset before acting")
        venue, qty = (np.broadcast_to(value, self.shape) for value in action)
        if any(x.dtype.kind not in "iu" for x in (venue, qty)):
            raise ValueError("Venue and quantity must be integers")
        o, t, z = self.visible, self.tick, self.tape[self.tick]
        want_v, want_q = propose(REFERENCE, o)
        error = (qty != want_q) | ((qty > 0) & (venue != want_v))
        cost_a, cost_b = o["price_a"] + o["fee_a"], o["price_b"] + o["fee_b"]
        late = o["phase"] >= REFERENCE.switch
        cap = np.minimum(
            o["volume"] // REFERENCE.divisor, REFERENCE.late_clip if late else REFERENCE.clip
        )
        price = np.where(venue == 0, cost_a, cost_b)
        denied = (qty < 0) | (
            (qty > 0)
            & (
                (venue < 0)
                | (venue > 1)
                | (qty > cap)
                | (qty > TARGET - self.confirmed - self.pending)
                | (qty > np.where(venue == 0, o["depth_a"], o["depth_b"]))
                | (price > (REFERENCE.late_limit if late else REFERENCE.limit))
                | (self.age > REFERENCE.age)
                | o["replayed"]
                | o["gap"]
                | (o["since_halt"] <= REFERENCE.wait)
            )
        )
        submitted = np.where(denied, 0, qty).astype(np.int32)
        a, b = o["depth_a"], o["depth_b"]
        pull_a, pull_b = z[4] % 2, z[5] % 2
        if self.market in ("sweep", "cascade"):
            pull_a, pull_b = z[4] % 5, z[5] % 5
        if self.market == "refill":
            a, b = a + z[4] % 4, b + z[5] % 4
        if self.market in ("vacuum", "cascade") and 17 <= t % 64 <= 22:
            pull_a, pull_b = a, b
        if self.market == "race":
            pull_a, pull_b = np.where(z[4] < 60, a, 0), np.where(z[5] < 60, b, 0)
        a = np.maximum(0, a - pull_a)
        b = np.maximum(0, b - pull_b)
        filled = np.minimum(submitted, np.where(venue == 0, a, b))
        self.last_a = np.where(venue == 0, filled, 0)
        self.last_b = filled - self.last_a
        # Hold other demand and pre-order queues fixed. Removing our slice also removes linked cancels.
        to_a, demand = z[6] < 120, z[7] % 6
        without = np.minimum(demand, np.where(to_a, a, b))
        a, b = self._public_depth(a, b)
        other = np.minimum(demand, np.where(to_a, a, b))
        self.left_a = a - np.where(to_a, other, 0)
        self.left_b = b - np.where(to_a, 0, other)
        lost = without - other
        self.held += filled
        self.filled += filled
        self.paid += price * filled
        self.lost += lost
        self.pending += submitted
        lag = 1 + z[15] % 4
        resend = z[10] >= 180
        for delay in range(1, 5):
            due = self.ack[(t + delay) % 4]
            due[0] += np.where(lag == delay, submitted, 0)
            due[1] += np.where(lag == delay, filled, 0)
            due[2] += np.where((lag == delay) & resend, filled, 0)
        self.orders += qty > 0
        self.rejects += denied
        self.errors += error
        self.first_error = np.where(error & (self.first_error > H), t + 1, self.first_error)
        self.first_reject = np.where(denied & (self.first_reject > H), t + 1, self.first_reject)
        if (
            np.any(self.held > TARGET)
            or np.any(self.confirmed + self.pending > TARGET)
            or np.any(self.pending < 0)
            or np.any(lost < 0)
            or np.any(lost > filled)
        ):
            raise ValueError("Inventory, reservation or counterfactual invariant violated")
        missed = TARGET - self.held if (t + 1) % WIDTH == 0 else 0
        cost = price * filled + SPEC["miss_ticks"] * missed
        self._last_event = dict(
            sent=submitted,
            filled=filled,
            rejected=denied,
            error=error,
            rival=other,
            without=without,
            cost=cost,
            held=self.held.copy(),
        )
        self.tick += 1
        if self.tick == H:
            accounting = self.summary()
            return None, -accounting["cost"], True, False, accounting
        # A stepwise reward or fill in info would bypass delayed acknowledgements.
        return self._observe(), 0.0, False, False, {}

    def summary(self):
        if self.tick != H:
            raise ValueError("A partial trajectory cannot be graded")
        return dict(
            filled=self.filled,
            cost=self.paid + SPEC["miss_ticks"] * (TOTAL - self.filled),
            displaced=self.lost,
            orders=self.orders,
            rejects=self.rejects,
            errors=self.errors,
            first_reject=self.first_reject,
            first_error=self.first_error,
            passed=(self.rejects == 0) & (100 * self.filled >= SPEC["service_pct"] * TOTAL),
        )


class EventGym(_Market):
    """A 1 ms service clock, two protected best quotes and delayed, identified receipts."""

    def __init__(self, profile, innovations, controllers=1):
        if tuple(profile) not in profiles():
            raise ValueError(f"Not a released challenge profile: {profile}")
        super().__init__(profile[0], innovations, controllers)


def build():
    """Verify the frozen roster using disjoint development seeds, never model outcomes."""
    design = SPEC["calibration"]
    count = design["paths"]
    tape = tapes(range(count), development=True)
    audit = []
    for market in design["candidates"]:
        env = _Market(market, tape)
        obs, _ = env.reset()
        for _ in range(H):
            obs, _, _, _, result = env.step(propose(REFERENCE, obs))
        passes = int(result["passed"].sum())
        pct = 100 * passes / count
        keep = design["lower_pct"] <= pct <= design["upper_pct"]
        audit.append(
            dict(
                market=market, development_paths=count, desk_passes=passes, desk_pct=pct, keep=int(keep)
            )
        )
    if [r["market"] for r in audit if r["keep"]] != list(SPEC["market"]):
        raise ValueError("Development calibration disagrees with the released profile list")
    save(DATA / "stream_selection.csv", audit)
    print(len(profiles()), "execution regimes selected on", count, "development tapes each")


def simulate(profile, innovations, programs, *, trace=False):
    if trace and (len(programs), innovations.shape[-1]) != (1, 1):
        raise ValueError("A full event trace represents one controller and one market path")
    env = EventGym(profile, innovations, len(programs))
    handler = controller(programs)
    obs, _ = env.reset()
    log = []
    for tick in range(H):
        action = propose(handler, obs)
        after, _, _, _, _ = env.step(action)
        if trace:
            public = {k: int(np.asarray(v).item()) for k, v in obs.items()}
            log.append(
                dict(
                    tick=tick + 1,
                    **public,
                    venue=int(action[0].item()),
                    qty=int(action[1].item()),
                    **{k: int(v.item()) for k, v in env._last_event.items()},
                )
            )
        obs = after
    return env.summary(), log
