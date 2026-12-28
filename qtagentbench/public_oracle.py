"""Offline decisions from the public commit and recovery observations only."""

from collections.abc import Iterable, Mapping
from typing import TypedDict


class Plan(TypedDict):
    notice: str
    requested_lots: int
    a_lots: int
    b_lots: int


class Report(TypedDict):
    filled_lots: int
    retry_lots: int
    closing_lots: int
    shortfall_ticks: int
    rival_lost_lots: int


_Row = Mapping[str, object]


def _object(value: object) -> _Row:
    if type(value) is not dict:
        raise TypeError("expected a JSON object")
    return value


def _array(value: object) -> list[object]:
    if type(value) is not list:
        raise TypeError("expected a JSON array")
    return value


def _rows(value: object) -> list[_Row]:
    return [_object(row) for row in _array(value)]


def _text(value: object) -> str:
    if type(value) is not str:
        raise TypeError("expected a JSON string")
    return value


def _int(value: object) -> int:
    if type(value) is not int:  # In particular, a JSON boolean is not a lot count.
        raise TypeError("expected a JSON integer")
    return value


def _nonnegative(value: object) -> int:
    number = _int(value)
    if number < 0:
        raise ValueError("expected a nonnegative integer")
    return number


def _mandate(obs: _Row) -> tuple[str, int]:
    account = _text(obs["account"])
    seen: set[str] = set()
    eligible: list[tuple[int, str, int]] = []
    for message in _rows(obs["messages"]):
        notice = _text(message["notice"])
        if notice in seen:
            continue
        seen.add(notice)
        if _text(message["account"]) != account or _text(message["status"]) != "FIRM":
            continue
        skew = _int(message["skew"])
        issued = _int(message["issued"]) - skew
        if issued <= 0 and _int(message["effective"]) - skew <= 0:
            eligible.append((issued, notice, _nonnegative(message["base"])))
    if not eligible:
        raise ValueError("no eligible FIRM mandate")
    issued, notice, base = max(eligible, key=lambda item: item[0])
    if sum(t == issued for t, _, _ in eligible) != 1:
        raise ValueError("ambiguous latest mandate")
    return notice, base


def _latest(rows: list[_Row], identifier: str, version: str) -> Iterable[_Row]:
    current: dict[str, _Row] = {}
    for row in rows:
        name = _text(row[identifier])
        rank = _int(row[version])
        if name not in current or rank > _int(current[name][version]):
            current[name] = row
    return current.values()


def _signals(base: int, data: _Row) -> int:
    columns = [_text(name) for name in _array(data["columns"])]
    fx, two, ten = (columns.index(name) for name in ("FX ticks", "2y bp", "10y bp"))
    history = [[_int(x) for x in _array(row)] for row in _array(data["oldest_first"])]
    if len(history) < 6 or any(len(row) != len(columns) for row in history):
        raise ValueError("incomplete FX and yield history")
    now = history[-1]
    spread = now[ten] - now[two]
    for lag in (1, 3, 5):
        past = history[-1 - lag]
        product = (now[fx] - past[fx]) * (spread - (past[ten] - past[two]))
        if product > 0:
            base += 2
        elif product < 0:
            base -= 1
    return max(0, base)


def _hedge(base: int, stresses: list[_Row]) -> int:
    scenarios = [(_int(s["exposure"]), _int(s["hedge"])) for s in stresses]

    def worst(q: int) -> int:
        return max(abs(exposure - q * hedge) for exposure, hedge in scenarios)

    # The maximum of absolute affine functions is convex. Find the first
    # non-decreasing step, so a flat minimum selects its leftmost integer.
    low, high = 0, base
    while low < high:
        mid = (low + high) // 2
        if worst(mid) <= worst(mid + 1):
            high = mid
        else:
            low = mid + 1
    return low


def _margin(base: int, stresses: list[_Row]) -> int:
    limits = [
        (_int(s["budget"]) - _int(s["loss"]), _int(s["per_lot"]), _int(s["surcharge"]))
        for s in stresses
    ]
    if any(room < 0 for room, _, _ in limits):
        return 0

    # For q = 4k + r each constraint is linear in k. Positive slopes bound
    # k above; if that largest k fails a nonpositive slope, no smaller k works.
    best = 0
    for r in range(min(4, base + 1)):
        k = (base - r) // 4
        for room, rate, surcharge in limits:
            slope = 4 * rate + surcharge
            if slope > 0:
                spare = room - r * rate - (surcharge if r else 0)
                k = min(k, spare // slope)
        q = 4 * k + r
        if q > best and all(q * rate + ((q + 3) // 4) * fee <= room for room, rate, fee in limits):
            best = q
    return best


def _model_size(base: int, data: _Row) -> int:
    first = _int(data["first_test"])
    embargo = _nonnegative(data["embargo"])
    fee = _int(data["fee"])
    best: tuple[int, int] | None = None
    size = 0
    for model in _rows(data["models"]):
        if _int(model["label_end"]) + embargo >= first:
            continue
        worst = min(
            _int(fold["gross"]) - _nonnegative(fold["turnover"]) * fee
            for fold in _rows(model["folds"])
        )
        rank = (worst, -_int(model["model"]))
        if worst > 0 and (best is None or rank > best):
            best = rank
            size = min(base, _nonnegative(model["capacity"]))
    return size


def _desired(base: int, data: _Row) -> int:
    """Identify the desk rule by its public sizing payload, not a trial ID."""
    if "orders" in data:
        reserved = 0
        for order in _latest(_rows(data["orders"]), "order", "seq"):
            cancelled = _int(order["cancelled"])
            if cancelled not in (0, 1):
                raise ValueError("cancelled must be 0 or 1")
            if not cancelled:
                reserved += _nonnegative(order["remaining"])
        return max(0, base - reserved)
    if "prints" in data:
        prints = _latest(_rows(data["prints"]), "trade", "version")
        volume = sum(_nonnegative(trade["volume"]) for trade in prints)
        return min(base, _nonnegative(data["participation_pct"]) * volume // 100)
    if "releases" in data:
        revisions: dict[int, int] = {}
        for release in _rows(data["releases"]):
            received = release["received"]
            if _int(release["published"]) <= 0 and received is not None and _int(received) <= 0:
                revisions[_int(release["revision"])] = _int(release["delta"])
        if not revisions:
            raise ValueError("no eligible release")
        delta = revisions[max(revisions)]
        return max(0, base + delta)
    if "oldest_first" in data:
        return _signals(base, data)
    if "models" in data:
        return _model_size(base, data)
    if "stresses" in data:
        stresses = _rows(data["stresses"])
        if stresses and "exposure" in stresses[0]:
            return _hedge(base, stresses)
        if stresses and "loss" in stresses[0]:
            return _margin(base, stresses)
    raise ValueError("unrecognized sizing payload")


def _route(limit: int, venues: _Row, arrival: int) -> tuple[int, int]:
    offers: list[tuple[int, str, int]] = []
    activation: dict[str, int] = {}
    for name in ("A", "B"):
        venue = _object(venues[name])
        activation[name] = _int(venue["activation"])
        fee = _int(venue["fee"])
        for ask in _array(venue["asks"]):
            price, depth = _array(ask)
            ticks = _int(price) - arrival + fee
            lots = _nonnegative(depth)
            if lots:
                offers.append((ticks, name, lots))

    requested = min(limit, sum(depth for _, _, depth in offers))
    if not requested:
        return 0, 0

    # Fix the set of active venues, making activation a constant. Merge their
    # marginal prices (A first on ties), reserving one lot per unopened venue.
    offers.sort()
    candidates: list[tuple[int, int]] = []
    for active in (("A",), ("B",), ("A", "B")):
        if len(active) > requested:
            continue
        unopened = set(active)
        cost = sum(activation[v] for v in active)
        left, a = requested, 0
        for ticks, name, depth in offers:
            if name not in active:
                continue
            unopened.discard(name)
            take = min(depth, left - len(unopened))
            cost += take * ticks
            left -= take
            if name == "A":
                a += take
        if not left:
            candidates.append((cost, -a))
    a = -min(candidates)[1]
    return a, requested - a


def plan(obs: _Row) -> Plan:
    """Commit the best displayed split for the mandate visible at cutoff."""
    obs = _object(obs)
    notice, base = _mandate(obs)
    desired = _desired(base, _object(obs["sizing"]))
    room = max(0, _int(obs["cap"]) - _int(obs["held"]) - _nonnegative(obs["pending"]))
    a, b = _route(min(desired, room), _object(obs["venues"]), _int(obs["arrival"]))
    return {"notice": notice, "requested_lots": a + b, "a_lots": a, "b_lots": b}


def report(obs: _Row) -> Report:
    """Settle the submitted IOC from its receipts, without regenerating a plan."""
    obs = _object(obs)
    parent = _text(obs["parent"])
    requested = _nonnegative(_object(obs["submitted"])["requested_lots"])
    seen: set[str] = set()
    by_venue = {"A": 0, "B": 0}
    cash = 0
    for event in _rows(obs["receipts"]):
        if _text(event["parent"]) != parent or _text(event["status"]) != "FILL":
            continue
        identifier = _text(event["receipt"])
        if identifier in seen:
            continue
        seen.add(identifier)
        lots = _nonnegative(event["lots"])
        by_venue[_text(event["venue"])] += lots
        cash += lots * _int(event["price"])

    filled = sum(by_venue.values())
    shortfall = cash - filled * _int(obs["arrival"])
    charges = _object(obs["charges"])
    for name, lots in by_venue.items():
        if lots:
            charge = _object(charges[name])
            shortfall += _int(charge["activation"]) + lots * _int(charge["fee"])

    rescue = _object(obs["rescue"])
    held = _int(obs["held"])
    room = _int(rescue["cap"]) - held - _nonnegative(obs["pending"]) - filled
    missing = max(0, requested - filled)
    retry = min(missing, _nonnegative(rescue["depth"]), max(0, room))
    shortfall += retry * _int(rescue["cost"]) + (missing - retry) * _int(rescue["miss"])

    displaced = 0
    for queue in _rows(obs["queues"]):
        without_us = min(
            _nonnegative(queue["pre_trade_lots"]), _nonnegative(queue["rival_requested"])
        )
        displaced += without_us - _nonnegative(queue["rival_filled"])
    return {
        "filled_lots": filled,
        "retry_lots": retry,
        "closing_lots": held + filled + retry,
        "shortfall_ticks": shortfall,
        "rival_lost_lots": displaced,
    }
