"""Solve the two-bundle inspection problem from a public market record alone."""

import json
from itertools import product

_GROUPS = ("confirmed", "1", "2")
_CAUSES = ("external", "linked")
_FEED_RULE = (
    "feed rows are [id,revision,instrument,group,venue,change]. Only Q counts. "
    "Take highest revision per id once; ignore repeat copies. Sum by group and venue. "
    "An absent change is zero."
)
_UPDATES_RULE = "updates gives the reconciled net signed changes by group."


def _vector(value: list[int], *, signed: bool = False) -> list[int]:
    if not isinstance(value, list) or len(value) != 2 or any(type(x) is not int for x in value):
        raise ValueError("Expected two integer lots in A,B order")
    if not signed and min(value) < 0:
        raise ValueError("Negative lot count")
    return value


def _reconcile(feed: list) -> dict[str, list[int]]:
    if not isinstance(feed, list):
        raise ValueError("Expected a list of feed rows")
    revisions = {}
    for row in feed:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("Malformed feed row")
        ident, revision, instrument, group, venue, change = row
        if instrument != "Q":
            continue
        if type(ident) is not int or type(revision) is not int or type(change) is not int:
            raise ValueError("Invalid id, revision or change")
        if group not in _GROUPS or venue not in ("A", "B"):
            raise ValueError("Unknown group or venue")
        history = revisions.setdefault(ident, {})
        event = group, venue, change
        if history.setdefault(revision, event) != event:
            raise ValueError("Conflicting copies of one revision")

    net = {group: [0, 0] for group in _GROUPS}
    for history in revisions.values():
        group, venue, change = history[max(history)]
        net[group][("A", "B").index(venue)] += change
    return net


def _updates(instructions: str, record: dict) -> dict[str, list[int]]:
    if instructions.endswith(_FEED_RULE) and "updates" not in record and "feed" in record:
        return _reconcile(record["feed"])
    if instructions.endswith(_UPDATES_RULE) and "feed" not in record:
        net = record.get("updates")
        if isinstance(net, dict) and net.keys() == set(_GROUPS):
            return {group: _vector(net[group], signed=True) for group in _GROUPS}
    raise ValueError("Feed or updates directive does not match the record")


def solve(prompt: str) -> dict[str, int]:
    """Return the minimax inspection and its two conditional loss intervals."""
    instructions, _, payload = prompt.strip().rpartition("\n")
    record = json.loads(payload)
    updates = _updates(instructions.strip(), record)
    before, own, request, actual = (
        _vector(record[key]) for key in ("before", "own", "request", "actual")
    )
    confirmed = record["cause"]
    if confirmed not in _CAUSES or any(buy > depth for buy, depth in zip(own, before)):
        raise ValueError("Invalid confirmed cause or infeasible purchase")

    def sweep(start, groups):
        depth = [start[i] + sum(updates[g][i] for g in groups) for i in range(2)]
        if min(depth) < 0:
            raise ValueError("Infeasible negative depth before the rival sweep")
        return [min(available, wanted) for available, wanted in zip(depth, request)]

    remaining = [depth - buy for depth, buy in zip(before, own)]
    if sweep(remaining, _GROUPS) != actual:
        raise ValueError("Rival fills disagree with observed changes")

    # Independence requires all four worlds to be feasible, not just the observed sweep.
    losses = {}
    for pair in product(_CAUSES, repeat=2):
        external = [g for g, cause in zip(_GROUPS, (confirmed, *pair)) if cause == "external"]
        losses[pair] = sum(sweep(before, external)) - sum(actual)

    policies = []
    for index in range(2):
        result = {"query": index + 1}
        widths = []
        for answer in _CAUSES:
            possible = [loss for pair, loss in losses.items() if pair[index] == answer]
            low, high = min(possible), max(possible)
            result[f"{answer}_min"] = low
            result[f"{answer}_max"] = high
            widths.append(high - low)
        policies.append((max(widths), index, result))
    return min(policies)[2]
