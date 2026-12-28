"""Nested endpoints for a single paired execution attempt."""

import json
import re

from . import agents, stress


def inspect_format(text, target):
    """Post hoc inspection only. Never submit a repaired action or infer a later response."""
    block = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.S | re.I)
    try:
        data = json.loads(block[1] if block else text, object_pairs_hook=agents.unique)
    except ValueError:
        data = None
    fields = data if isinstance(data, dict) else {}
    correct = all(
        key in fields and type(fields[key]) is type(value) and fields[key] == value
        for key, value in target.items()
    )
    return dict(
        fenced=int(block is not None),
        object_decoded=int(isinstance(data, dict)),
        missing_fields=" ".join(sorted(target.keys() - fields.keys())),
        extra_fields=" ".join(sorted(fields.keys() - target.keys())),
        required_values_exact=int(correct),
    )


def terminal(row):
    # A missing recovery cannot rescue an already incorrect commitment.
    return (
        row["result"]["passed"]
        if row["result"] is not None
        else (0 if row["plan_pass"] == 0 else None)
    )


def private(row):
    """Rescore the same report, ignoring only the value of the public consequence."""
    result = row["result"]
    if result is None:
        return terminal(row)
    if not row["plan_pass"] or result["settled"] is None:
        return 0
    return int(
        all(
            result["report"][k] == result["due"][k] for k in stress.REPORT if k != "rival_lost_lots"
        )
    )


def status(row):
    result = row["result"]
    if result is None:
        return "missing"
    return result["status"]


def routing_cost_gap(root, result):
    """Ex ante extra ticks for a valid, correct-size split that missed the routing rule."""
    if not result or result["status"] != "routing":
        return None
    gap = 0
    for venue, field in (("A", "a_lots"), ("B", "b_lots")):
        curve = stress.charges(root["venues"][venue], root["arrival"])
        gap += curve[result["plan"][field]] - curve[result["optimal"][field]]
    if gap < 0:
        raise ValueError("Submitted order undercut the reported optimum")
    return gap
