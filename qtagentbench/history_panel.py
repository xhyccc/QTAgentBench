"""Load the original dated US Treasury reference panel."""

import csv
import json

from .datasets import DATA, digest

HISTORY = DATA / "panel.csv"
SOURCES = DATA / "panel_sources.json"


def panel():
    if digest(HISTORY) != json.loads(SOURCES.read_text())["sha256"]:
        raise ValueError("Panel checksum failed")
    buckets = {}
    with HISTORY.open() as f:
        for day, *rates in list(csv.reader(f))[1:]:
            buckets.setdefault(int(day[:4]), []).append([day, *map(int, rates)])
    return buckets
