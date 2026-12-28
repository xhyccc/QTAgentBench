"""Dated reference observations and strict decoding of desk actions."""

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache

from .agents import unique
from .datasets import DATA, digest


@lru_cache(maxsize=1)
def fx_panel():
    source = json.loads((DATA / "ecb_source.json").read_text())
    file = DATA / "ecb_exr.csv"
    if digest(file) != source["sha256"]:
        raise ValueError("ECB reference file changed")
    by_year = defaultdict(list)
    counts = Counter()
    last = ""
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            day, status = r["TIME_PERIOD"], r["OBS_STATUS"]
            if day <= last or (r["KEY"], r["UNIT"], r["UNIT_MULT"]) != (
                "EXR.D.USD.EUR.SP00.A",
                "USD",
                "0",
            ):
                raise ValueError("Unexpected reference series or date order")
            last = day
            counts[status] += 1
            if status == "H" and not r["OBS_VALUE"]:
                continue
            ticks = Decimal(r["OBS_VALUE"]) * 10000
            if status != "A" or ticks != int(ticks) or ticks <= 0:
                raise ValueError(f"Invalid observation on {day}")
            by_year[int(day[:4])].append((day, int(ticks)))
    if counts != {"A": source["observed"], "H": source["holiday"]} or counts.total() != source["rows"]:
        raise ValueError("Incomplete ECB series")
    return {year: tuple(rows) for year, rows in by_year.items()}


def decode(text, fields):
    try:
        data = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.keys() != set(fields):
        return None
    if any(type(v) is not (str if k in {"tool", "notice"} else int) for k, v in data.items()):
        return None
    return data
