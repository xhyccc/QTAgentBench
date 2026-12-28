"""Finite, one-day check of displayed capacity. Network access is explicit and optional."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .analysis import save
from .datasets import DATA, digest

PLAN = DATA / "display_design.json"
SPEC = json.loads(PLAN.read_text())
BLOCKS = DATA / "display_blocks.csv"
MANIFEST = DATA / "display_sources.json"
SAMPLES = ("all", "untied", "disjoint")
PROBES = ("prior", "100")
LOSSES = ("frozen", "subtract", "fixed100")
FIELDS = ("n", "tie", "better", "worse", *LOSSES)


def quote(book, direction):
    if direction not in (-1, 1):
        raise ValueError("Invalid resting side")
    return book[:2] if direction == -1 else book[2:]


def errors(direction, price, depth, fill, future, demand):
    """Fractions at the best level only; an improvement in price is still executable."""
    price2, depth2 = quote(future, direction)
    if not 0 < fill <= depth or demand <= 0 or min(depth2, price, price2) <= 0:
        raise ValueError("Invalid capacity comparison")
    available = min(demand, depth2) if direction * (price2 - price) >= 0 else 0
    return tuple(
        abs(min(demand, max(0, depth - remove)) - available) / demand for remove in (0, fill, 100)
    )


def summarize_block(symbol, hour, rows):
    hmax = max(SPEC["horizons"])
    if len(rows) != SPEC["rows"] or any(a[0] > b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Short or unordered sample: {symbol} {hour}")
    counts = Counter()
    groups = defaultdict(Counter)
    last_end = -1
    for t in range(1, len(rows) - hmax):
        stamp, kind, size, px, side, _ = rows[t]
        if kind != 4:
            counts["not_visible"] += 1
            continue
        best, depth = quote(rows[t - 1][-1], side)
        if px != best:
            counts["off_touch"] += 1
            continue
        if not 0 < size <= depth:
            counts["bad_size"] += 1
            continue
        groups_here = ["all"]
        if rows[t - 1][0] < stamp < rows[t + 1][0]:
            groups_here.append("untied")
        if t - 1 > last_end:
            groups_here.append("disjoint")
            last_end = t + hmax
        for h, probe in product(SPEC["horizons"], PROBES):
            demand = depth if probe == "prior" else 100
            losses = errors(side, best, depth, size, rows[t + h][-1], demand)
            result = (
                "tie" if losses[0] == losses[1] else "better" if losses[0] > losses[1] else "worse"
            )
            for sample in groups_here:
                bucket = groups[sample, h, probe]
                bucket["n"] += 1
                bucket[result] += 1
                for name, loss in zip(LOSSES, losses, strict=True):
                    bucket[name] += loss
    for sample, h, probe in product(SAMPLES, SPEC["horizons"], PROBES):
        group = groups[sample, h, probe]
        yield dict(
            symbol=symbol,
            hour=hour,
            sample=sample,
            h=h,
            probe=probe,
            not_visible=counts["not_visible"],
            off_touch=counts["off_touch"],
            bad_size=counts["bad_size"],
            **{name: group[name] for name in FIELDS},
        )


def extract(symbol, archive):
    """Read the two synchronized CSV streams in memory. Never extract vendor files to disk."""
    with ZipFile(io.BytesIO(archive)) as source:
        members = {}
        for kind in ("message", "orderbook"):
            (name,) = [
                n
                for n in source.namelist()
                if f"_{kind}_1.csv" in n
                and "__MACOSX" not in n
                and Path(n).name.startswith(f"{symbol}_{SPEC['session']}_")
            ]
            if source.getinfo(name).file_size > 100_000_000:
                raise ValueError(f"Unexpected sample size for {symbol}")
            members[name] = source.read(name)
    streams = [
        csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig"))
        for raw in members.values()
    ]
    hours = iter(SPEC["hours"])
    hour = next(hours)
    block, records = [], []
    previous = Decimal(0)
    for message, state in zip(*streams, strict=True):
        stamp = Decimal(message[0])
        if stamp < previous:
            raise ValueError("Messages out of order")
        previous = stamp
        if stamp < hour * 3600:
            continue
        if stamp >= (hour + 1) * 3600 or len(message) != 6 or len(state) != 4:
            raise ValueError(f"Unexpected block or schema: {symbol} {hour}")
        kind, _, size, price, side = map(int, message[1:])
        book = tuple(map(int, state))
        if not (book[0] > book[2] > 0 and min(book[1], book[3]) > 0):
            raise ValueError("Missing, crossed or locked quote")
        block.append((stamp, kind, size, price, side, book))
        if len(block) == SPEC["rows"]:
            records.extend(summarize_block(symbol, hour, block))
            block = []
            hour = next(hours, None)
            if hour is None:
                break
    if hour is not None:
        raise ValueError(f"Missing hour {hour} for {symbol}")
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in members.items()}
    return records, hashes


def fetch(out):
    if out.exists():
        raise FileExistsError("Use an unused directory for re-extraction")
    records, sources = [], []
    for symbol in SPEC["symbols"]:
        url = SPEC["archive"].format(symbol=symbol)
        with urlopen(url, timeout=45) as response:
            raw = response.read(10_000_001)
        if len(raw) > 10_000_000:
            raise ValueError(f"Unexpected archive size: {symbol}")
        block_rows, members = extract(symbol, raw)
        records.extend(block_rows)
        sources.append(
            dict(
                symbol=symbol,
                url=url,
                sha256=hashlib.sha256(raw).hexdigest(),
                members=members,
                rows=SPEC["rows"] * len(SPEC["hours"]),
            )
        )
    out.mkdir(parents=True)
    save(out / BLOCKS.name, records)
    manifest = dict(
        design_sha256=digest(PLAN), blocks_sha256=digest(out / BLOCKS.name), sources=sources
    )
    (out / MANIFEST.name).write_text(json.dumps(manifest, indent=2) + "\n")
    if MANIFEST.exists() and manifest != json.loads(MANIFEST.read_text()):
        raise ValueError("Archive or derived aggregates changed; inspect the new extraction")
    print(f"{len(sources)} public sample files; {len(records)} aggregate cells")


def read_blocks():
    manifest = json.loads(MANIFEST.read_text())
    if manifest["design_sha256"] != digest(PLAN) or manifest["blocks_sha256"] != digest(BLOCKS):
        raise ValueError("Changed public display design or block aggregates")
    if [r["symbol"] for r in manifest["sources"]] != SPEC["symbols"]:
        raise ValueError("Wrong public source list")
    with BLOCKS.open() as f:
        rows = list(csv.DictReader(f))
    expected = product(SPEC["symbols"], SPEC["hours"], SAMPLES, SPEC["horizons"], PROBES)
    for r, key in zip(rows, expected, strict=True):
        if (r["symbol"], int(r["hour"]), r["sample"], int(r["h"]), r["probe"]) != key:
            raise ValueError("Missing or out-of-order display cell")
        for field in FIELDS:
            r[field] = float(r[field]) if field in LOSSES else int(r[field])
        if r["n"] != r["better"] + r["worse"] + r["tie"] or any(
            not 0 <= r[k] <= r["n"] for k in LOSSES
        ):
            raise ValueError("Inconsistent display counts or errors")
        if (
            r["sample"] == "all"
            and r["n"] + sum(int(r[k]) for k in ("not_visible", "off_touch", "bad_size"))
            != SPEC["rows"] - max(SPEC["horizons"]) - 1
        ):
            raise ValueError("Unreconciled display selection")
    return rows


def analyze(out):
    groups = defaultdict(Counter)
    for r in read_blocks():
        for symbol in ("all", r["symbol"]):
            group = groups[symbol, r["sample"], r["probe"], int(r["h"])]
            group.update({k: r[k] for k in FIELDS})
            if r["n"]:
                group["blocks"] += 1
                for k in LOSSES:
                    group["block_" + k] += r[k] / r["n"]
    results = []
    for (symbol, sample, probe, h), totals in groups.items():
        n = totals["n"]

        def gap(exclude=None):
            other = groups[exclude, sample, probe, h] if exclude else Counter()
            if n == other["n"]:
                raise ValueError("No remaining anchors")
            return (
                100
                * ((totals["frozen"] - other["frozen"]) - (totals["subtract"] - other["subtract"]))
                / (n - other["n"])
            )

        omit = [gap(k) for k in SPEC["symbols"]] if symbol == "all" else []
        results.append(
            dict(
                symbol=symbol,
                sample=sample,
                probe=probe,
                h=h,
                n=n,
                **{k: totals[k] for k in ("better", "worse", "tie")},
                **{k + "_mae_pct": 100 * totals[k] / n if n else None for k in LOSSES},
                # When demand equals old depth, frozen predicts one and empty predicts zero.
                empty_mae_pct=100 * (1 - totals["frozen"] / n) if n and probe == "prior" else None,
                blocks=totals["blocks"],
                **{
                    "block_" + k + "_pct": 100 * totals["block_" + k] / totals["blocks"]
                    if n
                    else None
                    for k in LOSSES
                },
                gain_pp=gap() if n else None,
                omit_min_pp=min(omit, default=None),
                omit_max_pp=max(omit, default=None),
            )
        )
    save(out / "display_summary.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch-to", type=Path, required=True, help="New directory for aggregate-only verification"
    )
    fetch(parser.parse_args().fetch_to)
