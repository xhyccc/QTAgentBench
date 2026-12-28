"""Immediate capacity at the same execution, using two resolutions of a public book."""

import argparse
import csv
import hashlib
import io
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from math import fsum
from pathlib import Path
from urllib.request import build_opener
from zipfile import ZipFile

from . import display, display_holdout as holdout
from .analysis import save
from .datasets import DATA, digest

PLAN = DATA / "depth_design.json"
BLOCKS = DATA / "depth_blocks.csv"
MANIFEST = DATA / "depth_sources.json"
CENTS = tuple(json.loads(PLAN.read_text())["cents"])
COUNTS = ("n", "absorbed", "partial", "full", "groups", "mixed", "mixed_events", "mistakes")


def losses(book, side, fill):
    """Successor requests the old touch size, and can walk the indicated price range."""
    if len(book) != 40 or side not in (-1, 1):
        raise ValueError("Expected a ten-level book and a signed resting side")
    start = 0 if side == -1 else 2
    levels = list(zip(book[start::4], book[start + 1 :: 4], strict=True))
    best, size = levels[0]
    if not 0 < fill <= size:
        raise ValueError("Invalid visible execution")
    # One cent is 100 LOBSTER price units. Require the tenth quote to reach
    # the widest limit: otherwise the unobserved eleventh could also qualify.
    distances = [side * (best - price) for price, _ in levels]
    if (
        any(p <= 0 or q <= 0 for p, q in levels)
        or any(a >= b for a, b in zip(distances, distances[1:]))
        or distances[-1] < 100 * max(CENTS)
    ):
        raise ValueError("Unordered or insufficiently deep book")
    for cents in CENTS:
        extra = sum(q for d, (_, q) in zip(distances, levels) if 0 < d <= cents * 100)
        yield max(0, fill - extra)


def key(message):
    return Decimal(message[0]), *map(int, message[1:])


def anchors(source, archive):
    """Recreate the one-level sampling frame before opening the deeper observations."""
    counts = Counter()

    def labeled():
        for m, state in holdout.verified_streams(source, archive):
            if m[1] == "4":
                k = key(m)
                counts[k] += 1
            yield m, state

    records = []
    horizon = max(holdout.SPEC["updates"])
    delay = max(holdout.CLOCK.values())
    for rows in holdout.segments(labeled(), {}, include_ids=True):
        stamps = [r[0] for r in rows]
        stop = min(len(rows) - horizon, bisect_right(stamps, stamps[-1] - delay))
        last = -1
        for i in range(1, stop):
            stamp, kind, size, price, side, _, order_id = rows[i]
            if kind != 4:
                continue
            previous = rows[i - 1][5]
            touch, depth = display.quote(previous, side)
            if price != touch or not 0 < size <= depth:
                continue
            samples = ["all"]
            if stamps[i - 1] < stamp < stamps[i + 1]:
                samples.append("untied")
            if i - 1 > last:
                samples.append("disjoint")
                last = max(i + horizon, bisect_right(stamps, stamp + delay) - 1)
            records.append(((stamp, kind, order_id, size, price, side), previous, samples))
    return records, counts


def deep_books(pairs, wanted):
    """Retain only pre-execution books for matched IDs, never the post-event state."""
    previous = None
    matches = {}
    for message, state in pairs:
        if len(message) != 6 or len(state) != 40:
            raise ValueError("Unexpected level-ten schema")
        if message[1] == "4":
            k = key(message)
            if k in wanted:
                matches[k] = tuple(map(int, previous)) if k not in matches and previous else None
        previous = state
    return matches


def aggregate(symbol, records, counts, matches):
    groups = defaultdict(lambda: defaultdict(Counter))
    exclusions = defaultdict(Counter)
    for k, before, samples in records:
        if counts[k] != 1:
            reason = "duplicate_one"
        elif k not in matches:
            reason = "absent"
        elif matches[k] is None:
            reason = "ambiguous_ten"
        elif matches[k][:4] != before:
            reason = "book_mismatch"
        else:
            reason = None
        if reason:
            for sample in samples:
                exclusions[sample][reason] += 1
            continue
        _, _, _, fill, _, side = k
        for cents, loss in zip(CENTS, losses(matches[k], side, fill), strict=True):
            for sample in samples:
                cell = groups[sample, cents][before, side, fill]
                cell["absorbed" if not loss else "full" if loss == fill else "partial"] += 1
                cell["sum_share"] += loss / fill
    for sample, cents in product(holdout.SAMPLES, CENTS):
        cells = groups[sample, cents]
        totals = Counter()
        for cell in cells.values():
            totals.update(cell)
        paired = [(v["absorbed"], v["partial"] + v["full"]) for v in cells.values()]
        mixed = [(a, b) for a, b in paired if a and b]
        yield dict(
            symbol=symbol,
            sample=sample,
            cents=cents,
            n=sum(a + b for a, b in paired),
            **{k: totals[k] for k in ("absorbed", "partial", "full")},
            groups=len(cells),
            mixed=len(mixed),
            mixed_events=sum(a + b for a, b in mixed),
            mistakes=sum(min(a, b) for a, b in mixed),
            sum_share=fsum(v["sum_share"] for v in cells.values()),
            **{
                k: exclusions[sample][k]
                for k in ("duplicate_one", "absent", "ambiguous_ten", "book_mismatch")
            },
        )


def validate(rows):
    frame = Counter()
    for r in holdout.read_blocks():
        if r["h"] == "5":
            frame[r["symbol"], r["sample"]] += r["n"]
    levels = {}
    for row, (symbol, sample, cents) in zip(
        rows, product(holdout.SYMBOLS, holdout.SAMPLES, CENTS), strict=True
    ):
        k = symbol, sample
        rejected = sum(
            row[x] for x in ("duplicate_one", "absent", "ambiguous_ten", "book_mismatch")
        )
        n = row["n"]
        if (
            (row["symbol"], row["sample"], row["cents"]) != (symbol, sample, cents)
            or n + rejected != frame[k]
            or n != sum(row[x] for x in ("absorbed", "partial", "full"))
            or n < 2
            or min(row[x] for x in COUNTS) < 0
            or not row["full"] <= row["sum_share"] <= n - row["absorbed"]
            or not row["mixed"] <= row["mistakes"] <= row["mixed_events"] // 2
            or row["mixed_events"] > n
            or not row["mixed"] <= row["groups"] <= n
            or (not cents and (row["full"] != n or row["mixed"]))
        ):
            raise ValueError(f"Invalid depth cell: {k}/{cents}")
        if k in levels:
            prior = levels[k]
            if (
                prior["n"] != n
                or prior["groups"] != row["groups"]
                or prior["absorbed"] > row["absorbed"]
                or prior["sum_share"] < row["sum_share"]
            ):
                raise ValueError("Wider price tolerance cannot increase displacement")
        levels[k] = row


def fetch(out):
    if out.exists():
        raise FileExistsError("Use a new directory for aggregate-only extraction")
    opener = build_opener(holdout.NoRedirect)
    rows, sources = [], []
    for source in holdout.sources():
        symbol = source["symbol"]
        with opener.open(source["url"], timeout=90) as reply:
            records, counts = anchors(source, reply.read(10_000_001))
        url = source["url"].replace("_1.zip", "_10.zip")
        with opener.open(url, timeout=90) as reply:
            data = reply.read(64_000_001)
        if len(data) > 64_000_000:
            raise ValueError("Unexpectedly large public archive")
        with ZipFile(io.BytesIO(data)) as archive:
            names = [
                f"{symbol}_{holdout.SPEC['session']}_34200000_57600000_{k}_10.csv"
                for k in ("message", "orderbook")
            ]
            if any(archive.getinfo(n).file_size > 800_000_000 for n in names):
                raise ValueError("Unexpectedly large CSV")
            with archive.open(names[0]) as m, archive.open(names[1]) as book:
                pairs = zip(
                    csv.reader(io.TextIOWrapper(m)), csv.reader(io.TextIOWrapper(book)), strict=True
                )
                matches = deep_books(pairs, counts)
        sources.append(dict(symbol=symbol, url=url, sha256=hashlib.sha256(data).hexdigest()))
        rows.extend(aggregate(symbol, records, counts, matches))
        print(symbol, len(records), "one-level anchors", flush=True)
    validate(rows)
    out.mkdir(parents=True)
    save(out / BLOCKS.name, rows)
    manifest = dict(
        design=digest(PLAN),
        parent=digest(holdout.MANIFEST),
        blocks=digest(out / BLOCKS.name),
        sources=sources,
    )
    (out / MANIFEST.name).write_text(json.dumps(manifest, indent=2) + "\n")
    if MANIFEST.exists() and manifest != json.loads(MANIFEST.read_text()):
        raise ValueError("Public sources or aggregated results changed")


def analyze(out):
    manifest = json.loads(MANIFEST.read_text())
    for source, deep in zip(holdout.sources(), manifest["sources"], strict=True):
        if (
            deep["symbol"] != source["symbol"]
            or deep["url"] != source["url"].replace("_1.zip", "_10.zip")
            or len(bytes.fromhex(deep["sha256"])) != 32
        ):
            raise ValueError("Inconsistent depth archive manifest")
    if (digest(PLAN), digest(holdout.MANIFEST), digest(BLOCKS)) != (
        manifest["design"],
        manifest["parent"],
        manifest["blocks"],
    ):
        raise ValueError("Changed depth design, source or aggregates")
    with BLOCKS.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in row.keys() - {"symbol", "sample"}:
            row[k] = float(row[k]) if k == "sum_share" else int(row[k])
    validate(rows)
    summaries = []
    for sample, cents in product(holdout.SAMPLES, CENTS):
        group = [r for r in rows if (r["sample"], r["cents"]) == (sample, cents)]
        for symbol in (*holdout.SYMBOLS, "all"):
            selected = [r for r in group if symbol in ("all", r["symbol"])]
            totals = {k: sum(r[k] for r in selected) for k in COUNTS}
            for weight in ("event", "stock") if symbol == "all" else ("event",):
                rates = {}
                for k in ("absorbed", "sum_share", "mistakes"):
                    if weight == "event":
                        value = fsum(r[k] for r in selected) / totals["n"]
                    else:
                        value = fsum(r[k] / r["n"] for r in selected) / len(selected)
                    rates[k + "_pct"] = 100 * value
                summaries.append(
                    dict(
                        symbol=symbol, sample=sample, cents=cents, weight=weight, **totals, **rates
                    )
                )
    save(out / "depth_summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-to", type=Path, required=True)
    fetch(parser.parse_args().fetch_to)
