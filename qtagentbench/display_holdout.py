"""Same-day complement of display.py. Only --fetch-to accesses the public samples."""

import argparse
import csv
import hashlib
import io
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, product
from math import fsum
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZipFile

from . import display
from .analysis import save
from .datasets import DATA, digest

PLAN = DATA / "display_holdout_design.json"
SPEC = json.loads(PLAN.read_text())
BLOCKS = DATA / "display_holdout_blocks.csv"
MANIFEST = DATA / "display_holdout_sources.json"
SYMBOLS = SPEC["symbols"]
SAMPLES = tuple(SPEC["samples"])
CLOCK = {name: Decimal(ms) / 1000 for name, ms in SPEC["clock_ms"].items()}
HORIZONS = (*map(str, SPEC["updates"]), *CLOCK)
LOSSES = (*display.LOSSES, "empty")
COUNTS = ("n", "better", "worse", "tie")
EXCLUSIONS = ("boundary", "not_visible", "off_touch", "bad_size")
OPEN, CLOSE = 34200, 57600


def sources():
    if digest(display.MANIFEST) != SPEC["display_sources_sha256"]:
        raise ValueError("Changed public source manifest")
    original = json.loads(display.MANIFEST.read_text())
    if (
        original["design_sha256"] != digest(display.PLAN)
        or [s["symbol"] for s in original["sources"]] != SYMBOLS
        or SPEC["session"] != display.SPEC["session"]
        or SPEC["exclude_hours"] != display.SPEC["hours"]
        or SPEC["exclude_rows"] != display.SPEC["rows"]
    ):
        raise ValueError("Source or exclusion mismatch with display.py")
    return original["sources"]


def verified_streams(source, archive):
    """Verify both members before consuming either. Never extract to disk."""
    if hashlib.sha256(archive).hexdigest() != source["sha256"]:
        raise ValueError(f"Changed archive: {source['symbol']}")
    streams = []
    with ZipFile(io.BytesIO(archive)) as z:
        for kind in ("message", "orderbook"):
            (name,) = [n for n in source["members"] if n.endswith(f"_{kind}_1.csv")]
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != source["members"][name]:
                raise ValueError(f"Changed member: {name}")
            streams.append(csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig")))
    return zip(*streams, strict=True)


def segments(pairs, coverage, *, include_ids=False):
    """Split by row position before any book lookup, including at tied timestamps."""
    cuts = iter(hour * 3600 for hour in SPEC["exclude_hours"])
    cut = next(cuts)
    previous = Decimal(0)
    remaining = before = after = 0
    minutes = [0] * ((CLOSE - OPEN) // 60)
    rows = []
    for message, state in pairs:
        if len(message) != 6 or len(state) != 4:
            raise ValueError("Unexpected synchronized CSV schema")
        stamp = Decimal(message[0])
        if not stamp.is_finite() or stamp < previous:
            raise ValueError("Invalid message chronology")
        previous = stamp
        if stamp < OPEN:
            before += 1
            continue
        if stamp >= CLOSE:
            after += 1
            continue
        minutes[(int(stamp) - OPEN) // 60] += 1
        if cut is not None and stamp >= cut:
            if remaining or not rows or stamp >= cut + 3600:
                raise ValueError("Incomplete segment or original block")
            yield rows
            rows = []
            remaining = SPEC["exclude_rows"]
            cut = next(cuts, None)
        if remaining:
            remaining -= 1
            continue
        kind, size, price, side = map(int, (message[1], *message[3:]))
        book = tuple(map(int, state))
        if not (book[0] > book[2] > 0 and min(book[1], book[3]) > 0):
            raise ValueError("Missing, crossed or locked quote")
        row = (stamp, kind, size, price, side, book)
        rows.append((*row, int(message[2])) if include_ids else row)
    if cut is not None or remaining or not rows:
        raise ValueError("Missing hour or truncated final segment")
    coverage.update(
        before_open=before,
        at_or_after_close=after,
        regular_rows=sum(minutes),
        first_minute_rows=minutes[0],
        last_minute_rows=minutes[-1],
        occupied_minutes=sum(bool(n) for n in minutes),
        half_hour_rows=[sum(minutes[i : i + 30]) for i in range(0, len(minutes), 30)],
    )
    yield rows


def summarize_segment(symbol, segment, rows):
    stamps = [r[0] for r in rows]
    stop = min(len(rows) - max(SPEC["updates"]), bisect_right(stamps, stamps[-1] - CLOCK["1s"]))
    exclusions = Counter(boundary=len(rows) - max(0, stop - 1))
    groups = defaultdict(Counter)
    last_end = -1
    for i in range(1, stop):
        stamp, kind, size, price, side, _ = rows[i]
        if kind != 4:
            exclusions["not_visible"] += 1
            continue
        best, depth = display.quote(rows[i - 1][-1], side)
        if price != best:
            exclusions["off_touch"] += 1
            continue
        if not 0 < size <= depth:
            exclusions["bad_size"] += 1
            continue
        targets = [i + h for h in SPEC["updates"]]
        targets.extend(bisect_right(stamps, stamp + dt, lo=i) - 1 for dt in CLOCK.values())
        samples = ["all"]
        if stamps[i - 1] < stamp < stamps[i + 1]:
            samples.append("untied")
        if i - 1 > last_end:
            samples.append("disjoint")
            last_end = max(targets)
        for h, j in zip(HORIZONS, targets, strict=True):
            errors = display.errors(side, best, depth, size, rows[j][-1], depth)
            result = (
                "tie" if errors[0] == errors[1] else "better" if errors[0] > errors[1] else "worse"
            )
            for sample in samples:
                group = groups[sample, h]
                group["n"] += 1
                group[result] += 1
                for name, error in zip(display.LOSSES, errors, strict=True):
                    group[name] += error
    for sample, h in product(SAMPLES, HORIZONS):
        group = groups[sample, h]
        # For a prior-depth probe, frozen and empty predict one and zero respectively.
        yield dict(
            symbol=symbol,
            segment=segment,
            sample=sample,
            h=h,
            rows=len(rows),
            **{k: exclusions[k] for k in EXCLUSIONS},
            **{k: group[k] for k in (*COUNTS, *display.LOSSES)},
            empty=group["n"] - group["frozen"],
        )


def validate(rows, coverage):
    lengths = {}
    for symbol, c in zip(SYMBOLS, coverage, strict=True):
        bins = c["half_hour_rows"]
        if (
            c["symbol"] != symbol
            or min(c["before_open"], c["at_or_after_close"]) < 0
            or len(bins) != 13
            or min(bins) <= 0
            or sum(bins) != c["regular_rows"]
            or not 13 <= c["occupied_minutes"] <= 390
            or not 0 < c["first_minute_rows"] <= bins[0]
            or not 0 < c["last_minute_rows"] <= bins[-1]
        ):
            raise ValueError("Incomplete regular-hours coverage")
        lengths[symbol, 0] = bins[0]
        for i in range(1, 7):
            lengths[symbol, i] = bins[2 * i - 1] + bins[2 * i] - SPEC["exclude_rows"]

    denominators, exclusions = {}, {}
    expected = product(SYMBOLS, range(7), SAMPLES, HORIZONS)
    for r, key in zip(rows, expected, strict=True):
        if (r["symbol"], r["segment"], r["sample"], r["h"]) != key:
            raise ValueError("Missing or out-of-order complement cell")
        block = key[:2]
        n = r["n"]
        omitted = tuple(r[k] for k in EXCLUSIONS)
        all_n = r["rows"] - sum(omitted)
        # Do not release singleton cells. Selection must reconcile for every horizon.
        if (
            denominators.setdefault(key[:3], n) != n
            or not 2 <= n <= all_n
            or (r["sample"] == "all" and n != all_n)
            or exclusions.setdefault(block, omitted) != omitted
            or min(omitted) < 0
            or r["boundary"] < 1 + max(SPEC["updates"])
            or r["rows"] != lengths[block]
            or min(r[k] for k in COUNTS) < 0
            or n != r["better"] + r["worse"] + r["tie"]
            or any(not 0 <= r[k] <= n for k in LOSSES)
            or r["empty"] != n - r["frozen"]
        ):
            raise ValueError(f"Inconsistent complement selection, denominator or losses: {key}")


def release():
    manifest = json.loads(MANIFEST.read_text())
    if manifest["design_sha256"] != digest(PLAN):
        raise ValueError("Changed complement design")
    return manifest


def read_blocks():
    sources()
    manifest = release()
    if manifest["blocks_sha256"] != digest(BLOCKS):
        raise ValueError("Changed complement aggregates")
    with BLOCKS.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("segment", "rows", *EXCLUSIONS, *COUNTS):
            r[k] = int(r[k])
        for k in LOSSES:
            r[k] = float(r[k])
    validate(rows, manifest["coverage"])
    return rows


def summaries(rows):
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["sample"], r["h"], r["symbol"]].update({k: r[k] for k in (*COUNTS, *LOSSES)})
    for sample, h in product(SAMPLES, HORIZONS):
        for symbol in (*SYMBOLS, "all"):
            stocks = SYMBOLS if symbol == "all" else [symbol]
            for omit in ("", *stocks) if symbol == "all" else ("",):
                parts = [groups[sample, h, s] for s in stocks if s != omit]
                counts = {k: sum(g[k] for g in parts) for k in COUNTS}
                for weighting in ("event", "equal_stock") if symbol == "all" else ("event",):
                    if weighting == "event":
                        mae = {k: 100 * fsum(g[k] for g in parts) / counts["n"] for k in LOSSES}
                    else:
                        mae = {
                            k: 100 * fsum(g[k] / g["n"] for g in parts) / len(parts) for k in LOSSES
                        }
                    yield dict(
                        sample=sample,
                        h=h,
                        symbol=symbol,
                        omit=omit,
                        weighting=weighting,
                        **counts,
                        **{k + "_mae_pp": mae[k] for k in LOSSES},
                        **{
                            f"{a}_minus_{b}_pp": mae[a] - mae[b] for a, b in combinations(LOSSES, 2)
                        },
                    )


def analyze(out):
    save(out / "display_holdout.csv", list(summaries(read_blocks())))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(out):
    if out.exists():
        raise FileExistsError("Use a new directory for aggregate-only verification")
    expected = release()
    records, coverage = [], []
    opener = build_opener(NoRedirect)
    for source in sources():
        symbol = source["symbol"]
        with opener.open(source["url"], timeout=45) as response:
            pairs = verified_streams(source, response.read(10_000_001))
        coverage.append(dict(symbol=symbol))
        for index, rows in enumerate(segments(pairs, coverage[-1])):
            records.extend(summarize_segment(symbol, index, rows))
        print(symbol, coverage[-1]["regular_rows"], "regular-hours rows", flush=True)
    validate(records, coverage)
    out.mkdir(parents=True)
    save(out / BLOCKS.name, records)
    manifest = dict(
        design_sha256=digest(PLAN), blocks_sha256=digest(out / BLOCKS.name), coverage=coverage
    )
    (out / MANIFEST.name).write_text(json.dumps(manifest, indent=2) + "\n")
    if manifest != expected:
        raise ValueError("Extraction differs from the released digests or coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-to", type=Path, required=True, metavar="NEW_DIR")
    fetch(parser.parse_args().fetch_to)
