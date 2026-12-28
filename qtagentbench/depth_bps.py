"""Aggregate-only L1+L10 extension: bps tolerances, parent orders, and relative L1 classes."""

import argparse
import csv
import hashlib
import io
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import product
from math import fsum
from pathlib import Path
from urllib.request import build_opener
from zipfile import ZipFile

from . import depth, display, display_holdout as holdout
from .analysis import save
from .datasets import DATA, digest

PLAN = DATA / "depth_bps_design.json"
SPEC = json.loads(PLAN.read_text())
BLOCKS = DATA / "depth_bps_blocks.csv"
MANIFEST = DATA / "depth_bps_sources.json"
BPS = tuple(SPEC["bps"])
GRANULARITIES = tuple(SPEC["granularities"])
EXCLUSIONS = ("duplicate_one", "absent", "ambiguous_ten", "book_mismatch")
COUNTS = (
    "n",
    "legs",
    "multi_leg",
    "sweeps",
    "uncovered_l10",
    "censored_l10",
    "absorbed",
    "partial",
    "full",
    "groups",
    "mixed",
    "mixed_events",
    "mistakes",
)
FLOATS = ("sum_share", "sum_share_lo")


def relative_l1_class(before, side, fill):
    """Price-invariant relative L1 equivalence class (side, spread_ticks_bin, depth_bin, fill_ratio_bin)."""
    ask_px, ask_sz, bid_px, bid_sz = before
    if not (ask_px > bid_px > 0 and ask_sz > 0 and bid_sz > 0 and side in (-1, 1) and fill > 0):
        raise ValueError("Invalid pre-event L1 snapshot or fill")
    _, touch_depth = display.quote(before, side)
    spread_ticks = min(10, (ask_px - bid_px + 99) // 100)
    if touch_depth <= 100:
        depth_bin = 0
    elif touch_depth <= 300:
        depth_bin = 1
    elif touch_depth <= 1000:
        depth_bin = 2
    else:
        depth_bin = 3
    if 4 * fill < touch_depth:
        ratio_bin = 0
    elif 2 * fill < touch_depth:
        ratio_bin = 1
    elif fill < touch_depth:
        ratio_bin = 2
    elif fill == touch_depth:
        ratio_bin = 3
    else:
        ratio_bin = 4
    return side, spread_ticks, depth_bin, ratio_bin


def losses_bps(book, side, fill):
    """Immediate displacement at each bps tolerance, flagging L10 coverage without dropping."""
    if len(book) != 40 or side not in (-1, 1) or fill <= 0:
        raise ValueError("Expected a ten-level book, signed resting side, and positive fill")
    start = 0 if side == -1 else 2
    levels = list(zip(book[start::4], book[start + 1 :: 4], strict=True))
    best, touch_depth = levels[0]
    distances = [side * (best - price) for price, _ in levels]
    if any(p <= 0 or q <= 0 for p, q in levels) or any(
        a >= b for a, b in zip(distances, distances[1:])
    ):
        raise ValueError("Unordered or nonpositive ten-level book")
    cap = min(fill, touch_depth)
    max_dist = distances[-1]
    for bps in BPS:
        threshold = best * bps
        uncovered = 10_000 * max_dist < threshold
        extra = sum(q for d, (_, q) in zip(distances, levels) if 0 < d and 10_000 * d <= threshold)
        loss = min(cap, max(0, fill - extra))
        censored = uncovered and loss > 0
        yield loss, cap, uncovered, censored


def anchors(source, archive):
    """Reconstruct print-level and parent-aggregated L1 anchors without opening L10."""
    counts = Counter()

    def labeled():
        for m, state in holdout.verified_streams(source, archive):
            if m[1] == "4":
                counts[depth.key(m)] += 1
            yield m, state

    prints, parents = [], []
    horizon = max(holdout.SPEC["updates"])
    delay = max(holdout.CLOCK.values())
    for rows in holdout.segments(labeled(), {}, include_ids=True):
        stamps = [r[0] for r in rows]
        stop = min(len(rows) - horizon, bisect_right(stamps, stamps[-1] - delay))
        last_print = -1
        for i in range(1, stop):
            stamp, kind, size, price, side, _, order_id = rows[i]
            if kind != 4:
                continue
            previous = rows[i - 1][5]
            touch, touch_depth = display.quote(previous, side)
            if price != touch or not 0 < size <= touch_depth:
                continue
            samples = ["all"]
            if stamps[i - 1] < stamp < stamps[i + 1]:
                samples.append("untied")
            if i - 1 > last_print:
                samples.append("disjoint")
                last_print = max(i + horizon, bisect_right(stamps, stamp + delay) - 1)
            prints.append(((stamp, kind, order_id, size, price, side), previous, size, 1, samples))

        # Aggregate maximal consecutive type-4 runs sharing (timestamp, side).
        last_parent = -1
        i = 1
        while i < stop:
            stamp, kind, size, price, side, _, order_id = rows[i]
            if kind != 4:
                i += 1
                continue
            if i == 1 and rows[0][1] == 4 and (rows[0][0], rows[0][4]) == (stamp, side):
                while i < stop and rows[i][1] == 4 and (rows[i][0], rows[i][4]) == (stamp, side):
                    i += 1
                continue
            j = i
            while (
                j + 1 < len(rows)
                and rows[j + 1][1] == 4
                and (rows[j + 1][0], rows[j + 1][4]) == (stamp, side)
            ):
                j += 1
            if j < stop:
                valid = True
                total_size = 0
                for k in range(i, j + 1):
                    _, _, leg_size, leg_price, leg_side, _, _ = rows[k]
                    leg_touch, leg_depth = display.quote(rows[k - 1][5], leg_side)
                    if leg_price != leg_touch or not 0 < leg_size <= leg_depth:
                        valid = False
                        break
                    total_size += leg_size
                if valid:
                    first_before = rows[i - 1][5]
                    samples = ["all"]
                    if stamps[i - 1] < stamp < stamps[j + 1]:
                        samples.append("untied")
                    if i - 1 > last_parent:
                        samples.append("disjoint")
                        last_parent = max(j + horizon, bisect_right(stamps, stamp + delay) - 1)
                    parents.append(
                        (
                            (stamp, kind, order_id, size, price, side),
                            first_before,
                            total_size,
                            j - i + 1,
                            samples,
                        )
                    )
            i = j + 1
    return prints, parents, counts


def aggregate(symbol, granularity, records, counts, matches):
    """Aggregate matched executions into non-invertible relative-L1 equivalence class counts."""
    groups = defaultdict(lambda: defaultdict(Counter))
    meta = defaultdict(Counter)
    exclusions = defaultdict(Counter)
    for k, before, fill, legs, samples in records:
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
        side = k[5]
        _, touch_depth = display.quote(before, side)
        eq_class = relative_l1_class(before, side, fill)
        is_multi = int(legs > 1)
        is_sweep = int(fill > touch_depth)
        for bps, (loss, cap, uncovered, censored) in zip(
            BPS, losses_bps(matches[k], side, fill), strict=True
        ):
            share = loss / cap
            for sample in samples:
                cell = groups[sample, bps][eq_class]
                cell["absorbed" if not loss else "full" if loss == cap else "partial"] += 1
                cell["sum_share"] += share
                if not censored:
                    cell["sum_share_lo"] += share
                stats = meta[sample, bps]
                stats["legs"] += legs
                stats["multi_leg"] += is_multi
                stats["sweeps"] += is_sweep
                stats["uncovered_l10"] += int(uncovered)
                stats["censored_l10"] += int(censored)
    for sample, bps in product(holdout.SAMPLES, BPS):
        cells = groups[sample, bps]
        totals = Counter()
        for cell in cells.values():
            totals.update(cell)
        paired = [(v["absorbed"], v["partial"] + v["full"]) for v in cells.values()]
        mixed = [(a, b) for a, b in paired if a and b]
        stats = meta[sample, bps]
        yield dict(
            symbol=symbol,
            sample=sample,
            granularity=granularity,
            bps=bps,
            n=sum(a + b for a, b in paired),
            legs=stats["legs"],
            multi_leg=stats["multi_leg"],
            sweeps=stats["sweeps"],
            uncovered_l10=stats["uncovered_l10"],
            censored_l10=stats["censored_l10"],
            absorbed=totals["absorbed"],
            partial=totals["partial"],
            full=totals["full"],
            groups=len(cells),
            mixed=len(mixed),
            mixed_events=sum(a + b for a, b in mixed),
            mistakes=sum(min(a, b) for a, b in mixed),
            sum_share=fsum(v["sum_share"] for v in cells.values()),
            sum_share_lo=fsum(v["sum_share_lo"] for v in cells.values()),
            **{reason: exclusions[sample][reason] for reason in EXCLUSIONS},
        )


def validate(rows):
    """Verify cross-tolerance monotonicity, frame reconciliation, and L10 censoring bounds."""
    frame = Counter()
    for r in holdout.read_blocks():
        if r["h"] == "5":
            frame[r["symbol"], r["sample"]] += r["n"]
    levels = {}
    print_all_n = {}
    for row, (symbol, granularity, sample, bps) in zip(
        rows, product(holdout.SYMBOLS, GRANULARITIES, holdout.SAMPLES, BPS), strict=True
    ):
        key = symbol, granularity, sample
        rejected = sum(row[x] for x in EXCLUSIONS)
        n = row["n"]
        if (
            (row["symbol"], row["granularity"], row["sample"], row["bps"])
            != (symbol, granularity, sample, bps)
            or n != row["absorbed"] + row["partial"] + row["full"]
            or n < 2
            or min(row[x] for x in (*COUNTS, *EXCLUSIONS)) < 0
            or row["legs"] < n
            or row["multi_leg"] > n
            or row["sweeps"] > n
            or row["censored_l10"] > row["uncovered_l10"]
            or row["uncovered_l10"] > n
            or not row["full"] - 1e-9 <= row["sum_share"] <= n - row["absorbed"] + 1e-9
            or not -1e-9 <= row["sum_share_lo"] <= row["sum_share"] + 1e-9
            or not row["mixed"] <= row["mistakes"] <= row["mixed_events"] // 2
            or row["mixed_events"] > n
            or not row["mixed"] <= row["groups"] <= n
        ):
            raise ValueError(f"Invalid depth_bps cell: {key}/{bps}")
        if granularity == "print":
            if (
                n + rejected != frame[symbol, sample]
                or row["legs"] != n
                or row["multi_leg"] != 0
                or row["sweeps"] != 0
            ):
                raise ValueError(f"Print-level reconciliation failed: {key}/{bps}")
            if sample == "all" and bps == 0:
                print_all_n[symbol] = n
        elif sample == "all" and bps == 0 and n > print_all_n[symbol]:
            raise ValueError(f"Parent count cannot exceed print count on all sample: {symbol}")
        if bps == 0 and (
            row["full"] != n
            or row["absorbed"] != 0
            or row["partial"] != 0
            or row["mixed"] != 0
            or row["mistakes"] != 0
            or row["uncovered_l10"] != 0
            or row["censored_l10"] != 0
            or abs(row["sum_share"] - n) > 1e-9
            or abs(row["sum_share_lo"] - n) > 1e-9
        ):
            raise ValueError(f"Zero-bps identity failed: {key}")
        if key in levels:
            prior = levels[key]
            if (
                prior["n"] != n
                or prior["legs"] != row["legs"]
                or prior["groups"] != row["groups"]
                or prior["absorbed"] > row["absorbed"]
                or prior["full"] < row["full"]
                or prior["sum_share"] + 1e-9 < row["sum_share"]
                or prior["uncovered_l10"] > row["uncovered_l10"]
            ):
                raise ValueError(f"Wider bps tolerance violated monotonicity: {key}/{bps}")
        levels[key] = row


def fetch(out):
    """Read pinned L1+L10 public archives strictly in memory and write only aggregate outputs."""
    if out.exists():
        raise FileExistsError("Use a new directory for aggregate-only extraction")
    opener = build_opener(holdout.NoRedirect)
    pinned_deep = {s["symbol"]: s for s in json.loads(depth.MANIFEST.read_text())["sources"]}
    rows, sources = [], []
    for source in holdout.sources():
        symbol = source["symbol"]
        with opener.open(source["url"], timeout=90) as reply:
            prints, parents, counts = anchors(source, reply.read(10_000_001))
        url = source["url"].replace("_1.zip", "_10.zip")
        if url != pinned_deep[symbol]["url"]:
            raise ValueError(f"Mismatched level-ten URL for {symbol}")
        with opener.open(url, timeout=90) as reply:
            data = reply.read(64_000_001)
        if len(data) > 64_000_000:
            raise ValueError("Unexpectedly large public archive")
        sha = hashlib.sha256(data).hexdigest()
        if sha != pinned_deep[symbol]["sha256"]:
            raise ValueError(f"Changed pinned level-ten archive for {symbol}")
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
                matches = depth.deep_books(pairs, counts)
        sources.append(dict(symbol=symbol, url=url, sha256=sha))
        rows.extend(aggregate(symbol, "print", prints, counts, matches))
        rows.extend(aggregate(symbol, "parent", parents, counts, matches))
        print(symbol, len(prints), "prints;", len(parents), "parents", flush=True)
    validate(rows)
    out.mkdir(parents=True)
    save(out / BLOCKS.name, rows)
    manifest = dict(
        design=digest(PLAN),
        parent=digest(holdout.MANIFEST),
        depth_sources=digest(depth.MANIFEST),
        blocks=digest(out / BLOCKS.name),
        sources=sources,
    )
    (out / MANIFEST.name).write_text(json.dumps(manifest, indent=2) + "\n")
    if MANIFEST.exists() and manifest != json.loads(MANIFEST.read_text()):
        raise ValueError("Public sources or aggregated results changed")


def analyze(out):
    """Verify aggregate digests and export depth_bps_summary.csv offline."""
    manifest = json.loads(MANIFEST.read_text())
    pinned_deep = json.loads(depth.MANIFEST.read_text())["sources"]
    for source, deep, expected in zip(holdout.sources(), manifest["sources"], pinned_deep, strict=True):
        if (
            deep["symbol"] != source["symbol"]
            or deep["url"] != expected["url"]
            or deep["sha256"] != expected["sha256"]
        ):
            raise ValueError("Inconsistent depth_bps archive manifest")
    if (digest(PLAN), digest(holdout.MANIFEST), digest(depth.MANIFEST), digest(BLOCKS)) != (
        manifest["design"],
        manifest["parent"],
        manifest["depth_sources"],
        manifest["blocks"],
    ):
        raise ValueError("Changed depth_bps design, sources, or aggregates")
    with BLOCKS.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in row.keys() - {"symbol", "sample", "granularity"}:
            row[k] = float(row[k]) if k in FLOATS else int(row[k])
    validate(rows)
    summaries = []
    for granularity, sample, bps in product(GRANULARITIES, holdout.SAMPLES, BPS):
        group = [
            r
            for r in rows
            if (r["granularity"], r["sample"], r["bps"]) == (granularity, sample, bps)
        ]
        for symbol in (*holdout.SYMBOLS, "all"):
            selected = [r for r in group if symbol in ("all", r["symbol"])]
            totals = {k: sum(r[k] for r in selected) for k in COUNTS}
            for weight in ("event", "stock") if symbol == "all" else ("event",):
                def rate(num_fn):
                    if weight == "event":
                        return fsum(num_fn(r) for r in selected) / totals["n"]
                    return fsum(num_fn(r) / r["n"] for r in selected) / len(selected)

                summaries.append(
                    dict(
                        symbol=symbol,
                        granularity=granularity,
                        sample=sample,
                        bps=bps,
                        weight=weight,
                        **totals,
                        absorbed_pct=100 * rate(lambda r: r["absorbed"]),
                        absorbed_hi_pct=100 * rate(lambda r: r["absorbed"] + r["censored_l10"]),
                        sum_share_pct=100 * rate(lambda r: r["sum_share"]),
                        sum_share_lo_pct=100 * rate(lambda r: r["sum_share_lo"]),
                        uncovered_l10_pct=100 * rate(lambda r: r["uncovered_l10"]),
                        censored_l10_pct=100 * rate(lambda r: r["censored_l10"]),
                        mistakes_pct=100 * rate(lambda r: r["mistakes"]),
                        mixed_events_pct=100 * rate(lambda r: r["mixed_events"]),
                        mean_legs=rate(lambda r: r["legs"]),
                    )
                )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "depth_bps_summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-to", type=Path, required=True)
    fetch(parser.parse_args().fetch_to)
