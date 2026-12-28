import hashlib
import io
import unittest
from decimal import Decimal
from unittest.mock import patch
from zipfile import ZipFile

from . import display_holdout as holdout


def row(t, size=None, depth=100):
    return Decimal(t), 4 if size is not None else 1, size, 101, -1, (101, depth, 99, 80)


def cells(rows):
    return {(r["sample"], r["h"]): r for r in holdout.summarize_segment("fixture", 0, rows)}


class DisplayHoldoutTests(unittest.TestCase):
    def test_exact_clock_cutoffs_consume_ties_but_zero_uses_the_anchor(self):
        t = Decimal("40000.100000001")
        rows = [row(t - 1), row(t, 40, depth=60), row(t, depth=50)]
        for offset, depth in [("0.001", 40), ("0.1", 30), ("1", 20)]:
            rows.extend([row(t + Decimal(offset), depth=10), row(t + Decimal(offset), depth=depth)])
            if offset != "1":
                rows.extend([row(t + Decimal(offset) + Decimal("0.000000001"), depth=90)] * 10)
        result = cells(rows)
        self.assertEqual(result["all", "0"]["subtract"], 0)
        self.assertEqual(result["all", "1"]["empty"], 0.5)
        for h, depth in [("1ms", 40), ("100ms", 30), ("1s", 20)]:
            self.assertAlmostEqual(result["all", h]["empty"], depth / 100)
        self.assertEqual(result["untied", "0"]["n"], 0)
        rows[0], rows[2] = row(t), row(t + Decimal("0.0001"))
        self.assertEqual(cells(rows)["untied", "1s"]["n"], 0)

    def test_joint_followup_edges_are_shared_across_all_horizons(self):
        rows = [row(0), row(1, 20), *[row(1)] * 19, row(2)]
        for inputs, expected in [
            (rows, 1),
            (rows[:2] + rows[3:], 0),
            (rows[:-1] + [row("1.999999999")], 0),
        ]:
            result = cells(inputs)
            self.assertEqual({result["all", h]["n"] for h in holdout.HORIZONS}, {expected})

    def test_anchor_filters_and_bid_side_limit(self):
        rows = [row(i) for i in range(27)]
        rows[1] = (Decimal(1), 4, 20, 99, 1, (101, 100, 99, 60))
        rows[2], rows[3] = row(2, 0), row(3, 101)
        rows[4] = (Decimal(4), 4, 10, 100, -1, rows[4][-1])
        rows[6] = (Decimal(6), 1, 10, 100, 1, (101, 100, 100, 120))
        result = cells(rows)
        self.assertEqual(result["all", "0"]["subtract"], 0)
        five = result["all", "5"]
        self.assertEqual((five["n"], five["bad_size"], five["off_touch"]), (1, 2, 1))
        self.assertEqual(
            (five["frozen"], five["subtract"], five["fixed100"], five["empty"]), (0, 0.25, 1, 1)
        )

    def test_excluded_rows_split_runs_even_at_tied_boundaries(self):
        def pair(t, kind=4, removed=False):
            message = (str(t), str(kind), "0", "10", "101", "-1")
            return message, ("excluded",) * 4 if removed else ("101", "100", "99", "80")

        pairs = [pair(34199, removed=True)]
        for start in [34200, *range(36000, 57600, 3600)]:
            if start != 34200:
                pairs.extend([pair(start, removed=True)] * 150)
            pairs.extend(pair(start + i, 4 if i in (0, 1, 9, 10, 28) else 1) for i in range(30))
        pairs.append(pair(57600, removed=True))
        coverage = {}
        runs = list(holdout.segments(pairs, coverage))
        self.assertEqual(coverage["before_open"], 1)
        self.assertEqual(coverage["at_or_after_close"], 1)
        self.assertEqual([len(run) for run in runs], [30] * 7)
        for run in runs:
            self.assertEqual(cells(run)["all", "5"]["n"], 2)
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(holdout.segments(pairs[:-32], {}))

    def test_disjoint_includes_prior_row_and_later_of_both_endpoints(self):
        for step, last in [("0.1", 21), ("0.025", 41)]:
            rows = [row(i * Decimal(step)) for i in range(90)]
            for index, size in [(1, 10), (last + 1, 20), (last + 2, 50)]:
                rows[index] = row(rows[index][0], size)
            result = cells(rows)
            self.assertEqual(result["untied", "0"]["n"], 3)
            self.assertEqual(result["disjoint", "0"]["n"], 2)
            self.assertAlmostEqual(result["disjoint", "0"]["subtract"], 0.6)

    def test_pinned_members_and_synchronized_lengths(self):
        buf = io.BytesIO()
        members = {"a_message_1.csv": b"1\n", "a_orderbook_1.csv": b"2\n3\n"}
        with ZipFile(buf, "w") as z:
            for name, data in members.items():
                z.writestr(name, data)
        archive = buf.getvalue()
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in members.items()}
        source = dict(symbol="fixture", sha256=hashlib.sha256(archive).hexdigest(), members=hashes)
        with self.assertRaisesRegex(ValueError, "archive"):
            holdout.verified_streams(source, archive + b"x")
        for name in members:
            with self.assertRaisesRegex(ValueError, "member"):
                holdout.verified_streams(dict(source, members={**hashes, name: ""}), archive)
        with self.assertRaisesRegex(ValueError, "zip"):
            list(holdout.verified_streams(source, archive))

    def test_offline_hash_and_cross_horizon_denominators(self):
        with patch.object(holdout, "BLOCKS", holdout.PLAN):
            with self.assertRaisesRegex(ValueError, "Changed complement aggregates"):
                holdout.read_blocks()
        rows = holdout.read_blocks()
        cell = next(r for r in rows if r["sample"] == "untied" and r["h"] == "1")
        cell["n"] += 1
        cell["worse"] += 1
        cell["empty"] = cell["n"] - cell["frozen"]
        with self.assertRaisesRegex(ValueError, "denominator"):
            holdout.validate(rows, holdout.release()["coverage"])

    def test_event_and_stock_weights_and_leave_one_out(self):
        heavy = holdout.SYMBOLS[0]
        rows = []
        for symbol in holdout.SYMBOLS:
            n = 8 if symbol == heavy else 2
            for h in holdout.HORIZONS:
                for sample in holdout.SAMPLES:
                    rows.append(
                        dict(
                            symbol=symbol,
                            sample=sample,
                            h=h,
                            n=n,
                            better=n if symbol == heavy else 0,
                            worse=0,
                            tie=0 if symbol == heavy else n,
                            frozen=n if symbol == heavy else 0,
                            empty=0 if symbol == heavy else n,
                            subtract=0,
                            fixed100=0,
                        )
                    )
        results = {
            (r["weighting"], r["omit"]): r
            for r in holdout.summaries(rows)
            if r["symbol"] == "all" and r["sample"] == "all" and r["h"] == "5"
        }
        self.assertEqual(results["event", ""]["frozen_minus_subtract_pp"], 50)
        self.assertEqual(results["equal_stock", ""]["frozen_minus_subtract_pp"], 20)
        self.assertEqual(results["event", heavy]["n"], 8)
        self.assertEqual(results["equal_stock", heavy]["frozen_minus_subtract_pp"], 0)
