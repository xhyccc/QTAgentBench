import csv
import hashlib
import io
import unittest
from collections import Counter
from zipfile import ZipFile

from . import depth, depth_bps


def make_book(best_ask=2_000_000, best_bid=1_999_900, gap=100, ask_sz=100, bid_sz=100, deep_sz=50):
    state = []
    for i in range(10):
        a_sz = ask_sz if i == 0 else deep_sz
        b_sz = bid_sz if i == 0 else deep_sz
        state.extend((best_ask + gap * i, a_sz, best_bid - gap * i, b_sz))
    return tuple(state)


class DepthBpsTests(unittest.TestCase):
    def test_bps_tolerances_and_uncovered_l10_flagging_without_dropping(self):
        # At best_ask = 2,000,000 ($200): 1 bp = 200 units (2 cents), 5 bp = 1000 units (10 cents).
        # With gap = 100 (1 cent), L10 is at +900 units (< 1000 units = 5 bp -> uncovered_l10!).
        # Extra depth in L2..L3 (within 200 units = 1 bp) is 2 * 30 = 60 shares.
        # Extra depth in L2..L10 (within 900 <= 1000 units) is 9 * 30 = 270 shares.
        book = make_book(best_ask=2_000_000, best_bid=1_999_900, gap=100, ask_sz=100, deep_sz=30)
        res = list(depth_bps.losses_bps(book, -1, 80))
        # 0 bp: loss=80, cap=80, uncovered=False, censored=False
        self.assertEqual(res[0], (80, 80, False, False))
        # 1 bp: extra=60 -> loss=20, cap=80, uncovered=False (900 >= 200), censored=False
        self.assertEqual(res[1], (20, 80, False, False))
        # 5 bp: extra=270 >= 80 -> loss=0 (absorbed!), uncovered=True (900 < 1000), censored=False!
        self.assertEqual(res[2], (0, 80, True, False))

        # When fill=300 (multi-level sweep > touch_depth=100) and extra_l10=270 < 300:
        # 5 bp is BOTH uncovered AND censored (loss = min(100, 300 - 270) = 30 > 0).
        sweep = list(depth_bps.losses_bps(book, -1, 300))
        self.assertEqual(sweep[0], (100, 100, False, False))
        self.assertEqual(sweep[1], (100, 100, False, False))
        self.assertEqual(sweep[2], (30, 100, True, True))

        # Low-price stock ($26.50 -> 265,000): 1 bp = 26.5 units (< 1 tick=100), 5 bp = 132.5 (1 tick).
        low_px = make_book(best_ask=265_000, best_bid=264_900, gap=100, ask_sz=100, deep_sz=50)
        low_res = list(depth_bps.losses_bps(low_px, -1, 80))
        self.assertEqual(low_res[0], (80, 80, False, False))
        self.assertEqual(low_res[1], (80, 80, False, False))  # 1 bp < 1 tick -> no deeper levels
        self.assertEqual(low_res[2], (30, 80, False, False))  # 5 bp includes only L2 (50 shares)

    def test_relative_l1_equivalence_classes_are_price_invariant_and_bucket_cleanly(self):
        # Different absolute prices ($200 vs $500) with same spread, touch depth, and fill ratio share class.
        a = depth_bps.relative_l1_class((2_000_200, 200, 2_000_000, 150), -1, 100)
        b = depth_bps.relative_l1_class((5_000_200, 200, 5_000_000, 500), -1, 100)
        self.assertEqual(a, b)
        self.assertEqual(a, (-1, 2, 1, 2))  # side=-1, spread=2 ticks, depth=101..300, ratio=0.50
        # Spread clipped at 10; depth buckets; fill ratio buckets including >1.0 sweep.
        self.assertEqual(depth_bps.relative_l1_class((2_002_500, 100, 2_000_000, 100), -1, 24), (-1, 10, 0, 0))
        self.assertEqual(depth_bps.relative_l1_class((2_000_100, 100, 2_000_000, 100), -1, 25), (-1, 1, 0, 1))
        self.assertEqual(depth_bps.relative_l1_class((2_000_100, 100, 2_000_000, 100), -1, 99), (-1, 1, 0, 2))
        self.assertEqual(depth_bps.relative_l1_class((2_000_100, 100, 2_000_000, 100), -1, 100), (-1, 1, 0, 3))
        self.assertEqual(depth_bps.relative_l1_class((2_000_100, 100, 2_000_000, 100), -1, 150), (-1, 1, 0, 4))
        self.assertEqual(depth_bps.relative_l1_class((2_000_100, 50, 2_000_000, 1500), 1, 100), (1, 1, 3, 0))

    def test_parent_aggregation_merges_consecutive_same_timestamp_side_prints(self):
        # Build a minimal valid regular-hours archive spanning all 7 complement segments
        # and verify consecutive same-(timestamp, side) type-4 prints aggregate into one parent.
        msg_lines, book_lines = [], []
        oid = 1
        # Segment 0 (9:30..10:00): include a 2-leg marketable parent at t=34210 (40 + 60 = 100),
        # plus an isolated 1-leg print at t=34220 (50).
        def add(ts, kind, size, price, side, book4):
            nonlocal oid
            msg_lines.append(f"{ts},{kind},{oid},{size},{price},{side}\n")
            book_lines.append(",".join(map(str, book4)) + "\n")
            oid += 1

        b_full = (2_000_000, 100, 1_999_900, 100)
        b_rem = (2_000_000, 60, 1_999_900, 100)
        b_next = (2_000_100, 80, 1_999_900, 100)

        # Segment 0: 30 rows
        add(34200, 1, 100, 2_000_000, -1, b_full)
        add(34210, 4, 40, 2_000_000, -1, b_rem)   # parent leg 1
        add(34210, 4, 60, 2_000_000, -1, b_next)  # parent leg 2 (same ts, same side)
        add(34215, 1, 100, 2_000_000, -1, b_full)
        add(34220, 4, 50, 2_000_000, -1, b_rem)   # isolated single print
        for s in range(34225, 34225 + 25):
            add(s, 1, 10, 2_000_000, -1, b_full)
        # Remaining 6 excluded 150-row blocks + 6 complement segments (hours 10..15)
        for hour in range(10, 16):
            start = hour * 3600
            for _ in range(150):
                add(start, 1, 10, 2_000_000, -1, b_full)
            for k in range(30):
                add(start + 1 + k, 1, 10, 2_000_000, -1, b_full)

        m_bytes = "".join(msg_lines).encode()
        b_bytes = "".join(book_lines).encode()
        buf = io.BytesIO()
        m_name = "TEST_2012-06-21_34200000_57600000_message_1.csv"
        b_name = "TEST_2012-06-21_34200000_57600000_orderbook_1.csv"
        with ZipFile(buf, "w") as z:
            z.writestr(m_name, m_bytes)
            z.writestr(b_name, b_bytes)
        archive = buf.getvalue()
        source = dict(
            symbol="TEST",
            sha256=hashlib.sha256(archive).hexdigest(),
            members={
                m_name: hashlib.sha256(m_bytes).hexdigest(),
                b_name: hashlib.sha256(b_bytes).hexdigest(),
            },
        )
        prints, parents, _ = depth_bps.anchors(source, archive)
        self.assertEqual(len(prints), 3)
        self.assertEqual(len(parents), 2)
        # First parent aggregates 40 + 60 = 100 with 2 legs, uses first pre-event book b_full,
        # and is untied at the parent level (neighbors are 34200 and 34215)!
        k0, before0, fill0, legs0, samples0 = parents[0]
        self.assertEqual((fill0, legs0, before0), (100, 2, b_full))
        self.assertIn("untied", samples0)
        # Individual prints of that parent were tied with each other, so neither was in print/untied.
        self.assertNotIn("untied", prints[0][4])
        self.assertNotIn("untied", prints[1][4])
        self.assertIn("untied", prints[2][4])

    def test_aggregate_counts_mixed_relative_l1_classes_and_mistakes(self):
        # Two events at DIFFERENT dollar prices ($200 and $500) that share the SAME relative L1 class
        # (-1, spread=1, depth=0 [100], ratio=2 [50/100=0.5]):
        # Event 1 has deep_sz=100 (absorbed at 1 bp); Event 2 has deep_sz=10 (displaced at 1 bp).
        b1 = make_book(best_ask=2_000_000, best_bid=1_999_900, gap=100, ask_sz=100, deep_sz=100)
        b2 = make_book(best_ask=5_000_000, best_bid=4_999_900, gap=100, ask_sz=100, deep_sz=10)
        k1 = depth.key(("10", "4", "1", "50", "2000000", "-1"))
        k2 = depth.key(("20", "4", "2", "50", "5000000", "-1"))
        records = [
            (k1, b1[:4], 50, 1, ("all",)),
            (k2, b2[:4], 50, 1, ("all",)),
        ]
        counts = Counter([k1, k2])
        matches = {k1: b1, k2: b2}
        rows = {
            (r["sample"], r["bps"]): r
            for r in depth_bps.aggregate("TEST", "print", records, counts, matches)
        }
        r0 = rows["all", 0]
        self.assertEqual((r0["n"], r0["full"], r0["groups"], r0["mixed"], r0["mistakes"]), (2, 2, 1, 0, 0))
        r1 = rows["all", 1]
        # At 1 bp: b1 (2M -> 1bp=200 -> 2 deep levels = 200 >= 50 -> absorbed),
        # b2 (5M -> 1bp=500 -> 5 deep levels = 50 >= 50 -> ALSO absorbed! Let's make b2 deep_sz=5 -> 25 < 50!)
        self.assertEqual(r1["groups"], 1)
        b2_thin = make_book(best_ask=5_000_000, best_bid=4_999_900, gap=100, ask_sz=100, deep_sz=5)
        rows_thin = {
            (r["sample"], r["bps"]): r
            for r in depth_bps.aggregate("TEST", "print", records, counts, {k1: b1, k2: b2_thin})
        }
        r1_thin = rows_thin["all", 1]
        self.assertEqual(
            (r1_thin["n"], r1_thin["absorbed"], r1_thin["partial"], r1_thin["groups"], r1_thin["mixed"], r1_thin["mixed_events"], r1_thin["mistakes"]),
            (2, 1, 1, 1, 1, 2, 1),
        )

    def test_released_aggregates_verify_digests_and_invariants_offline(self):
        with depth_bps.BLOCKS.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for k in row.keys() - {"symbol", "sample", "granularity"}:
                row[k] = float(row[k]) if k in depth_bps.FLOATS else int(row[k])
        depth_bps.validate(rows)
        self.assertEqual(len(rows), 90)
        # Tampering with a monotonicity invariant is rejected.
        bad = [dict(r) for r in rows]
        cell = next(
            r
            for r in bad
            if (r["symbol"], r["granularity"], r["sample"], r["bps"]) == ("AMZN", "print", "all", 5)
        )
        cell["absorbed"] = 0
        cell["full"] = cell["n"]
        cell["partial"] = 0
        cell["sum_share"] = float(cell["n"])
        cell["sum_share_lo"] = float(cell["n"])
        with self.assertRaisesRegex(ValueError, "monotonicity"):
            depth_bps.validate(bad)

