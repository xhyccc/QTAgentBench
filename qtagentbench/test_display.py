import unittest

from . import display


class DisplayTests(unittest.TestCase):
    def test_limit_direction_and_capacity_at_improved_or_worse_quotes(self):
        future = (101, 30, 99, 80)
        self.assertEqual(display.errors(-1, 102, 100, 70, future, 100), (0.7, 0, 0.3))
        self.assertEqual(display.errors(1, 98, 100, 20, future, 100), (0.2, 0, 0.8))
        for side, limit in [(-1, 100), (1, 100)]:
            self.assertEqual(display.errors(side, limit, 100, 20, future, 100), (1, 0.8, 0))
        self.assertEqual(display.errors(-1, 101, 300, 100, (101, 200, 99, 10), 100), (0, 0, 0))

    def test_before_after_alignment_and_disjoint_intervals(self):
        rows = [(t, 1, 1, 101, -1, (101, 100, 99, 80)) for t in range(display.SPEC["rows"])]
        for tick in (1, 22, 23, 129, 130):
            rows[tick] = (tick, 4, 100, 101, -1, (102, 120, 99, 80))
        rows[2] = (1, *rows[2][1:])
        records = {
            r["sample"]: r
            for r in display.summarize_block("fixture", 10, rows)
            if r["h"] == 0 and r["probe"] == "prior"
        }
        self.assertEqual(records["all"]["n"], 3)
        self.assertEqual(records["all"]["off_touch"], 1)
        self.assertEqual(records["all"]["subtract"], 0)
        self.assertEqual(records["untied"]["n"], 2)
        self.assertEqual(records["disjoint"]["n"], 2)
