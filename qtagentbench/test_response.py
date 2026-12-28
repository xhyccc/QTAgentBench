import unittest
from collections import Counter

import numpy as np

from . import ledger, response, stream


class ResponseTests(unittest.TestCase):
    def test_reverse_and_forward_switches_with_unknown_whole_program(self):
        pairs = {"a": (np.array([455, 461, 461, 462]), np.array([461, 459, 461, 460]))}
        row = response.summarize("test", "m", Counter(a=3, missing=1), pairs, 461)
        self.assertEqual((row["preview_only"], row["shared_only"], row["unknown"]), (6, 3, 4))
        self.assertEqual((row["preview_only_lo"], row["preview_only_hi"]), (37.5, 62.5))
        tally = [response.switches(*pairs["a"], k) for k in range(1, 513)]
        self.assertEqual(row["mean_lost_thresholds"], sum(t["preview_only"] for t in tally) / 4)
        self.assertEqual(row["mean_gained_thresholds"], sum(t["shared_only"] for t in tally) / 4)

    def test_realized_programs_are_not_independent_draws_per_path(self):
        programs, roster = response.proposals()
        self.assertEqual(sum(c["missing"] for c in roster.values()), 1)
        p = stream.profiles()[2]
        tape = stream.tapes(response.IDS[:5])
        cells = ledger.paired(p, tape, programs)
        for name, program in programs.items():
            regular, _ = stream.simulate(p, tape, [program])
            np.testing.assert_array_equal(cells["shared", name]["filled"], regular["filled"][0])
            self.assertFalse(cells["preview", name]["displaced"].any())
            np.testing.assert_array_equal(
                response.clean_lots(cells["shared", name]) >= 461, regular["passed"][0]
            )
