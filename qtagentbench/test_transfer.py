import unittest

from . import transfer_results


class TransferTests(unittest.TestCase):
    def test_unequal_years_are_resampled_together_not_reweighted(self):
        bounds = transfer_results.annual_bounds(
            [2020, 2021, 2021, 2021], [1, 1, None, 1], [None, 0, 0, 1]
        )
        self.assertEqual((bounds["lo"], bounds["hi"]), (25, 75))
        self.assertEqual((bounds["omit_lo"], bounds["omit_hi"]), (0, 100))
        with self.assertRaises(ValueError):
            transfer_results.annual_bounds([2020, 2021], [1, 0], [1])

    def test_known_failure_precludes_a_joint_pass_even_with_missing_twin(self):
        left = dict(
            model="m",
            root="pair",
            step="V",
            flow="zero",
            plan_pass=0,
            result=dict(
                optimal=dict(requested_lots=0), plan=dict(requested_lots=1), status="over-mandate"
            ),
        )
        right = dict(left, flow="one", plan_pass=None, result=None)
        self.assertEqual(next(transfer_results.matched_boundaries([left, right]))["joint"], 0)
        left.update(
            plan_pass=1,
            result=dict(
                optimal=dict(requested_lots=0), plan=dict(requested_lots=0), status="accepted"
            ),
        )
        self.assertIsNone(next(transfer_results.matched_boundaries([left, right]))["joint"])
        with self.assertRaises(ValueError):
            list(transfer_results.matched_boundaries([left, left]))
        with self.assertRaises(ValueError):
            list(transfer_results.matched_boundaries([right]))
