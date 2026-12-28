import unittest

import numpy as np

from . import ledger, stream


class LedgerTests(unittest.TestCase):
    def test_private_preview_preserves_the_external_book_not_the_traders_account(self):
        profile = stream.profiles()[0]
        innovations = stream.tapes([5120, 5121])
        cells = ledger.paired(profile, innovations)
        ordinary, _ = stream.simulate(profile, innovations, [stream.REFERENCE])
        for field, values in cells["shared", "both"].items():
            np.testing.assert_array_equal(values, ordinary[field][0])
        for rule in ledger.RULES:
            self.assertTrue(cells["preview", rule]["filled"].all())
            self.assertFalse(cells["preview", rule]["displaced"].any())
        self.assertTrue(cells["shared", "both"]["displaced"].any())

    def test_interaction_is_a_paired_contrast_not_the_sum_of_two_faults(self):
        cells = {
            (world, rule): {"filled": value}
            for world, amounts in (
                ("preview", [3, 5, 6, 10]),
                ("shared", [2, 4, 5, 7]),
            )
            for rule, value in zip(ledger.RULES, amounts, strict=True)
        }
        effects = dict(ledger.contrasts(cells))
        self.assertEqual(effects["both_vs_neither"], (7, 5, -2))
        self.assertEqual(effects["interaction"], (2, 0, -2))
