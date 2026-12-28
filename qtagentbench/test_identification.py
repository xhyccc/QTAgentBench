import json
import math
import unittest
from itertools import product

from . import (
    MODEL_NAMES,
    disclosure,
    disclosure_results,
    disclosure_retry,
    identification as audit,
    metrics,
    stress,
)


class IdentificationTests(unittest.TestCase):
    def test_retry_only_repeats_the_timed_out_grok_high_requests_in_original_order(self):
        jobs = disclosure.schedule()
        _, original = disclosure.read(disclosure.OUT, jobs)
        retry = disclosure_retry.schedule()
        expected = [
            key
            for key, r in original.items()
            if r["status"] == "timeout" and r["model"] == "grok-4.7" and r["effort"] == "high"
        ]
        self.assertEqual(list(retry), expected)
        self.assertTrue(all(retry[k] == jobs[k] for k in expected))

    def test_deadlines_distinguish_late_answers_from_errors_and_unknowns(self):
        rows = [
            dict(role="point", view="receipts", seconds=t, passed=p, outcome=o)
            for t, p, o in ((120, 1, "exact"), (120.01, 0, "format"), (None, None, "missing"))
        ]
        short, longer, *_ = [
            (r["exact"], r["incorrect"], r["unresolved"], r["median_seconds_returned"])
            for r in disclosure_results.deadline_counts(rows)
            if r["role"] == "all"
        ]
        self.assertEqual(short, (1, 0, 2, 120))
        self.assertEqual(longer[:3], (1, 1, 1))
        self.assertAlmostEqual(longer[-1], 120.005)

    def test_paired_retry_does_not_infer_a_missing_answer_or_pair_across_starts(self):
        own = dict(root="a", pair="p", role="point", view="receipts", passed=1)
        rival = dict(own, view="rival", passed=None)
        (result,) = disclosure_results.retry_pairs([rival, own])
        self.assertEqual((result["gain_lo"], result["gain_hi"]), (-1, 0))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            list(disclosure_results.retry_pairs([own, dict(rival, root="b")]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(disclosure_results.retry_pairs([own, rival, rival]))

    def test_matched_disclosure_changes_only_realized_rival_fills(self):
        pairs = {}
        for job in disclosure.schedule().values():
            key = (job["root"], job["flow"])
            view = json.loads(job["prompt"].split("\n", 1)[1])
            if job["view"] == "rival":
                self.assertEqual(len(view["execution"].pop("rival_filled")), 2)
                self.assertEqual(job["target"]["min_lots"], job["target"]["max_lots"])
            else:
                self.assertEqual(
                    job["role"] == "ambiguous",
                    job["target"]["min_lots"] != job["target"]["max_lots"],
                )
            self.assertNotIn("rival_filled", view["execution"])
            self.assertEqual(pairs.setdefault(key, view), view)
        self.assertEqual(len(pairs), 2 * disclosure.SPEC["pairs"])

    def test_contrast_pairs_unknown_extremes_in_the_correct_direction(self):
        difference = disclosure_results.difference
        self.assertEqual(difference((0, 1), (1, 1)), (-1, 0))
        self.assertEqual(difference((-1, 0), (-1, 1)), (-2, 1))
        case = dict(min_lots=1, max_lots=2, passed=0)
        for a, b, outcome in [
            (1, 1, "false_point"),
            (1, 3, "loose"),
            (2, 3, "excludes"),
            (2, 1, "invalid_range"),
            (None, None, "format"),
        ]:
            self.assertEqual(
                disclosure_results.classify(dict(**case, answer_min=a, answer_max=b)), outcome
            )

    def test_correctly_recognizing_uncertainty_is_not_an_exact_certificate(self):
        case = dict(passed=0, min_lots=1, max_lots=2, answer_min=2, answer_max=3)
        self.assertEqual(disclosure_results.recognizes(case), 1)
        self.assertEqual(disclosure_results.classify(case), "excludes")
        self.assertEqual(disclosure_results.recognizes(dict(case, answer_max=2)), 0)
        self.assertEqual(
            disclosure_results.recognizes(dict(case, answer_min=None, answer_max=None)), 0
        )
        self.assertIsNone(disclosure_results.recognizes(dict(case, passed=None)))

    def test_same_private_receipts_different_externality(self):
        root = next(r for r in stress.load() if r["id"] == "2009-0-D")
        ticket = audit.ticket_for(root, "refill")
        self.assertNotIn("queues", ticket["execution"])
        self.assertNotIn("seed", json.loads(audit.prompt(ticket).split("\n")[1]))
        choices = {w.supply: w for w in audit.compatible(ticket)}
        a, b = choices[(2, 2)], choices[(3, 2)]
        self.assertEqual(a.fills, b.fills)
        self.assertEqual((a.loss, b.loss), (3, 2))
        self.assertFalse(audit.grade(ticket, '{"min_lots":3,"max_lots":3}'))
        self.assertTrue(
            audit.grade(
                audit.ticket_for(root, "refill", public=True), '{"min_lots":3,"max_lots":3}'
            )
        )

    def test_fill_identity_includes_depleted_and_nonbinding_limits(self):
        for depth, own, rival in product(range(6), repeat=3):
            filled = min(own, depth)
            done = min(rival, depth - filled)
            self.assertEqual(audit.rival_loss([filled], [rival], [done]), min(depth, rival) - done)
        with self.assertRaises(ValueError):
            audit.rival_loss([3], [2], [3])

    def test_pooled_rival_fills_can_mask_a_loss_even_when_the_archived_case_is_unique(self):
        root = next(r for r in stress.load() if r["id"] == "2015-0-R")
        ticket = audit.ticket_for(root, "withdrawal")
        choices = {w.supply: w for w in audit.worlds(ticket)}
        a, b = choices[(3, 4)], choices[(4, 3)]
        self.assertEqual(a.fills, b.fills)
        self.assertEqual(sum(a.rival), sum(b.rival))
        self.assertNotEqual(a.loss, b.loss)
        rows = {r["view"]: r for r in disclosure_results.resolution(root, "withdrawal", True)}
        total = rows["total"]
        self.assertEqual(total["observed_min"], total["observed_max"])
        self.assertGreater(total["ambiguous_classes"], 0)
        self.assertEqual(rows["both"]["ambiguous_classes"], 0)

    def test_venue_fills_are_not_a_pooled_supply_and_no_trade_is_a_null(self):
        self.assertEqual(audit.rival_loss([4, 0], [1, 5], [1, 0]), 0)
        root = next(r for r in stress._candidates() if stress.optimal(r)["requested_lots"] == 0)
        for flow in stress.FLOWS:
            ticket = audit.ticket_for(root, flow)
            self.assertEqual(audit.bounds(ticket), dict(min_lots=0, max_lots=0))
            ticket["execution"]["rival_filled"] = [100, 100]
            with self.assertRaisesRegex(ValueError, "No allowed supply"):
                audit.bounds(ticket)

    def test_diagnostics_sensitivity_specificity_youden_j_and_complete_high_contrast(self):
        pairs = [f"p{i:02d}" for i in range(disclosure.SPEC["pairs"])]
        rows = []
        for idx, pair in enumerate(pairs):
            for role, model, effort, view in product(
                disclosure_results.ROLES, MODEL_NAMES, disclosure_results.EFFORTS, disclosure_results.VIEWS
            ):
                min_lots, max_lots = (1, 3) if (role == "ambiguous" and view == "receipts") else (2, 2)
                if model == "grok-4.7" and effort == "high":
                    passed, a_min, a_max = None, None, None
                elif model == "gpt-6-luna":
                    # Always guesses point answers -> sensitivity = 0, specificity = 1, J = 0
                    passed = int(role == "point" or view == "rival")
                    a_min, a_max = (2, 2)
                elif model == "mai-code-2":
                    # At low: always point; at high: recognizes all ambiguous cases (100% pass!)
                    if effort == "high":
                        passed, a_min, a_max = 1, min_lots, max_lots
                    else:
                        passed = int(role == "point" or view == "rival")
                        a_min, a_max = (2, 2)
                else:
                    # gemini-4-neon and grok-4.7 (low): perfect
                    passed, a_min, a_max = 1, min_lots, max_lots
                row = dict(
                    pair=pair,
                    role=role,
                    model=model,
                    effort=effort,
                    view=view,
                    min_lots=min_lots,
                    max_lots=max_lots,
                    passed=passed,
                    answer_min=a_min,
                    answer_max=a_max,
                )
                row["outcome"] = disclosure_results.classify(row)
                row["recognized"] = disclosure_results.recognizes(row)
                row["delivered"] = int(passed == 1)
                rows.append(row)

        diag = {
            (r["kind"], r["model"], r["effort"], r["role"], r["view"], r["metric"]): r
            for r in disclosure_results.diagnostics(rows)
        }
        # Point-only guesser (gpt-6-luna): sens = 0, spec = 1, Youden J = 0
        self.assertEqual(diag["recognition", "gpt-6-luna", "low", "ambiguous", "receipts", "sensitivity"]["returned_value"], 0.0)
        self.assertEqual(diag["recognition", "gpt-6-luna", "low", "point", "receipts", "specificity"]["returned_value"], 1.0)
        self.assertEqual(diag["recognition", "gpt-6-luna", "low", "both", "receipts", "youden_j"]["returned_value"], 0.0)
        # Missing grok-4.7 high: returned_value is None, J bounds = [-1, 1]
        grok_j = diag["recognition", "grok-4.7", "high", "both", "receipts", "youden_j"]
        self.assertIsNone(grok_j["returned_value"])
        self.assertEqual((grok_j["lo"], grok_j["hi"]), (-1.0, 1.0))
        # 3-model complete_high effort contrast on ambiguous receipts: exact +100/3 pp (+33.33 pp)
        ch = diag["effort_contrast", "complete_high", "high-minus-low", "ambiguous", "receipts", "passed_pp"]
        self.assertAlmostEqual(ch["lo"], 100.0 / 3, places=9)
        self.assertAlmostEqual(ch["hi"], 100.0 / 3, places=9)
        self.assertAlmostEqual(ch["returned_value"], 100.0 / 3, places=9)
        self.assertEqual(ch["missing"], 0)
        self.assertAlmostEqual(ch["exact_p_lo"], 2 / (2**13), places=12)
        # 4-model all contrast includes Grok missingness: [0, +25] pp vs [-100, 0] for Grok
        all4 = diag["effort_contrast", "all", "high-minus-low", "ambiguous", "receipts", "passed_pp"]
        self.assertAlmostEqual(all4["lo"], 0.0, places=9)
        self.assertAlmostEqual(all4["hi"], 25.0, places=9)
        self.assertEqual(all4["missing"], 13)


class MetricsTests(unittest.TestCase):
    def test_exact_sign_flip_p_matches_exact_enumeration_and_validates_bounds(self):
        self.assertEqual(metrics.exact_sign_flip_p([1, 1, 1, 1]), 2 / 16)
        self.assertEqual(metrics.exact_sign_flip_p([-2, -2, -2]), 2 / 8)
        self.assertEqual(metrics.exact_sign_flip_p([0, 0, 0]), 1.0)
        self.assertEqual(metrics.exact_sign_flip_p([1, -1]), 1.0)
        self.assertEqual(metrics.exact_sign_flip_p([2, 2]), 0.5)
        self.assertEqual(metrics.exact_sign_flip_p(range(1, 19)), 2 / (2**18))
        for bad in ([1.0], list(range(19)), [1.0, float("nan")], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                metrics.exact_sign_flip_p(bad)

    def test_clopper_pearson_exact_binomial_tails_and_endpoints(self):
        lo0, hi0 = metrics.clopper_pearson(0, 10, alpha=0.05)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 100.0 * (1.0 - 0.025**0.1), places=10)
        lo10, hi10 = metrics.clopper_pearson(10, 10, alpha=0.05)
        self.assertAlmostEqual(lo10, 100.0 * (0.025**0.1), places=10)
        self.assertEqual(hi10, 100.0)
        lo5, hi5 = metrics.clopper_pearson(5, 10, alpha=0.05)
        self.assertAlmostEqual(lo5 + hi5, 100.0, places=10)
        for n, k in ((13, 2), (26, 7), (52, 27)):
            lo, hi = metrics.clopper_pearson(k, n, alpha=0.05)
            p_lo, p_hi = lo / 100.0, hi / 100.0
            upper_tail = sum(math.comb(n, i) * (p_lo**i) * ((1 - p_lo) ** (n - i)) for i in range(k, n + 1))
            lower_tail = sum(math.comb(n, i) * (p_hi**i) * ((1 - p_hi) ** (n - i)) for i in range(0, k + 1))
            self.assertAlmostEqual(upper_tail, 0.025, places=10)
            self.assertAlmostEqual(lower_tail, 0.025, places=10)
        for args in ((-1, 10), (11, 10), (0, 0), (True, 10), (1.5, 10)):
            with self.assertRaises(ValueError):
                metrics.clopper_pearson(*args)
        for bad_alpha in (0.0, 1.0, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                metrics.clopper_pearson(1, 10, alpha=bad_alpha)

