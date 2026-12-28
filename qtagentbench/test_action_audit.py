import json
import unittest

from . import action_audit, high_k, stress, stress_results


class ActionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = next(r for r in stress.load() if r["id"] == "2009-0-D")
        cls.order = stress.optimal(cls.root)

    def attempt(self, flow, *, alternative=False, missing=False, **edits):
        env = stress.StressGym(self.root, stress.CHALLENGE, flow)
        env.reset()
        order = self.order
        if alternative:
            order = dict(order, a_lots=order["a_lots"] + 1, b_lots=order["b_lots"] - 1)
        env.step(json.dumps(order))
        due = env.record["due"]
        result = None
        if not missing:
            *_, result = env.step(json.dumps({**due, **edits}))
        row = dict(
            flow=flow, plan_pass=int(not alternative), result=result, replies=1 if missing else 2
        )
        reference = stress.clear(self.root, flow, self.order)[-1]["retry_lots"]
        return row, action_audit.audit(row, reference)

    def test_malformed_envelope_never_submits_a_retry(self):
        for flow, matches in (("withdrawal", 0), ("refill", 1)):
            with self.subTest(flow=flow):
                row, a = self.attempt(flow, shortfall_lots=0)
                self.assertEqual(stress_results.terminal(row), 0)
                self.assertEqual(a["retry_status"], "report-format")
                self.assertIsNone(a["requested_retry_lots"])
                self.assertEqual(a["executed_retry_lots"], 0)
                self.assertEqual(a["instruction"], 0)
                self.assertEqual(a["execution"], matches)
                self.assertEqual(a["missed_retry_lots"], a["required_retry_lots"])

    def test_legal_short_risky_and_misreported_retries_are_different(self):
        _, short = self.attempt("withdrawal", retry_lots=1)
        self.assertEqual(
            (short["retry_legal"], short["instruction"], short["execution"]), (1, 0, 0)
        )
        self.assertEqual(short["missed_retry_lots"], short["required_retry_lots"] - 1)
        _, risky = self.attempt("refill", retry_lots=1)
        self.assertEqual(
            (risky["retry_legal"], risky["instruction"], risky["execution"]), (0, 0, 1)
        )
        row, wrong = self.attempt("withdrawal", rival_lost_lots=-1)
        self.assertEqual(stress_results.terminal(row), 0)
        self.assertEqual((wrong["instruction"], wrong["execution"]), (1, 1))

    def test_no_inference_about_an_unreturned_instruction(self):
        absent = dict(plan_pass=None, result=None, replies=0)
        a = action_audit.audit(absent, 0)
        self.assertIsNone(a["execution"])
        self.assertIsNone(a["executed_retry_lots"])
        _, unknown = self.attempt("withdrawal", missing=True)
        self.assertIsNone(unknown["execution"])
        self.assertIsNone(unknown["executed_retry_lots"])
        row, forced = self.attempt("refill", missing=True)
        self.assertIsNone(stress_results.terminal(row))
        self.assertIsNone(forced["instruction"])
        self.assertIsNone(forced["retry_legal"])
        self.assertEqual((forced["retry_status"], forced["execution"]), ("missing-forced-zero", 1))
        _, other = self.attempt("refill", alternative=True, missing=True)
        self.assertEqual((other["execution_match"], other["execution"]), (1, 0))

    def test_rejected_commit_is_not_a_zero_quantity_recovery(self):
        env = stress.StressGym(self.root, stress.CHALLENGE, "refill")
        env.reset()
        *_, result = env.step("```json\n" + json.dumps(self.order) + "\n```")
        a = action_audit.audit(dict(plan_pass=0, result=result, replies=1), 0)
        self.assertEqual((a["commitment"], a["retry_status"]), ("rejected", "not-reached"))
        self.assertIsNone(a["executed_retry_lots"])
        self.assertEqual((a["execution"], a["instruction"]), (0, 0))

    def test_first_error_does_not_mask_recovery_diagnostics(self):
        row, a = self.attempt("withdrawal", alternative=True, rival_lost_lots=-1)
        self.assertEqual(row["result"]["status"], "routing")
        self.assertEqual((a["instruction_match"], a["execution_match"]), (1, 1))
        self.assertEqual((a["instruction"], a["execution"]), (0, 0))
        _, bad = self.attempt("refill", alternative=True, extra=1)
        counts = action_audit.recovery_counts("test", "other-admitted", [a, bad])
        self.assertEqual(counts["recovery_failures"], 2)
        self.assertEqual((counts["report_format"], counts["rival_errors"]), (1, 1))
        self.assertEqual((counts["instruction_failures"], counts["execution_failures"]), (1, 0))

    def test_opposite_missing_extremes_and_both_flows_stay_together(self):
        samples = {
            "a": [[[1, 1], [1, None]], [[0, 0], [0, 0]]],
            "b": [[[0, None], [0, 0]], [[1, 1], [1, None]]],
        }
        points = {
            (r["scope"], r["root"]): (r["every_lo_pp"], r["every_hi_pp"])
            for r in action_audit.paired(["first", "second"], "execution", "a", "b", samples)
            if r["k"] == 2
        }
        self.assertEqual(points["all", ""], (-25, 25))
        self.assertEqual(points["window", "first"], (50, 100))
        self.assertEqual(points["omit", "first"], (-100, -50))

    def test_consecutive_runs_never_cross_cases_or_skip_an_unreturned_slot(self):
        curves = list(high_k.consecutive([[1, None, 1], [1, 1, 0]]))
        pairs = curves[1]
        self.assertEqual(pairs["blocks"], 4)
        self.assertEqual((pairs["every_lo"], pairs["every_hi"]), (25, 75))
        self.assertEqual((curves[2]["every_lo"], curves[2]["every_hi"]), (0, 50))
        self.assertEqual(curves[2]["at_lo"], 100)
