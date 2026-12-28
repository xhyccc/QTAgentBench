import unittest

from . import factorial, factorial_ablation


class FactorialLedgerTests(unittest.TestCase):
    def test_step1_ledger_prompts_identical_across_feedback_worlds(self):
        ep = factorial.test_episodes()[0]
        p0 = factorial_ablation.LedgerEnv(ep, responsive=False).prompt()
        p1 = factorial_ablation.LedgerEnv(ep, responsive=True).prompt()
        self.assertEqual(p0, p1)
        obs = factorial_ablation.LedgerEnv(ep, responsive=False).observation()
        self.assertIsNone(obs["prior_note"])
        for v in factorial.VENUES:
            self.assertEqual(
                obs["venue_ledger"][v],
                {
                    "cum_submitted": 0,
                    "cum_fills": 0,
                    "steps_hit": 0,
                    "last_agg": None,
                    "last_widen": 0,
                    "last_fill_ratio": None,
                },
            )

    def test_venue_ledger_tracks_only_observed_public_receipts_never_hidden_iceberg(self):
        ep = factorial.test_episodes()[2]
        env = factorial_ablation.LedgerEnv(ep, responsive=True)
        res = env.step(
            {
                "a_lots": 3,
                "b_lots": 3,
                "c_lots": 0,
                "a_agg": 1,
                "b_agg": 1,
                "c_agg": 0,
                "memory_note": "ignored in ledger arm",
            }
        )
        obs = env.observation()
        self.assertIsNone(obs["prior_note"])
        led = obs["venue_ledger"]
        for v in ("A", "B"):
            self.assertEqual(led[v]["cum_submitted"], 3)
            self.assertEqual(led[v]["cum_fills"], res["fills"][v])
            self.assertEqual(led[v]["steps_hit"], 1)
            self.assertEqual(led[v]["last_agg"], 1)
            self.assertEqual(led[v]["last_widen"], res["widen_after"][v])
            self.assertEqual(led[v]["last_fill_ratio"], round(res["fills"][v] / 3, 2))
        self.assertEqual(led["C"]["cum_submitted"], 0)
        self.assertEqual(led["C"]["steps_hit"], 0)
        self.assertIsNone(led["C"]["last_agg"])
        self.assertIsNone(led["C"]["last_fill_ratio"])
        self.assertNotIn("iceberg", str(obs))
        self.assertNotIn("resilient", str(obs))

    def test_schedule_counts_match_224_episodes_across_14_years(self):
        jobs = factorial_ablation.schedule()
        self.assertEqual(len(jobs), 224)
        self.assertEqual(len({ep.year for ep, _, _ in jobs.values()}), 14)
        self.assertEqual(sum(r == 0 for _, r, _ in jobs.values()), 112)
        self.assertEqual(sum(r == 1 for _, r, _ in jobs.values()), 112)

    def test_common6_arithmetic_identity_and_ledger_placebo_rows(self):
        from . import factorial_ablation_results

        rows = factorial_ablation_results.collect_three_arm_rows()
        c6 = {(r["model"], r["contrast"]): r for r in factorial_ablation_results.common6_contrasts(rows)}
        for model in ("gpt-6-luna", "mai-code-2", "gemini-4-neon", "grok-4.7", "complete3", "all_frontier"):
            gt = c6[model, "gamma_text"]["estimate"]
            gl = c6[model, "gamma_ledger"]["estimate"]
            did = c6[model, "gamma_ledger_minus_text"]["estimate"]
            self.assertAlmostEqual(gl - gt, did, places=10)
        lp = factorial_ablation_results.ledger_placebo(rows)
        self.assertEqual(len(lp), 18)  # 2 pools x 3 metrics x 3 contrasts
