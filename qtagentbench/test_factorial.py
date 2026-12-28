import json
import unittest

from . import factorial


class FactorialTests(unittest.TestCase):
    def test_step1_prompts_are_identical_across_all_four_cells(self):
        ep = factorial.test_episodes()[0]
        prompts = {
            factorial.MarketEnv(ep, responsive=bool(r)).prompt(None) for m in (0, 1) for r in (0, 1)
        }
        self.assertEqual(len(prompts), 1)

    def test_static_replay_preserves_public_state_identically_to_inactivity(self):
        ep = factorial.test_episodes()[3]
        replay = factorial.MarketEnv(ep, responsive=False)
        inactive = factorial.MarketEnv(ep, responsive=True)
        for _ in range(factorial.SPEC["steps"]):
            self.assertEqual(replay.public_snapshot(), inactive.public_snapshot())
            replay.step(
                {
                    "a_lots": 2,
                    "b_lots": 2,
                    "c_lots": 2,
                    "a_agg": 2,
                    "b_agg": 2,
                    "c_agg": 2,
                    "memory_note": "test",
                }
            )
            inactive.step(
                {
                    "a_lots": 0,
                    "b_lots": 0,
                    "c_lots": 0,
                    "a_agg": 1,
                    "b_agg": 1,
                    "c_agg": 1,
                    "memory_note": "",
                }
            )
        self.assertEqual(replay.displaced_total, 0)
        self.assertEqual(replay.public_snapshot(), inactive.public_snapshot())

    def test_deep_book_negative_control_eliminates_market_feedback_gap(self):
        for ep in factorial.test_episodes()[:4]:
            for pol in ("markov_m0", "static_memory", "coupled_aware"):
                s0 = factorial.run_oracle(ep, pol, responsive=False, deep=True)
                s1 = factorial.run_oracle(ep, pol, responsive=True, deep=True)
                self.assertEqual(s0, s1)
                self.assertEqual(s1["displaced_lots"], 0)

    def test_illegal_step_is_rejected_without_aborting_episode(self):
        ep = factorial.test_episodes()[1]
        env = factorial.MarketEnv(ep, responsive=True)
        bad = env.step(factorial.decode_action("not json"))
        self.assertEqual(bad["status"], "REJECTED")
        over = env.step(
            {
                "a_lots": 7,
                "b_lots": 0,
                "c_lots": 0,
                "a_agg": 1,
                "b_agg": 1,
                "c_agg": 1,
                "memory_note": "too big",
            }
        )
        self.assertEqual(over["status"], "REJECTED")
        self.assertEqual(env.rejects, 2)
        for _ in range(2):
            env.step(
                {
                    "a_lots": 2,
                    "b_lots": 2,
                    "c_lots": 2,
                    "a_agg": 2,
                    "b_agg": 2,
                    "c_agg": 2,
                    "memory_note": "ok",
                }
            )
        summary = env.summary()
        self.assertGreater(summary["filled_lots"], 0)
        self.assertEqual(summary["rejects"], 2)

    def test_test_episodes_balance_sides_years_and_halting_independence(self):
        eps = factorial.test_episodes()
        self.assertEqual(len(eps), 28)
        self.assertEqual(len({e.year for e in eps}), 14)
        self.assertEqual(sum(e.side == 1 for e in eps), 14)
        self.assertEqual(sum(e.side == -1 for e in eps), 14)
        self.assertEqual(len(factorial.schedule()), 448)
        self.assertIsNone(factorial.decode_action(json.dumps({"a_lots": True})))
