import unittest

from . import factorial, factorial_results as results


class FactorialResultsTests(unittest.TestCase):
    def test_exact_sign_flip_p_matches_combinatorial_tails(self):
        # 4 strictly positive cluster differences: only + + + + and - - - - match |obs| -> 2/16 = 0.125.
        self.assertAlmostEqual(results.sign_flip_p([1.0, 2.0, 3.0, 4.0]), 2 / 16)
        # Symmetric zero-mean vector: all flips have >= 0 -> p = 1.0.
        self.assertAlmostEqual(results.sign_flip_p([1.0, -1.0, 2.0, -2.0]), 1.0)

    def test_telescoping_replay_matches_responsive_env_for_fixed_actions(self):
        ep = factorial.test_episodes()[0]
        calls = [
            {
                "response": (
                    '{"a_lots":2,"b_lots":2,"c_lots":0,"a_agg":1,"b_agg":1,"c_agg":1,"memory_note":"x"}'
                )
            }
            for _ in range(factorial.SPEC["steps"])
        ]
        tele = results.replay_actions_in_responsive(ep, calls)
        env = factorial.MarketEnv(ep, responsive=True)
        for c in calls:
            env.step(factorial.decode_action(c["response"]))
        self.assertEqual(tele, env.summary())
        # Deep control has zero displacement.
        self.assertEqual(
            results.replay_actions_in_responsive(ep, calls, deep=True)["displaced_lots"], 0
        )
