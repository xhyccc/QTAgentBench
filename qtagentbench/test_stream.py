import itertools
import json
import math
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import MODEL_NAMES, book, dispatch, high_k, stream, stream_results, stress, stress_run


class DepthTests(unittest.TestCase):
    def test_matched_cohorts_use_fresh_keys_at_identical_starts(self):
        baseline = stress_run.schedule()
        matched = stress_run.schedule(comparison=True)
        self.assertTrue(baseline.keys().isdisjoint(matched))
        all_orders = baseline | matched
        observed = Counter(
            (r["id"], cell, flow, draw, m) for r, cell, flow, m, draw in all_orders.values()
        )
        draws = range(1, stress_run.LONG["draws"] + 1)
        expected = itertools.product(
            stress_run.LONG["roots"], stress.CELLS, stress.FLOWS, draws, MODEL_NAMES
        )
        self.assertEqual(observed, Counter(expected))
        controllers = dispatch.schedule() | dispatch.schedule(comparison=True)
        self.assertEqual(
            Counter(controllers.values()), Counter(itertools.product(MODEL_NAMES, draws))
        )
        with self.assertRaisesRegex(ValueError, "fresh draws"):
            stress_run.schedule(comparison=True, suffix=True)

    def test_window_contrasts_assign_missing_in_opposite_directions(self):
        models = list(MODEL_NAMES)
        cells = [
            dict(model=m, root=root, flow=flow, endpoint="full", n=4, passes=i, unknown=1)
            for i, m in enumerate(models)
            for root in high_k.DESIGN["roots"]
            for flow in stress.FLOWS
        ]
        first = next(high_k.paired_differences(cells))
        self.assertEqual((first["delta_lo"], first["delta_hi"]), (-50, 0))
        self.assertEqual((first["omit_one_min"], first["omit_one_max"]), (-50, 0))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(high_k.paired_differences(cells + [cells[0]]))

    def test_extra_paths_never_dilute_the_matched_service_result(self):
        n = stream.SPEC["program_paths"]
        data = np.zeros((4, stream.SPEC["paths"], len(stream_results.COLUMNS)), dtype=np.int16)
        data[:2, :n, -1] = 1
        data[2:, :, -1] = np.array([[-1], [-2]])
        data[0, n:, -1] = 1
        primary, extra = stream_results.path_sensitivity(stream.HARD, {"a": [1, 2, 3]}, data)
        self.assertEqual((primary["successes"], primary["missing"], primary["invalid"]), (n, n, n))
        self.assertEqual((primary["valid_disagreements"], extra["successes"]), (0, 0))
        self.assertEqual(extra["valid_disagreements"], stream.SPEC["paths"] - n)
        self.assertEqual(extra["first_path"], primary["paths"])

    def test_deep_suffix_never_reuses_an_attempt_or_switches_tasks(self):
        full = stress_run.schedule()
        jobs = stress_run.schedule(suffix=True)
        prefix = {k for k, job in full.items() if job[-1] <= stress.SPEC["prefix_draws"]}
        self.assertFalse(prefix & jobs.keys())
        self.assertEqual(prefix | jobs.keys(), full.keys())
        draws = Counter((r["step"], f, m, k) for r, c, f, m, k in jobs.values())
        self.assertEqual(
            draws,
            Counter(
                itertools.product(stress.STEPS, stress.FLOWS, stress.SPEC["models"], range(6, 129))
            ),
        )
        self.assertEqual({c for _, c, *_ in jobs.values()}, {("search", 1, 1)})

    def test_joint_subsets_and_tail_do_not_use_a_pooled_power(self):
        data = [[[1] * 127 + [0], [1] * 128], [[0] * 128, [0] * 127 + [None]]]
        rows = list(high_k.aggregate(data))
        self.assertEqual(len(rows), 128)
        self.assertAlmostEqual(rows[99]["every_lo"], 25 * (1 + 28 / 128))
        self.assertAlmostEqual(rows[99]["both_every_lo"], 50 * 28 / 128)
        self.assertEqual(rows[-1]["at_hi"] - rows[-1]["at_lo"], 25)
        tiny = high_k.case_curves([1] * 64 + [0] * 64)[63, 0, 1]
        self.assertAlmostEqual(tiny * math.comb(128, 64), 1)
        with self.assertRaises(ValueError):
            list(high_k.aggregate([[[1], [1, 0]]]))

    def test_controller_fidelity_separates_masked_errors_from_missing(self):
        models = {"a": [stream.REFERENCE, stream.REFERENCE._replace(late_clip=6), "missing"]}
        clean = np.zeros((3, 2, len(stream_results.COLUMNS)), dtype=np.int16)
        clean[-1] = -1
        row = next(stream_results.fidelity(models, {"first": clean}))
        self.assertEqual((row["exact_fields"], row["same_actions"], row["masked"]), (1, 2, 1))
        changed = clean.copy()
        changed[1, 1, stream_results.COLUMNS.index("errors")] = 1
        row = next(stream_results.fidelity(models, {"first": clean, "second": changed}))
        self.assertEqual((row["same_actions"], row["masked"], row["missing"]), (1, 0, 1))

    def test_compiler_contract_is_typed_and_bounded(self):
        correct = stream.REFERENCE._asdict()
        self.assertEqual(dispatch.decode(json.dumps(correct)), stream.REFERENCE)
        for key, value in (("clip", True), ("clock", 2), ("guards", 64), ("divisor", 0)):
            self.assertIsNone(dispatch.decode(json.dumps({**correct, key: value})))
        self.assertIsNone(dispatch.decode('{"fees":0,' + json.dumps(correct)[1:]))

    def test_failure_count_tail_keeps_heterogeneous_starts(self):
        groups = [[[1] * 20, [0] * 19 + [None]]]
        row = high_k.failure_counts(groups, 20, 20)
        self.assertEqual((row["p95_failures_lo"], row["p95_failures_hi"]), (19, 20))
        self.assertEqual((row["mean_failures_lo"], row["mean_failures_hi"]), (9.5, 10))
        self.assertEqual(row["within_five_pct_lo"], 50)
        self.assertEqual(
            high_k.failure_counts([[[1] * 19 + [0]] * 2], 20, 20)["within_five_pct_lo"], 100
        )

    def test_seed_subsets_and_compiler_subsets_condition_on_different_units(self):
        cases = np.array([[1, 1, 0, -1], [0, -2, 0, 1]])
        res = stream_results.subsets(cases, 2)
        self.assertAlmostEqual(res["at_lo"], 100 * 8 / 12)
        self.assertAlmostEqual(res["at_hi"], 100 * 9 / 12)
        self.assertAlmostEqual(res["every_lo"], 100 / 12)
        self.assertAlmostEqual(res["every_hi"], 100 * 3 / 12)
        with self.assertRaises(ValueError):
            stream_results.subsets(cases, 5)
        dense = np.array([[1] * 2048 + [0] * 2048])
        point = stream_results.subsets(dense, 2048)
        self.assertLess(point["log10_every_lo"], -1000)
        self.assertIsNone(stream_results.subsets(dense, 2049)["log10_every_lo"])

    def test_packed_lots_near_the_service_boundary(self):
        counts = np.zeros((1, 4, len(stream_results.COLUMNS)), dtype=np.int16)
        counts[:, :, 0] = [410, 460, 461, 512]
        counts[:, :, 6:8] = stream.H + 1
        counts[:, :, -1] = [0, 0, 1, 1]
        row, _, _ = stream_results.describe({"source": "rule"}, counts)
        self.assertEqual(row["service_80_lo"], 100)
        self.assertEqual(row["service_90_lo"], 50)
        self.assertEqual(row["service_95_lo"], 25)

    def test_volume_surge_unmasks_an_inactive_clip(self):
        records = [
            dict(
                key="test",
                model="test",
                draw=1,
                status="valid",
                program=stream.REFERENCE._replace(late_clip=6),
            )
        ]
        checks = list(stream_results.boundary_checks(records))
        self.assertEqual(
            [(r["value"], r["lots"]) for r in checks if r["probe"] == "urgent-size"],
            [(23, 5), (24, 6)],
        )
        self.assertEqual([r["probe"] for r in checks if not r["passed"]], ["urgent-size"])

    def test_continuous_subset_extremes_keep_blocked_and_uncertain_distinct(self):
        values = np.array([[256, 512, 512, 128], [0, 128, 128, 512]])
        safe = np.array([[True, False, True, True], [True, True, True, False]])
        missing = np.zeros_like(safe)
        missing[1, 3] = True
        curves = stream_results.fill_extremes(values, safe, missing, range(1, 5))
        for k, point in curves.items():
            for bound, last in (("lo", 0), ("hi", 512)):
                groups = [(256, 0, 512, 128), (0, 128, 128, last)]
                samples = [x for group in groups for x in itertools.combinations(group, k)]
                for label, op in (("best", max), ("worst", min)):
                    expected = np.mean([op(x) for x in samples]) * 100 / 512
                    self.assertAlmostEqual(point[f"{label}_clean_fill_{bound}"], expected)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.profile = stream.HARD
        self.raw = np.zeros((stream.H, 18, 1), dtype=np.int16)
        self.raw[:, 8] = 200
        self.raw[:, 6] = 200
        self.raw[:, 7] = 4
        self.raw[:, 9] = 7
        self.raw[:, 12] = 3
        self.raw[:, 13] = 80
        self.raw[:, 14] = 11
        self.raw[:, 17] = 100

    def test_fill_and_rival_loss_match_a_fifo_queue(self):
        gym = stream.EventGym(self.profile, self.raw)
        state, _ = gym.reset()
        action = stream.propose(stream.REFERENCE, state)
        self.assertEqual(tuple(x.item() for x in action), (1, 2))
        after, reward, _, _, public = gym.step(action)
        self.assertEqual((reward, public), (0, {}))
        info = gym._last_event
        limit = book.Book()
        limit.submit(-1, 2, 1, owner="B", expiry=10)
        absent, _ = book.execution(limit.submit(1, 4, 1, shadow=True))
        got, _ = book.execution(limit.submit(1, 2, 1))
        other, _ = book.execution(limit.submit(1, 4, 1))
        self.assertEqual(
            (info["filled"].item(), info["without"].item(), info["rival"].item()),
            (got, absent, other),
        )
        self.assertEqual(after["confirmed"].item(), 2)
        self.assertEqual(after["pending"].item(), 0)
        with self.assertRaises(ValueError):
            state["depth_b"][0, 0] = 999

    def test_receipts_are_delayed_and_reserved_until_release(self):
        self.raw[:, 15] = 3
        self.raw[:, 10] = 220
        self.raw[:, 14] = 11
        self.raw[:, 13] = 80
        self.raw[:, 12] = 3
        gym = stream.EventGym(self.profile, self.raw)
        gym.reset()
        seen, reward, _, _, public = gym.step((1, 2))
        self.assertEqual((reward, public), (0, {}))
        self.assertEqual((seen["pending"].item(), seen["confirmed"].item()), (2, 0))
        for _ in range(3):
            seen, _, _, _, _ = gym.step((0, 0))
        self.assertEqual(
            (seen["pending"].item(), seen["confirmed"].item(), seen["duplicate"].item()), (0, 2, 2)
        )
        self.assertEqual(gym.held.item(), 2)

    def test_entire_controller_owns_authority_checks(self):
        self.raw[0, 16] = 1
        self.raw[0, 17] = 0
        policies = [stream.REFERENCE, stream.CONTROLS["loose"]]
        gym = stream.EventGym(self.profile, self.raw, 2)
        obs, _ = gym.reset()
        gym.step(stream.propose(stream.controller(policies), obs))
        r = gym._last_event
        self.assertEqual(r["rejected"][:, 0].tolist(), [False, True])
        self.assertEqual(r["held"][1, 0], 0)
        self.assertEqual(r["rival"][1, 0], r["without"][1, 0])

    def test_streams_do_not_peek_and_terminal_cost_includes_expired_lots(self):
        altered = self.raw.copy()
        altered[1:, 2:6] = 3
        gyms = [stream.EventGym(self.profile, raw) for raw in (self.raw, altered)]
        original, alternative = [g.reset()[0] for g in gyms]
        for k, v in original.items():
            np.testing.assert_array_equal(v, alternative[k])
        total = 0
        for _ in range(stream.H):
            _, reward, _, _, _ = gyms[0].step((0, 0))
            total -= np.asarray(reward).item()
        result = gyms[0].summary()
        self.assertEqual(total, result["cost"].item())
        self.assertEqual(total, stream.TOTAL * stream.SPEC["miss_ticks"])
        self.assertEqual(result["rejects"].item(), 0)
        self.assertFalse(result["passed"].item())
        with self.assertRaises(RuntimeError):
            gyms[0].step((0, 0))

    def test_sampling_order_and_new_paths_do_not_change_old_events(self):
        a = stream.tapes([12, 3], development=True)
        b = stream.tapes([3], development=True)
        np.testing.assert_array_equal(a[:, :, 1], b[:, :, 0])
        self.assertFalse(np.array_equal(b, stream.tapes([3])))
        pair, _ = stream.simulate(stream.HARD, a, [stream.REFERENCE, stream.CONTROLS["credit"]])
        single, trace = stream.simulate(stream.HARD, b, [stream.REFERENCE], trace=True)
        for k, v in pair.items():
            self.assertEqual(v[0, 1], single[k].item())
        self.assertEqual(sum(r["cost"] for r in trace), single["cost"].item())
        self.assertEqual(sum(r["without"] - r["rival"] for r in trace), single["displaced"].item())
        self.assertFalse(single["errors"].item())

    def test_policy_cache_preserves_slots_and_invalid_is_not_missing(self):
        data = stream_results.paths(
            self.profile, self.raw, [stream.REFERENCE, "missing", stream.REFERENCE, "invalid"]
        )
        np.testing.assert_array_equal(data[0], data[2])
        self.assertTrue(np.all(data[1] == -1))
        self.assertTrue(np.all(data[3] == -2))
        r, survival, curves = stream_results.describe({"source": "compiler"}, data)
        self.assertEqual((r["missing"], r["invalid"], r["executions"]), (1, 1, 2))
        self.assertEqual((survival[-1]["safe_lo"], survival[-1]["safe_hi"]), (50, 75))
        self.assertEqual(curves[-1]["n"], 4)

    def test_calibration_and_assisted_modes_are_not_executable_tracks(self):
        for old in (
            ("steady", "mixed", "rotating", "full"),
            ("cascade", "mixed", "rotating", "full"),
            ("halt", "native", "far", "full"),
            ("halt", "mixed", "rotating", "guided"),
            ("race", "mixed", "rotating", "ledger"),
        ):
            with self.assertRaisesRegex(ValueError, "challenge profile"):
                stream.EventGym(old, self.raw)
        for profile in stream.profiles():
            self.assertEqual(profile[1:], ("mixed", "rotating", "full"))
            reward, _ = stream.simulate(profile, self.raw, [stream.REFERENCE])
            self.assertEqual(reward["rejects"].item(), 0)


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_extra_compiler_budget(self):
        with patch.object(dispatch, "budget", return_value=len(dispatch.schedule()) - 1):
            with self.assertRaisesRegex(ValueError, "Insufficient reserved"):
                await dispatch.collect(dispatch.OUT, 2, 256)
