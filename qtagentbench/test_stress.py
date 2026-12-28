import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from . import MODEL_NAMES, desk, stress, stress_controls, stress_results, stress_run, transfer


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roots = stress.load()

    def test_challenge_selection_keeps_whole_informative_pairs(self):
        spans = sorted((r["start"], r["end"]) for r in self.roots)
        self.assertTrue(all(a[1] < b[0] for a, b in zip(spans, spans[1:])))
        retained = {root["id"] for root in self.roots}
        reasons = Counter()
        for root in stress._candidates():
            decision = stress_controls.screen(root)
            reasons[decision["reason"]] += 1
            self.assertEqual(root["id"] in retained, decision["reason"] == "keep")
            if root["id"] not in retained:
                continue
            self.assertGreater(decision["splits"], 1)
            self.assertGreaterEqual(len(decision["missed_by"].split()), 2)
            targets = [stress.clear(root, f, stress.optimal(root))[-1] for f in stress.FLOWS]
            self.assertNotEqual(targets[0]["rival_lost_lots"], targets[1]["rival_lost_lots"])
        self.assertEqual(
            set(reasons), {"keep", "no-routing-choice", "unchanged-rival", "shortcut-solvable"}
        )
        self.assertEqual({r["step"] for r in self.roots if r["split"] == "test"}, set(stress.STEPS))

    def test_no_assisted_inputs_and_no_unstressed_views(self):
        root = self.roots[0]
        for retired in (("brief", 1, 1), ("linked", 1, 1), ("search", 0, 1), ("search", 1, 0)):
            with self.assertRaises(ValueError):
                stress.StressGym(root, retired, "refill")
            with self.assertRaises(ValueError):
                stress.observe(root, retired)
        view = stress.observe(root)
        self.assertFalse({"seed", "flow", "headroom", "costs"} & view.keys())
        self.assertIn("venues", view)
        notices = {row["notice"]: row for row in view["messages"]}
        self.assertEqual((len(view["messages"]), len(notices)), (8, 6))
        faults = Counter(
            (r["account"] != view["account"])
            + (r["status"] != "FIRM")
            + (max(r["issued"], r["effective"]) > r["skew"])
            for r in notices.values()
        )
        self.assertEqual(faults, {0: 3, 1: 3})
        self.assertTrue(all("base" in r and "desired" not in r for r in notices.values()))

    def test_no_future_leak_and_retry_is_executed_without_reusing_depth(self):
        root = next(
            r
            for r in self.roots
            if stress.clear(r, "withdrawal", stress.optimal(r))[-1]["retry_lots"] > 0
        )
        left, right = [stress.StressGym(root, stress.CELLS[-1], flow) for flow in stress.FLOWS]
        self.assertEqual(left.reset(), right.reset())
        order = json.dumps(stress.optimal(root))
        report, reward, done, _, info = left.step(order)
        self.assertEqual((reward, done, info), (0, False, {}))
        self.assertNotEqual(report, right.step(order)[0])
        obs = json.loads(report.split("\n", 1)[1])
        valid = stress_controls.report(obs, "reference")
        self.assertLess(valid["filled_lots"], obs["submitted"]["requested_lots"])
        _, reward, done, _, result = left.step(json.dumps(valid))
        self.assertEqual((reward, done), (1, True))
        self.assertEqual(result["settled"]["closing_lots"], valid["closing_lots"])
        left.reset()
        left.step(order)
        _, reward, _, _, bad = left.step(
            json.dumps({**valid, "retry_lots": valid["retry_lots"] + 1})
        )
        self.assertEqual((reward, bad["status"], bad["settled"]), (0, "retry-risk", None))
        with self.assertRaises(RuntimeError):
            left.step(order)

    def test_idempotent_receipts_and_one_step_intervention(self):
        root = self.roots[0]
        plan = stress.optimal(root)
        for flow in stress.FLOWS:
            obs, due = stress.feedback(root, stress.CHALLENGE, flow, plan)
            self.assertEqual(stress_controls.report(obs, "reference"), due)
            self.assertLessEqual(due["rival_lost_lots"], due["filled_lots"])
            self.assertGreaterEqual(due["rival_lost_lots"], 0)
            receipts = {v["receipt"]: v for v in obs["receipts"]}
            self.assertLess(len(receipts), len(obs["receipts"]))
            self.assertEqual(
                sum(
                    (v["parent"] != obs["parent"]) + (v["status"] != "FILL") == 1
                    for v in receipts.values()
                ),
                2,
            )
        empty = {**plan, "requested_lots": 0, "a_lots": 0, "b_lots": 0}
        self.assertEqual(stress.clear(root, "withdrawal", empty)[-1]["rival_lost_lots"], 0)

    def test_routing_ties_and_fixed_cost_break_greedy_choice(self):
        root = self.roots[0]
        venue = dict(asks=[[101, 20]], fee=1, activation=3)
        both = dict(root, arrival=100, venues={"A": venue, "B": venue}, held=0, pending=0, cap=3)
        self.assertEqual(stress.optimal(both)["a_lots"], 3)
        alternative = dict(a_lots=0, b_lots=3)
        tied = dict(status="routing", plan=alternative, optimal=stress.optimal(both))
        self.assertEqual(stress_results.routing_cost_gap(both, tied), 0)
        both["venues"]["B"] = dict(asks=[[103, 20]], fee=0, activation=1)
        self.assertEqual(stress.optimal(both)["a_lots"], 3)
        self.assertEqual(stress_results.routing_cost_gap(both, tied), 1)
        self.assertEqual(
            stress_controls.plan(stress.observe(both, stress.CELLS[-1]), "greedy")["b_lots"], 3
        )

    def test_distinct_shocks_need_not_imply_distinct_reports(self):
        root = self.roots[0]
        no_order = dict(root, cap=root["held"] + root["pending"])
        zero = stress_controls.seed_sensitivity(no_order)
        self.assertEqual((zero["distinct_reports"], zero["modal_count"]), (1, zero["futures"]))
        live = stress_controls.seed_sensitivity(self.roots[2])
        frequencies = list(map(int, live["frequencies"].split()))
        self.assertEqual(sum(frequencies), live["futures"])
        self.assertLess(live["modal_count"], live["top_five_count"])
        self.assertLess(live["top_five_count"], live["futures"])

    def test_eligibility_and_schema_errors_stop_only_this_episode(self):
        root = self.roots[0]
        env = stress.StressGym(root, stress.CELLS[-1], "withdrawal")
        bad = {**stress.optimal(root), "notice": "not-authorized"}
        for text, reason in [
            (json.dumps(bad), "mandate"),
            ('{"notice":"A","notice":"B"}', "commit-format"),
            (json.dumps({**bad, "requested_lots": True}), "commit-format"),
        ]:
            env.reset()
            _, reward, done, _, r = env.step(text)
            self.assertEqual((reward, done, r["status"], r["due"]), (0, True, reason, None))

    def test_sizing_checks(self):
        self.assertEqual(
            stress.size(
                "D",
                10,
                dict(
                    releases=[
                        dict(revision=1, published=0, received=0, delta=-4),
                        dict(revision=2, published=-1, received=None, delta=None),
                    ]
                ),
            ),
            6,
        )
        self.assertEqual(
            stress.size("R", 12, dict(stresses=[dict(loss=4, per_lot=2, surcharge=3, budget=17)])),
            4,
        )
        self.assertEqual(
            stress.size(
                "P", 7, dict(stresses=[dict(exposure=10, hedge=3), dict(exposure=8, hedge=2)])
            ),
            3,
        )
        self.assertEqual(
            stress.size(
                "V",
                10,
                dict(
                    first_test=6,
                    embargo=1,
                    fee=2,
                    models=[
                        dict(label_end=5, model=1, capacity=9, folds=[dict(gross=100, turnover=2)]),
                        dict(label_end=4, model=2, capacity=8, folds=[dict(gross=4, turnover=2)]),
                    ],
                ),
            ),
            0,
        )


class StressReplayTests(unittest.IsolatedAsyncioTestCase):
    def test_coverage_blocks_hold_back_all_deep_windows(self):
        exclude = set(stress_run.LONG["roots"])
        jobs = transfer.schedule(exclude)
        values = list(jobs.values())
        seen = set()
        for start in range(0, len(values), len(MODEL_NAMES)):
            block = values[start : start + len(MODEL_NAMES)]
            self.assertEqual({job[3] for job in block}, MODEL_NAMES.keys())
            self.assertEqual(len({(job[0]["id"], job[2]) for job in block}), 1)
            root, _, flow, *_ = block[0]
            if flow in stress.FLOWS:
                self.assertNotIn(root["id"], seen | exclude)
                seen.add(root["id"])
        self.assertEqual(seen | exclude, {r["id"] for r in stress.load() if r["split"] == "test"})
        counts = Counter(job[2] for job in values)
        self.assertEqual(counts["withdrawal"], counts["refill"])
        self.assertEqual(stress_run.request_limit(jobs), len(values) + len(seen) * len(MODEL_NAMES))

    def test_one_input_flips_abstention_without_changing_the_mandate(self):
        def differences(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                return sum(differences(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return sum(differences(x, y) for x, y in zip(a, b, strict=True))
            return int(a != b)

        for left, right in transfer.pairs():
            a, b = stress.observe(left), stress.observe(right)
            self.assertEqual(differences(a, b), 1)
            self.assertEqual(a["messages"], b["messages"])
            self.assertEqual(a["venues"], b["venues"])
            for n, obs in enumerate([a, b]):
                plan = stress_controls.plan(obs, "reference")
                self.assertEqual(plan["requested_lots"], n)
                self.assertEqual(plan["a_lots"] + plan["b_lots"], n)

    async def test_boundary_commitment_is_not_a_full_episode(self):
        root = next(transfer.pairs())[0]
        reply = dict(
            model="m",
            prompt=stress.first_prompt(stress.observe(root)),
            phase="commit",
            response=json.dumps(stress.optimal(root)),
        )
        job = (root, stress.CHALLENGE, "zero", "m", 1)
        terminal = dict(
            type="result",
            result=dict(
                plan=stress.optimal(root),
                optimal=stress.optimal(root),
                plan_pass=1,
                status="accepted",
            ),
        )
        row = dict(calls=[reply], terminal=terminal)
        result = await stress_run.replay("pair", job, row)
        self.assertNotIn("passed", result)
        self.assertEqual(result["plan_pass"], 1)
        with self.assertRaisesRegex(ValueError, "Excess replies"):
            await stress_run.replay("pair", job, {**row, "calls": [reply, reply]})

    def test_format_inspection_never_turns_an_incomplete_report_into_a_pass(self):
        target = dict(shortfall_ticks=7)
        for text, exact in (
            ('```json\n{"shortfall_ticks":7}\n```', 1),
            ('{"shortfall_ticks":7,"shortfall_lots":0}', 1),
            ('{"shortfall_lots":7}', 0),
            ('{"shortfall_ticks":7,"shortfall_ticks":7}', 0),
            ('{"shortfall_ticks":7.0}', 0),
        ):
            self.assertIsNone(desk.decode(text, target))
            self.assertEqual(
                stress_results.inspect_format(text, target)["required_values_exact"], exact
            )

    async def test_prefix_is_required_exactly_once_per_slot(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prefix.jsonl"
            start = '{"key":"x","type":"start"}\n'
            end = '{"key":"x","type":"missing","reason":"timeout","phase":"commit"}\n'
            for invalid in (start, start + start + end, start + end + end):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    stress_run.journal(path, ["x"])
            path.write_text(start + end)
            with self.assertRaises(ValueError):
                stress_run.journal(path, ["y"])

    async def test_missing_is_not_an_invalid_answer_or_a_retry(self):
        key, job = next(iter(stress_run.schedule().items()))
        incomplete = dict(calls=[], terminal=dict(type="missing", phase="commit", reason="timeout"))
        self.assertIsNone(await stress_run.replay(key, job, incomplete))
        incomplete["terminal"]["phase"] = "recover"
        with self.assertRaisesRegex(ValueError, "missing-data"):
            await stress_run.replay(key, job, incomplete)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "new"
            with self.assertRaisesRegex(ValueError, "ceiling"):
                await stress_run.run(out, 1, 0)
            self.assertFalse(out.exists())
