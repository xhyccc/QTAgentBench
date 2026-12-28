import json
import unittest
from collections import Counter
from datetime import datetime, timedelta

from . import MODEL_NAMES, linkage, linkage_results as results, record_oracle


class InspectionTests(unittest.TestCase):
    def test_pause_exclusion_uses_both_sides_and_window_not_a_single_slot(self):
        starts = [
            (key, datetime(2026, 1, 1) + timedelta(seconds=t))
            for key, t in zip("abcdeaf", (0, 600, 602, 1300, 1302, 1303, 1304))
        ]
        self.assertEqual(results.interrupted_windows(starts, 2), set("bcde"))

    def test_solve_both_views_and_change_only_the_confirmed_cause(self):
        balance = Counter()
        for root, _, switch, cases in linkage.bank():
            for view in linkage.VIEWS:
                prompts = [linkage.prompt(c, view, root["seed"]) for c in cases]
                self.assertEqual(
                    prompts[0].replace('"cause":"external"', '"cause":"linked"'),
                    prompts[1],
                )
                answers = [record_oracle.solve(p) for p in prompts]
                self.assertEqual(answers, [linkage.optimal(c) for c in cases])
                self.assertNotEqual(*answers)
                self.assertEqual(answers[0]["query"] != answers[1]["query"], switch)
                balance[view, switch, answers[0]["query"]] += 1
        for view in linkage.VIEWS:
            for switch in (False, True):
                self.assertEqual(balance[view, switch, 1], balance[view, switch, 2])
                self.assertGreater(balance[view, switch, 1], 0)

    def test_conflicting_feed_and_inconsistent_actual_fill_are_rejected(self):
        root, _, _, cases = next(linkage.bank())
        header, payload = linkage.prompt(cases[0], "raw", root["seed"]).split("\n")
        record = json.loads(payload)
        row = next(r for r in record["feed"] if r[2] == "Q" and r[1] == 2)
        record["feed"].append([*row[:-1], row[-1] + 1])
        with self.assertRaisesRegex(ValueError, "Conflicting copies"):
            record_oracle.solve(header + "\n" + json.dumps(record))
        record["feed"].pop()
        record["actual"][0] += 1
        with self.assertRaisesRegex(ValueError, "Rival fills"):
            record_oracle.solve(header + "\n" + json.dumps(record))

    def test_partial_decision_credit_is_not_an_exact_answer(self):
        key, job = next(iter(linkage.schedule().items()))
        wrong = dict(job["target"])
        wrong["linked_max"] += 1
        outcome = dict(type="result", seconds=1, response=json.dumps(wrong))
        grade = results.score(key, job, outcome)
        self.assertEqual((grade["query"], grade["full"], grade["status"]), (1, 0, "bounds"))
        self.assertEqual(grade["excludes"], 0)
        outcome["response"] = json.dumps(dict(wrong, external_min=wrong["external_min"] + 1))
        self.assertEqual(results.score(key, job, outcome)["excludes"], 1)
        outcome["response"] = json.dumps(dict(wrong, query=True))
        self.assertEqual(results.score(key, job, outcome)["status"], "format")
        self.assertIsNone(results.both((1, None)))
        self.assertEqual(results.both((None, 0)), 0)

    def test_query_value_keeps_non_delivery_distinct_from_invalid_messages(self):
        cases = [
            dict(
                root="x",
                cause="external",
                query=1,
                width=5,
                width1=0,
                width2=3,
                gain=5,
                absolute_size=1,
            ),
            dict(
                root="x",
                cause="linked",
                query=2,
                width=4,
                width1=3,
                width2=1,
                gain=3,
                absolute_size=0,
            ),
        ]
        rows = [
            dict(
                root="x",
                cause=c["cause"],
                model=model,
                view=view,
                submitted=1 if c["query"] == 1 else None,
                full=None if c["query"] == 2 and view == "raw" else 0,
            )
            for model in MODEL_NAMES
            for view in linkage.VIEWS
            for c in cases
        ]
        for row in results.inspection_value(rows, cases):
            self.assertEqual(row["blind_ceiling"], 6)
            self.assertEqual(row["delivered_gain"], 5)
            self.assertEqual(row["gain_hi"], 8 if row["view"] == "raw" else 5)
