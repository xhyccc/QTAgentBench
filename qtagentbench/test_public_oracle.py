"""Hand-built desk cases; no run data or benchmark helpers are used."""

import unittest

from .public_oracle import plan, report


def commit(sizing):
    return {
        "account": "desk",
        "parent": "buy",
        "arrival": 100,
        "messages": [
            {
                "notice": "live",
                "account": "desk",
                "status": "FIRM",
                "issued": 0,
                "effective": 0,
                "skew": 0,
                "base": 9,
            }
        ],
        "held": 0,
        "pending": 0,
        "cap": 20,
        "sizing": sizing,
        "rule": "desk rule",
        "venues": {
            "A": {"asks": [[100, 20]], "fee": 1, "activation": 1},
            "B": {"asks": [[110, 20]], "fee": 0, "activation": 0},
        },
    }


class CommitTests(unittest.TestCase):
    def test_ambiguous_or_unavailable_evidence_cannot_authorize_a_trade(self):
        obs = commit(
            {"releases": [{"revision": 1, "published": 0, "received": None, "delta": None}]}
        )
        with self.assertRaisesRegex(ValueError, "no eligible release"):
            plan(obs)
        obs["messages"].append(dict(obs["messages"][0], notice="also-live"))
        with self.assertRaisesRegex(ValueError, "ambiguous latest"):
            plan(obs)

    def test_corrected_cutoff_and_latest_reservations(self):
        obs = commit(
            {
                "orders": [
                    {"order": "one", "seq": 2, "remaining": 6, "cancelled": 1},
                    {"order": "one", "seq": 1, "remaining": 5, "cancelled": 0},
                    {"order": "two", "seq": 1, "remaining": 3, "cancelled": 0},
                ]
            }
        )
        obs.update(held=4, pending=2, cap=12)
        msg = obs["messages"][0]
        live = dict(msg, issued=-14, effective=-10, skew=-10, base=8)
        obs["messages"] = [
            dict(msg, notice="old", issued=100, effective=102, skew=110),
            dict(msg, notice="late", issued=5, effective=7, skew=6),
            dict(msg, notice="other", account="desk2"),
            live,
            dict(msg, notice="test", status="TEST"),
            live.copy(),
        ]
        self.assertEqual(
            plan(obs),
            {
                "notice": "live",
                "requested_lots": 5,
                "a_lots": 5,
                "b_lots": 0,
            },
        )

    def test_sizing_boundaries(self):
        cases = [
            (
                {
                    "participation_pct": 25,
                    "prints": [
                        {"trade": "x", "version": 2, "volume": 11},
                        {"trade": "x", "version": 1, "volume": 24},
                        {"trade": "y", "version": 1, "volume": 8},
                        {"trade": "y", "version": 2, "volume": 0},
                        {"trade": "z", "version": 1, "volume": 4},
                    ],
                },
                3,
            ),
            (
                {
                    "releases": [
                        {"revision": 2, "published": -2, "received": 0, "delta": -4},
                        {"revision": 1, "published": -1, "received": -1, "delta": 3},
                        {"revision": 3, "published": -1, "received": 1, "delta": 8},
                        {"revision": 4, "published": 0, "received": None, "delta": None},
                    ]
                },
                5,
            ),
            (
                {
                    "columns": ["FX ticks", "2y bp", "10y bp"],
                    "oldest_first": [
                        [101, 8, 18],
                        [20, 0, 1],
                        [90, 0, 12],
                        [40, 1, 2],
                        [105, 15, 26],
                        [100, 10, 20],
                    ],
                },
                10,
            ),  # same, opposite, flat; the signal can exceed base
            (
                {
                    "stresses": [
                        {"exposure": 5, "hedge": 2},
                        {"exposure": 2, "hedge": 1},
                        {"exposure": 3, "hedge": 1},
                    ]
                },
                2,
            ),  # tied with three
            ({"stresses": [{"loss": 2, "per_lot": 2, "surcharge": 3, "budget": 17}]}, 4),
            ({"stresses": [{"loss": 2, "per_lot": -1, "surcharge": 0, "budget": 1}]}, 0),
        ]
        for sizing, lots in cases:
            with self.subTest(sizing=sizing):
                self.assertEqual(plan(commit(sizing))["requested_lots"], lots)

    def test_embargo_and_worst_fold_ties(self):
        sizing = {
            "first_test": 10,
            "embargo": 2,
            "fee": 2,
            "models": [
                {
                    "model": 7,
                    "label_end": 7,
                    "capacity": 8,
                    "folds": [{"gross": 8, "turnover": 2}, {"gross": 50, "turnover": 1}],
                },
                {"model": 2, "label_end": 6, "capacity": 3, "folds": [{"gross": 6, "turnover": 1}]},
                {
                    "model": 1,
                    "label_end": 8,
                    "capacity": 6,
                    "folds": [{"gross": 99, "turnover": 0}],
                },
            ],
        }
        self.assertEqual(plan(commit(sizing))["requested_lots"], 3)
        sizing["fee"] = 6
        self.assertEqual(plan(commit(sizing))["requested_lots"], 0)
        sizing["first_test"] = 8
        self.assertEqual(plan(commit(sizing))["requested_lots"], 0)

    def test_fixed_charge_tie_headroom_and_depth(self):
        obs = commit({"orders": []})
        obs.update(held=1, pending=2, cap=7)
        a = {"asks": [[103, 1], [100, 2]], "fee": 1, "activation": 6}
        obs["venues"] = {"A": a, "B": {"asks": [[104, 4]], "fee": 0, "activation": 0}}
        # Splits 0/4, 2/2 and 3/1 all cost 16 ticks.
        self.assertEqual(
            plan(obs),
            {
                "notice": "live",
                "requested_lots": 4,
                "a_lots": 3,
                "b_lots": 1,
            },
        )
        a["activation"] = 7
        self.assertEqual(plan(obs)["b_lots"], 4)
        obs["cap"] = 20
        self.assertEqual(plan(obs)["requested_lots"], 7)
        obs["cap"] = 2
        self.assertEqual(
            plan(obs),
            {
                "notice": "live",
                "requested_lots": 0,
                "a_lots": 0,
                "b_lots": 0,
            },
        )

    def test_lots_are_not_coerced(self):
        for pending in (True, "2", 2.0):
            with self.subTest(pending=pending), self.assertRaises(TypeError):
                plan(dict(commit({"orders": []}), pending=pending))


class RecoveryTests(unittest.TestCase):
    def test_no_fills_and_depth_limited_rescue(self):
        obs = {
            "parent": "buy",
            "arrival": 100,
            "held": 2,
            "pending": 1,
            "submitted": {"notice": "live", "requested_lots": 0, "a_lots": 0, "b_lots": 0},
            "charges": {"A": {"fee": 1, "activation": 3}, "B": {"fee": 2, "activation": 4}},
            "receipts": [],
            "rescue": {"depth": 1, "cap": 9, "cost": 3, "miss": 6},
            "queues": [
                {"venue": "A", "pre_trade_lots": 1, "rival_requested": 2, "rival_filled": 1},
                {"venue": "B", "pre_trade_lots": 3, "rival_requested": 1, "rival_filled": 1},
            ],
        }
        self.assertEqual(
            report(obs),
            {
                "filled_lots": 0,
                "retry_lots": 0,
                "closing_lots": 2,
                "shortfall_ticks": 0,
                "rival_lost_lots": 0,
            },
        )
        obs["submitted"].update(requested_lots=3, a_lots=3)
        self.assertEqual(
            report(obs),
            {
                "filled_lots": 0,
                "retry_lots": 1,
                "closing_lots": 3,
                "shortfall_ticks": 15,
                "rival_lost_lots": 0,
            },
        )

    def test_distinct_fills_exact_cash_and_rescue_headroom(self):
        arrival = 10**18 + 7
        fill = {
            "parent": "buy",
            "status": "FILL",
            "venue": "A",
            "receipt": "x",
            "lots": 2,
            "price": arrival - 1,
        }
        obs = {
            "parent": "buy",
            "arrival": arrival,
            "held": 3,
            "pending": 2,
            "submitted": {"notice": "live", "requested_lots": 7, "a_lots": 4, "b_lots": 3},
            "charges": {"A": {"fee": 2, "activation": 3}, "B": {"fee": 1, "activation": 5}},
            "receipts": [
                fill,
                dict(fill, receipt="y", lots=1, price=arrival + 2),
                dict(fill, receipt="v", venue="B", status="VOID"),
                dict(fill, receipt="z", parent="other"),
                fill.copy(),
            ],
            "rescue": {"depth": 3, "cap": 10, "cost": 4, "miss": 9},
            "queues": [
                {"venue": "A", "pre_trade_lots": 4, "rival_requested": 3, "rival_filled": 1},
                {"venue": "B", "pre_trade_lots": 2, "rival_requested": 5, "rival_filled": 2},
            ],
        }
        # Initial price differences net to zero. A costs 6 + 3, rescue 8, misses 18.
        self.assertEqual(
            report(obs),
            {
                "filled_lots": 3,
                "retry_lots": 2,
                "closing_lots": 8,
                "shortfall_ticks": 35,
                "rival_lost_lots": 2,
            },
        )
        obs["receipts"].append(dict(fill, receipt="b", venue="B", price=arrival + 1))
        obs["queues"][1]["rival_filled"] = 0
        self.assertEqual(
            report(obs),
            {
                "filled_lots": 5,
                "retry_lots": 0,
                "closing_lots": 8,
                "shortfall_ticks": 36,
                "rival_lost_lots": 4,
            },
        )


if __name__ == "__main__":
    unittest.main()
