import unittest
from unittest.mock import patch

from . import book, book_sensitivity as sensitivity


class OrderBookTests(unittest.TestCase):
    def test_price_precedes_arrival_and_expiry_advances_queue(self):
        venue = book.Book()
        venue.submit(-1, 4, 3, owner="worse", expiry=5)
        venue.submit(-1, 2, 1, owner="first", expiry=2)
        venue.submit(-1, 3, 1, owner="second", expiry=5)
        self.assertEqual(venue.submit(1, 1, 2), [("first", 1, 1)])
        self.assertEqual(venue.submit(1, 3, 1, shadow=True), [("first", 1, 1), ("second", 1, 2)])
        venue.expire(2)
        self.assertEqual(venue.submit(1, 5, 2), [("second", 1, 3)])
        self.assertEqual(venue.submit(1, 6, 3), [("worse", 3, 4)])
        self.assertEqual((venue.matched, venue.cancelled), (8, 1))
        venue.check()

    def test_action_moves_midpoint_and_changes_identical_next_sell(self):
        def pair(preview):
            venue = book.Book()
            venue.submit(-1, 2, 1, owner="a", expiry=5)
            venue.submit(1, 2, -2, owner="b", expiry=5)
            venue.submit(1, 1, -1, owner="c", expiry=5)
            venue.submit(-1, 1, -1, shadow=preview)
            return venue.quotes(), venue.submit(-1, 1, -1)

        self.assertEqual(pair(True), ((-1, 1), [("c", -1, 1)]))
        self.assertEqual(pair(False), ((-2, 1), []))

    def test_repricing_does_not_expose_the_future(self):
        y, block, rows = next(book.windows())
        alternate = list(rows)
        alternate[-1] = (rows[-1][0], rows[-1][1] + 500)
        before = list(book.innovations(y, block, rows))
        after = list(book.innovations(y, block, alternate))
        self.assertEqual(before, after)
        for r, w in book.paired_window(y, block, rows, -1):
            self.assertEqual(
                book.simulate(alternate, after, -1, r["policy"], "coupled", w["shadow"]), w["coupled"]
            )
            self.assertAlmostEqual(
                r["delta"], r["mechanical"] + r["response_change"] + r["policy_change"]
            )
            if r["policy"] == "schedule":
                self.assertEqual(w["response"], w["coupled"])
                self.assertTrue(any(x["before"] != x["after"] for x in w["coupled"]))
            for row in w["shadow"]:
                self.assertEqual(row["rival_without"], row["rival"])
            for row in w["coupled"]:
                if not row["filled"]:
                    self.assertEqual(row["rival_without"], row["rival"])
            first = w["coupled"][0]
            self.assertEqual(first["rival_without"], w["shadow"][0]["rival"])

    def test_both_parent_sides_charge_friction_and_mark_unfilled_lots_once(self):
        for side in (-1, 1):
            rows = [("d", 100)] * 49 + [("end", 100 + side * 4)]
            trace = [
                dict(order=(2, side), filled=1, paid=side, trades=[("maker", side, 1)])
                for _ in range(48)
            ]
            self.assertEqual(book.shortfall(rows, side, trace), 300)
            self.assertEqual(book.shortfall(rows, side, trace, mark_terminal=False), 100)
            trace[0]["trades"] = [("maker", side * 2, 1)]
            with self.assertRaises(ValueError):
                book.shortfall(rows, side, trace)

    def test_windows_do_not_overlap(self):
        dates = [d for _, _, rows in book.windows() for d, _ in rows]
        self.assertEqual(len(set(dates)), len(dates))
        self.assertEqual(dates, sorted(dates))


class BookSensitivityTests(unittest.TestCase):
    def test_no_post_and_rich_depth_under_maximum_same_side_demand(self):
        _, _, rows = next(book.windows())
        shocks = [(1, 1, 1, 4, 1, 1, 2)] * 48
        for k, quotes, fill, rival in ((-1, (-9, 9), 0, (0, 0)), (6, (-1, 1), 2, (4, 4))):
            noise = sensitivity.provider_depth(shocks, k)
            self.assertEqual(noise[0], (1 + k, 1 + k, 1, 4, 1 + k, 1 + k, 2))
            worlds = sensitivity.paired_worlds(rows, noise, 1, "memory")
            for trace in worlds.values():
                for e in trace:
                    self.assertEqual((e["before"], e["close"]), (quotes, quotes))
                    self.assertEqual((e["filled"], e["rival"]), (fill, rival))
                    self.assertEqual(e["rival"], e["rival_without"])

    def test_rival_direction_price_only_idle_decisions_and_signed_gap(self):
        live = [
            dict(rival=(1, 1), rival_without=(2, 2)),
            dict(rival=(1, 2), rival_without=(1, 1)),
            dict(rival=(0, 0), rival_without=(0, 0)),
            dict(rival=(0, 0), rival_without=(0, 0)),
        ]
        shadow = [dict(rival=q) for q in ((1, 1), (0, 0), (0, 0), (0, 0))]
        effects = sensitivity.rival_effects(live, shadow)
        self.assertEqual(effects["slice_changed_pct"], 50)
        self.assertEqual(effects["slice_price_only_pct"], 25)
        self.assertEqual(effects["slice_fewer_pct"], 25)
        self.assertEqual(effects["stream_more_pct"], 25)
        self.assertEqual(effects["stream_minus_slice_pp"], -25)
        self.assertEqual(effects["slice_rival_lots_delta"], -0.25)
        self.assertEqual(effects["stream_rival_lots_delta"], 0.25)
        with self.assertRaises(ValueError):
            sensitivity.rival_effects(live, shadow[:-1])

    def test_one_innovation_draw_and_same_depth_freezes(self):
        year, block, rows = next(book.windows())
        with patch.object(book, "innovations", wraps=book.innovations) as draw:
            panels = list(sensitivity.paired_window(year, block, rows))
            draw.assert_called_once_with(year, block, rows)
        shocks = tuple(book.innovations(year, block, rows))
        for path, panel in panels:
            side = path["side"]
            for k in sensitivity.DEPTHS:
                noise = sensitivity.provider_depth(shocks, k)
                ref = book.simulate(rows, noise, side, "memory", "shadow")
                for world in ("fixed", "response"):
                    trace = book.simulate(rows, noise, side, "memory", world, ref)
                    self.assertEqual(
                        panel[k, "memory", world], sensitivity.path_metrics(rows, side, trace, ref)
                    )

    def test_original_replay_shortfalls_and_signed_interaction(self):
        year, block, rows = next(book.windows())
        for path, panel in sensitivity.paired_window(year, block, rows):
            base = sensitivity.comparisons(panel, 0)
            deltas = {}
            for record, _ in book.paired_window(year, block, rows, path["side"]):
                policy = record["policy"]
                if policy in sensitivity.POLICIES:
                    delta = base["world_difference", policy, "coupled", "shadow"]
                    self.assertEqual(delta["terminal_bp"], record["delta"])
                    self.assertEqual(delta["arrival_bp"], record["arrival_delta"])
                    net = base["world_difference", policy, "coupled", "fixed"]
                    self.assertAlmostEqual(
                        net["terminal_bp"], record["response_change"] + record["policy_change"]
                    )
                    deltas[policy] = record["delta"]
            gamma = base["interaction", "touch-minus-memory", "coupled", "shadow"]
            self.assertAlmostEqual(gamma["terminal_bp"], deltas["touch"] - deltas["memory"])

    def test_liquidation_shortfall_charges_two_ticks_per_unfilled_lot_and_matches_when_full(self):
        for side in (-1, 1):
            rows = [("d", 100)] * 49 + [("end", 100 + side * 4)]
            partial = [
                dict(order=(2, side), filled=1, paid=side, trades=[("maker", side, 1)])
                for _ in range(48)
            ]
            # 48 filled lots pay 2 ticks each (96 ticks); 48 unfilled lots pay 4*48 + 2*48 = 288 ticks
            # Total: 384 ticks -> 10000 * 384 / (100 * 96) = 400 bp (vs 300 bp unadjusted)
            self.assertEqual(sensitivity.liquidation_shortfall(rows, side, partial), 400)
            self.assertEqual(
                sensitivity.liquidation_shortfall(rows, side, partial, mark_terminal=False), 200
            )
            self.assertEqual(
                sensitivity.liquidation_shortfall(rows, side, partial, liq_ticks=0),
                book.shortfall(rows, side, partial),
            )
            full = [
                dict(order=(2, side), filled=2, paid=2 * side, trades=[("maker", side, 2)])
                for _ in range(48)
            ]
            self.assertEqual(
                sensitivity.liquidation_shortfall(rows, side, full),
                book.shortfall(rows, side, full),
            )
            self.assertEqual(
                sensitivity.liquidation_shortfall(rows, side, full, mark_terminal=False),
                book.shortfall(rows, side, full, mark_terminal=False),
            )
            with self.assertRaises(ValueError):
                sensitivity.liquidation_shortfall(rows, side, partial, liq_ticks=-1)

    def test_liquidation_shortfall_exported_in_comparisons_with_exact_unfilled_increment(self):
        year, block, rows = next(book.windows())
        arrival = rows[1][1]
        target = book.SPEC["parent_lots"]
        for _, panel in sensitivity.paired_window(year, block, rows):
            for k in sensitivity.DEPTHS:
                for policy in sensitivity.POLICIES:
                    for world in sensitivity.WORLDS:
                        m = panel[k, policy, world]
                        unfilled = target * (1 - m["fill_pct"] / 100)
                        extra_bp = 10000 * sensitivity.LIQ_TICKS * unfilled / (arrival * target)
                        self.assertAlmostEqual(
                            m["terminal_liq_bp"] - m["terminal_bp"], extra_bp, places=9
                        )
                        self.assertAlmostEqual(
                            m["arrival_liq_bp"] - m["arrival_bp"], extra_bp, places=9
                        )
                comp = sensitivity.comparisons(panel, k)
                for policy in sensitivity.POLICIES:
                    diff = comp["world_difference", policy, "coupled", "shadow"]
                    self.assertIn("terminal_liq_bp", diff)
                    self.assertIn("arrival_liq_bp", diff)

