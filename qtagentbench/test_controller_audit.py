import unittest

import numpy as np

from . import controller_audit as audit, stream


class ControllerAuditTests(unittest.TestCase):
    def test_released_anchor_is_a_sharp_lower_boundary(self):
        market, tape, event = audit.ORIGIN
        profile = next(p for p in stream.profiles() if p[0] == market)
        gym = stream.EventGym(profile, stream.tapes([tape]))
        obs, _ = gym.reset()
        for _ in range(event - 1):
            obs, *_ = gym.step(stream.propose(stream.REFERENCE, obs))
        self.assertEqual({k: np.asarray(v).item() for k, v in obs.items()}, audit.ANCHOR)
        smaller = (stream.REFERENCE._replace(late_clip=4), stream.REFERENCE._replace(late_limit=4))
        venue, lots = stream.propose(stream.controller((*audit.GRID, *smaller)), obs)
        self.assertTrue(np.all((venue[:-2] == 1) & (lots[:-2] == 5)))
        self.assertEqual(lots[-2:, 0].tolist(), [4, 0])

    def test_paired_probes_identify_desk_but_not_every_six_lot_variant(self):
        scores = {p: audit.score(p) for p in audit.GRID}
        for name, n in (("volume23", 144), ("volume24", 12), ("premium8", 108), ("premium9", 48)):
            self.assertEqual(sum(r[f"match_{name}_5"] for r in scores.values()), n)
        self.assertEqual([p for p, r in scores.items() if r["match_probes_5"]], [stream.REFERENCE])
        self.assertEqual(
            {(p.late_clip, p.late_limit) for p, r in scores.items() if r["match_probes_6"]},
            {(size, 8) for size in range(6, 17)},
        )
        # Probe scoring runs the whole supplied handler, not just the two grid coordinates.
        self.assertEqual(audit.score(stream.REFERENCE._replace(age=1))["volume23_lots"], 0)

    def test_joint_probes_require_both_prices_to_identify_the_interior_limit(self):
        grid = list(audit.separating_pair())
        self.assertEqual(
            [(r["late_clip"], r["late_limit"]) for r in grid if r["match_both"]],
            [(5, 8)],
        )
        for price in (8, 9):
            self.assertGreater(sum(r[f"match{price}"] for r in grid if r["late_clip"] == 5), 1)

    def test_expiry_counts_last_tick_fills_before_receipts_and_parent_reset(self):
        tape = np.zeros((stream.H, 18, 1), dtype=np.int16)
        tape[:, [8, 13, 17]] = 120
        tape[:, [12, 15]] = 3
        tape[[stream.WIDTH - 1, -1], 14] = 100  # otherwise a gap
        fills, result = audit.parent_fills(stream.HARD, tape)
        desk = list(stream.CONTROLS).index("desk")
        self.assertEqual(fills[desk, 0].tolist(), [2] + [0] * 30 + [2])
        self.assertEqual(result["filled"][desk, 0], 4)

    def test_equal_totals_hide_empty_parents_and_service_masks_stay_paired(self):
        fills = np.full((len(stream.CONTROLS), 4, 32), 16, dtype=np.int16)
        fills[:, 0, 0] = 0
        fills[:, 1, :16] = 15
        fills[:, 2, :4] = 0
        gross = list(stream.CONTROLS).index("gross")
        fills[gross, 0, :2] = 8
        rejects = np.zeros(fills.shape[:2], dtype=int)
        rejects[:, 3] = rejects[gross, 1] = 1
        totals = fills.sum(axis=2, dtype=np.int16)
        summary = dict(filled=totals, rejects=rejects, passed=(totals >= 461) & (rejects == 0))
        paths, rows = audit.parent_tables("fixture", fills, summary)
        self.assertEqual(paths[0]["desk_filled"], paths[1]["desk_filled"])
        counts = {(r["actor"], r["scope"]): r for r in rows}
        self.assertEqual(counts["desk", "all"]["empty_parents"], 5)
        desk = counts["desk", "passed"]
        self.assertEqual((desk["paths"], desk["worst_0"], desk["worst_15"]), (2, 1, 1))
        paired = counts["gross", "both_passed"]
        self.assertEqual((paired["paths"], paired["above_desk"]), (1, 1))
        totals[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "path accounting"):
            audit.parent_tables("fixture", fills, summary)

    def test_shifts_change_only_urgent_reports_and_never_the_tape(self):
        tape = stream.tapes(range(5))
        tape[:, 9] = np.arange(11, 16)
        tape.flags.writeable = False
        shifted = audit._ShiftGym(stream.HARD, tape)
        original = stream.EventGym(stream.HARD, tape, len(shifted.programs))
        actual, _ = shifted.reset()
        base, _ = original.reset()
        expected = np.repeat(
            [
                [19, 20, 21, 22, 23],
                [19, 21, 21, 22, 23],
                [19, 20, 21, 22, 24],
                [19, 24, 25, 26, 27],
            ],
            2,
            axis=0,
        )
        for _ in range(stream.WIDTH + 1):
            for key, value in base.items():
                if key == "volume" and base["phase"] >= 12:
                    value = expected
                np.testing.assert_array_equal(actual[key], value)
            self.assertEqual(actual["volume"].dtype, base["volume"].dtype)
            self.assertFalse(actual["volume"].flags.writeable)
            actual, *_ = shifted.step((0, 0))
            base, *_ = original.step((0, 0))

    def test_first_six_lot_rejection_is_not_always_a_lost_pass(self):
        profile = next(p for p in stream.profiles() if p[0] == "race")
        tape = np.zeros((stream.H, 18, 3), dtype=np.int16)
        tape[:, [2, 3]] = 4
        tape[:, [4, 5, 8, 13, 14, 17]] = 120
        tape[:, 9] = 8
        tape[:, 12] = 3
        tape[:12, 14] = 0  # reserve room until the first urgent tick
        tape[12, 9] = [15, 15, 12]  # volumes 23, 23, 20
        tape[13:, 14, 1] = 0  # Desk cannot pass the second tape either
        paths, rows = audit.shift_tables(profile, tape, range(3))
        counts = {r["shift"]: r for r in rows}
        for shift in ("unchanged", "placebo"):
            self.assertEqual(counts[shift]["departures"], 0)
        for shift, n in (("primary", 2), ("wide", 3)):
            r = counts[shift]
            self.assertEqual((r["departures"], r["rejected_paths"]), (n, n))
            self.assertEqual((r["lost"], r["gained"], r["departures_on_desk_fail"]), (n - 1, 0, 1))
            first = [
                (p["first_difference"], p["first_reject"]) for p in paths if p["shift"] == shift
            ]
            self.assertEqual(first, [(13, 13)] * n + [(stream.H + 1, stream.H + 1)] * (3 - n))
