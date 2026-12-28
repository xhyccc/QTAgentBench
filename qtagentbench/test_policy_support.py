import unittest
from itertools import product

import numpy as np

from . import controller_audit as audit, policy_support as support, stream


class PolicySupportTests(unittest.TestCase):
    def test_factorized_search_matches_direct_evaluation_with_compensating_changes(
        self,
    ):
        domains = {k: [v] for k, v in stream.REFERENCE._asdict().items()}
        domains.update(
            guards=[63, 47],
            clock=[0, 1],
            unique=[0, 1],
            reserve=[0, 1],
            late_clip=[5, 6],
            limit=[4, 5],
            late_limit=[7, 8, 9],
            switch=[11, 12, 13],
            divisor=[3, 4],
            fees=[0, 1],
            tie_b=[0, 1],
        )
        candidates = [stream.Program(*row) for row in product(*domains.values())]
        states = [dict(audit.ANCHOR, pending=3, wire_age=2, skew=0, tempting=True)]
        for extra in ([], list(support.JOINT.values())):
            menu = states + [dict(s) for s in extra]
            differs = support._score(candidates, menu).any(axis=1)
            expected = {p for p, d in zip(candidates, differs) if not d}
            actual, _ = support._consistent(menu, domains)
            self.assertEqual(set(actual), expected)
            self.assertEqual(len(actual), len(expected))

    def test_decoder_neighborhood_matches_all_legal_single_field_changes(self):
        binary = {"clock", "sequence", "unique", "reserve", "fees", "tie_b"}
        bounds = {"guards": range(64), "divisor": range(1, 33)}
        expected = {}
        for field in stream.Program._fields:
            domain = range(2) if field in binary else bounds.get(field, range(17))
            for value in domain:
                if value != getattr(stream.REFERENCE, field):
                    expected[stream.REFERENCE._replace(**{field: value})] = (
                        field,
                        value,
                    )
        self.assertEqual(support.deviations(), expected)

    def test_only_positive_quantity_has_a_route(self):
        desk = np.array([0, 1, 0, 0]), np.array([0, 3, 1, 0])
        action = np.array([2, 0, 0, 1]), np.array([0, 3, 2, 1])
        np.testing.assert_array_equal(support._different(action, desk), [False, True, True, True])

    def test_two_field_grid_and_misses_outside_the_minimum_cover(self):
        programs = support.deviations()
        variants = list(support._double_changes(programs))
        counts = [sum(field == f for field, _ in programs.values()) for f in stream.Program._fields]
        self.assertEqual(len(set(variants)), sum(n * sum(counts[:i]) for i, n in enumerate(counts)))
        self.assertEqual(len(variants), len(set(variants)))
        primary = []
        support._bank("primary", support.PRIMARY, programs, [], primary)
        states, _ = support._certificate(programs, primary)
        hits = support._score(variants, [dict(s) for s in states]).any(axis=1)
        missed = [p for p, hit in zip(variants, hits) if not hit]
        self.assertTrue(any(p.switch != stream.REFERENCE.switch for p in missed))
        off_path = support._score(missed, [dict(s) for s in support.JOINT.values()])
        self.assertTrue(off_path.any(axis=1).all())

    def test_desk_state_first_divergence_equals_separate_trajectories(self):
        programs = list(support.deviations())
        tape = stream.tapes([11, support.HOLDOUT[0]])
        profile = next(p for p in stream.profiles() if p[0] == "reversal")
        counts, first = support._trace(profile, tape, programs)
        full = [*programs, stream.REFERENCE]
        own = np.full_like(first, stream.H + 1)
        for tick, _, (venue, qty), _, summary in audit._events(profile, tape, full):
            differs = (qty[:-1] != qty[-1]) | ((qty[:-1] != 0) & (venue[:-1] != venue[-1]))
            own[(own > stream.H) & differs] = tick
        np.testing.assert_array_equal(first, own)
        np.testing.assert_array_equal(first, summary["first_error"][:-1])
        np.testing.assert_array_equal(counts > 0, (own <= stream.H).any(axis=1))
        self.assertTrue(np.any((own <= stream.H) & (summary["first_reject"][:-1] > own)))

    def test_primary_certificate_and_disjoint_probe_extensions(self):
        programs = support.deviations()
        primary = []
        counts, paths = support._bank("primary", support.PRIMARY, programs, [], primary)
        states, ranks = support._certificate(programs, primary)
        self.assertCountEqual(
            [(s["witness_field"], s["witness_value"]) for s in states],
            support.WITNESSES,
        )
        lower = [stream.REFERENCE._replace(**{k: v}) for k, v in support.WITNESSES]
        witness_hits = support._score(lower, [dict(s) for s in states])
        self.assertTrue((witness_hits.sum(axis=1) == 1).all())
        self.assertTrue((witness_hits.sum(axis=0) == 1).all())
        np.testing.assert_array_equal(ranks > 0, paths > 0)
        np.testing.assert_array_equal(counts > 0, paths > 0)
        self.assertEqual([s["new_detections"] for s in states], np.bincount(ranks)[1:].tolist())
        for state in states:
            market, tick, tape = state["market"], state["event"], state["tape"]
            obs = next(o for m, t, o, _ in primary if m == market and t == tick)
            self.assertEqual(
                {k: state[k] for k in audit.ANCHOR},
                support._state(obs, tape),
            )

        masked = np.array([bool(support.design_mask(*mutation)) for mutation in programs.values()])
        np.testing.assert_array_equal(masked, ranks == 0)
        _, hits = support._probes(programs)
        self.assertFalse(hits["volume23"][masked].any())
        for group in (support.ONE_FACTOR, support.JOINT):
            cover = np.array([hits[name][masked] for name in group])
            self.assertTrue(cover.any(axis=0).all())
            for i in range(len(group)):
                self.assertFalse(np.delete(cover, i, axis=0).any(axis=0).all())
