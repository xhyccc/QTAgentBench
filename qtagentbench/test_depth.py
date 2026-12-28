import unittest
from collections import Counter
from decimal import Decimal

from . import depth


def book(gap=100):
    return tuple(x for i in range(10) for x in (20000 + gap * i, 20, 19000 - gap * i, 40))


class DepthTests(unittest.TestCase):
    def test_deeper_quotes_help_on_both_sides_only_when_inside_the_limit(self):
        state = list(book())
        state[5], state[7] = 3, 2
        self.assertEqual(list(depth.losses(state, -1, 10)), [10, 7, 0])
        self.assertEqual(list(depth.losses(state, 1, 25)), [25, 23, 0])
        self.assertEqual(list(depth.losses(book(101), 1, 25)), [25, 25, 0])
        with self.assertRaisesRegex(ValueError, "insufficiently deep"):
            list(depth.losses(book(50), -1, 10))

    def test_join_uses_preceding_book_and_handles_duplicates_and_unmatched_messages(self):
        records = []
        pairs = []
        for i, gap in enumerate((100, 200, 300, 400, 500)):
            msg = tuple(map(str, (1, 4, i, 10, 20000, -1)))
            k = depth.key(msg)
            self.assertEqual(k[0], Decimal(1))
            records.append((k, book()[:4], ("all",)))
            state = book(gap)
            if i == 3:
                state = (20000, 100, *state[2:])
            if i != 4:
                pairs.extend([(("0", "1", "0", "0", "0", "1"), state), (msg, book())])
            if i == 2:
                pairs.append((msg, book()))
        counts = Counter(r[0] for r in records)
        matches = depth.deep_books(pairs, counts)
        row = list(depth.aggregate("TEST", records, counts, matches))[1]
        self.assertEqual(
            (row["n"], row["mixed"], row["mixed_events"], row["mistakes"]), (2, 1, 2, 1)
        )
        self.assertEqual((row["ambiguous_ten"], row["book_mismatch"], row["absent"]), (1, 1, 1))
        counts[records[0][0]] += 1
        row = list(depth.aggregate("TEST", records, counts, matches))[1]
        self.assertEqual((row["n"], row["mixed"], row["duplicate_one"]), (1, 0, 1))
