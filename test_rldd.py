import itertools
import unittest
from decimal import Decimal
import rldd


class EvaluationTests(unittest.TestCase):
    def test_folds(self):
        a = rldd.new_assignment(123)
        rows = [dict(participant_id=i, test_fold=f) for i, f in a.items()]
        self.assertEqual(rldd.load_assignment(rows), rldd.new_assignment(123))
        self.assertEqual(set(a), set(range(1, 49)))
        self.assertEqual(sorted(rldd.Counter(a.values()).values()), [9, 9, 10, 10, 10])
        for invalid in (rows[1:], rows + rows[:1],
                        [dict(participant_id=i, test_fold=1) for i in a]):
            with self.assertRaises(ValueError):
                rldd.load_assignment(invalid)

    def test_history_and_resets(self):
        data = [(1, "a", 0, .2), (1, "a", 6, .21), (2, "a", 0, .4),
                (1, "b", 0, .1), (1, "a", 18, .25), (1, "a", 24, .01)]
        rows = [dict(participant_id=i, video_id=v, frame_index=f, ear=e)
                for i, v, f, e in data]
        self.assertEqual([x[-1] for x in rldd.perclos(rows, 2)], [1, .5, 0, 1, 0, .5])
        self.assertEqual([x[-1] for x in rldd.perclos(rows, 2, .2)], [0, 0, 0, 1, 0, .5])
        with self.assertRaises(ValueError):
            list(rldd.perclos(rows + rows[:1]))

    def test_default_window(self):
        data = (dict(participant_id=1, video_id="a", frame_index=i,
                     ear=.1 if i == 0 else .3) for i in range(361))
        scores = [x[-1] for x in rldd.perclos(data)]
        self.assertEqual(scores[-2:], [1 / 360, 0])

    def test_signed_rank(self):
        self.assertEqual(rldd.signed_rank([0, 0]), (0, 1))
        self.assertEqual(rldd.signed_rank([1, 2, 3, 4]), (0, .125))
        ranks = [1.5, 1.5, 3, 4, 5.5, 5.5]
        sums = [sum(w * b for w, b in zip(ranks, bits))
                for bits in itertools.product((0, 1), repeat=len(ranks))]
        for signs in itertools.product((-1, 1), repeat=len(ranks)):
            d = [s * x for s, x in zip(signs, [1, 1, 2, 3, 4, 4])]
            total = sum(r for r, s in zip(ranks, signs) if s > 0)
            w = min(total, sum(ranks) - total)
            expected = min(1, 2 * sum(x <= w for x in sums) / len(sums))
            self.assertEqual(rldd.signed_rank([0] + d), (w, expected))

    def test_holm(self):
        self.assertEqual(rldd.holm([.03, .01, .02, .9]), [.06, .04, .06, .9])

    def test_two_families(self):
        rows = [dict(participant_id=i, **{m: str(Decimal(j) / 10)
                for j, m in enumerate(rldd.MODELS)}) for i in rldd.IDS]
        results = list(rldd.comparisons(rows))
        self.assertEqual(len(results), 14)
        self.assertEqual(results[0][2:5], (48, 0, .1))
        self.assertEqual(results[7][2:5], (0, 0, -.1))
        self.assertTrue(all(row[-1] == 7 * (2 ** -47) for row in results))
        with self.assertRaises(ValueError):
            list(rldd.comparisons(rows[:-1]))


if __name__ == "__main__":
    unittest.main()
