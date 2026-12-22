import unittest

import numpy as np
from numpy.testing import assert_allclose

from odivia import BPR, Network, solve
from odivia.experimental import ODBounds


def example():
    # A and B have IDs 0 and 1, junction 2, C and D have IDs 3 and 4.
    # The last two links are longer direct roads to C, unused until the closure.
    g = Network(5, [0, 1, 2, 2, 0, 1], [2, 2, 3, 4, 3, 3], BPR(100, [1, 1, 1, 1, 5, 5]))
    d = np.zeros((5, 5))
    d[:2, 3:] = [[40, 10], [10, 40]]
    return g, d


class TestBounds(unittest.TestCase):
    def setUp(self):
        self.g, self.d = example()
        self.margins = self.d.sum(1), self.d.sum(0)
        self.obs = [(self.g, solve(self.g, self.d).flow)]

    def test_exact_witnesses_and_interior(self):
        r = ODBounds(self.obs, *self.margins).range(0, 3)
        assert_allclose([r.minimum, r.maximum], [0, 50])
        for a in [0.0, 0.45, 1.0]:
            d = r.low_demand * (1 - a) + r.high_demand * a
            assert_allclose(d.sum(0), self.margins[1])
            assert_allclose(d.sum(1), self.margins[0])
            assert_allclose(solve(self.g, d).flow, self.obs[0][1])

    def test_different_network_resolves_the_pair(self):
        sub = self.g.without(2)
        obs = [*self.obs, (sub, solve(sub, self.d).flow)]
        r = ODBounds(obs, *self.margins).range(0, 3)
        self.assertAlmostEqual(r.width, 0)
        self.assertAlmostEqual(r.minimum, 40)
        assert_allclose(r.high_demand, self.d)

    def test_duplicate_snapshot_adds_no_information(self):
        r = ODBounds(self.obs * 2, *self.margins).range(0, 3)
        self.assertAlmostEqual(r.width, 50)

    def test_bounds_and_linear_totals(self):
        m = ODBounds(self.obs, *self.margins, lower=0.8 * self.d, upper=1.2 * self.d)
        # A-D in [8,12] implies A-C in [38,42] by source conservation.
        r = m.range(0, 3)
        assert_allclose([r.minimum, r.maximum], [38, 42])
        w = np.zeros_like(self.d)
        w[0, 3] = 1
        w[1, 3] = -1
        q = m.linear_range(w)
        assert_allclose([q.minimum, q.maximum], [26, 34])
        self.assertEqual(m.range(0, 0).width, 0.0)

    def test_unreachable_and_empty_links(self):
        g = Network(2, [], [], BPR(1, 1))
        m = ODBounds([(g, [])], [0, 0], [0, 0])
        self.assertEqual(m.range(0, 1).maximum, 0)
        with self.assertRaisesRegex(ValueError, "no compatible"):
            ODBounds([(g, [])], [1, 0], [0, 1])

    def test_tied_routes_and_spurious_nonshortest_flow(self):
        g = Network(2, [0, 0], [1, 1], BPR(1, [1, 2], alpha=1, beta=1))
        m = ODBounds([(g, [3, 1])], [4, 0], [0, 4])
        self.assertEqual(m.range(0, 1).minimum, 4)
        with self.assertRaisesRegex(ValueError, "no compatible"):
            ODBounds([(g, [4, 0])], [4, 0], [0, 4])

    def test_inconsistent_snapshots(self):
        sub = self.g.without(2)
        d2 = self.d.copy()
        d2[:2, 3:] = [[10, 40], [40, 10]]
        obs = [(sub, solve(sub, d).flow) for d in (self.d, d2)]
        with self.assertRaisesRegex(ValueError, "no compatible"):
            ODBounds(obs, *self.margins)

    def test_invalid_input(self):
        for v in [[], [np.nan] * 6, [-1] * 6]:
            with self.assertRaises(ValueError):
                ODBounds([(self.g, v)], *self.margins)
        with self.assertRaises(ValueError):
            ODBounds(self.obs, *self.margins, lower=self.d, upper=self.d - 1)
        with self.assertRaises(ValueError):
            ODBounds(self.obs, *self.margins, atol=100)
        m = ODBounds(self.obs, *self.margins)
        with self.assertRaises(ValueError):
            m.range(-1, 1)
        with self.assertRaises(ValueError):
            m.linear_range(np.eye(2))


if __name__ == "__main__":
    unittest.main()
