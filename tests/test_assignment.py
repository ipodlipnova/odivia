import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse.linalg import splu

from odivia import BPR, Network, Sensitivity, solve


def parallel():
    return Network(2, [0, 0], [1, 1], BPR(1, [1, 2], alpha=1, beta=1))


def one_od(amount):
    return np.array([[0, amount], [0, 0]], dtype=float)


class AssignmentTests(unittest.TestCase):
    def test_bpr_derivatives(self):
        cost = BPR([5, 2], [1, 3], [0.2, 0.4], [4, 1.5])
        f = np.array([4.3, 0.6])
        h = 1e-5
        for func, derivative in [(cost.integral, cost), (cost, cost.gradient)]:
            assert_allclose((func(f + h) - func(f - h)) / (2 * h), derivative(f), rtol=1e-8)

    def test_validation(self):
        for args in [(0, 1), (2, 0), (1, 1, -0.1), (1, 1, 1, 0.5)]:
            with self.assertRaises(ValueError):
                BPR(*args)
        with self.assertRaises(ValueError):
            Network(2, [0], [2], BPR(1, 1))
        with self.assertRaises(ValueError):
            solve(parallel(), np.eye(2))
        with self.assertRaises(ValueError):
            solve(parallel(), one_od(-1))

    def test_feasible_start_and_gap_at_same_iterate(self):
        net = parallel()
        base = solve(net, one_od(4), max_iter=0)
        assert_allclose(base.flow, [4, 0])
        self.assertAlmostEqual(base.gap, 3 / 5)
        step = solve(net, one_od(4), max_iter=1)
        assert_allclose(step.flow, [4 / 3, 8 / 3])
        self.assertAlmostEqual(step.gap, 1 - 4 * min(step.times) / (step.flow @ step.times))
        self.assertFalse(step.converged)
        with self.assertRaises(ValueError):
            Sensitivity(step)

    def test_zero_and_disconnected(self):
        net = parallel()
        assert_allclose(solve(net, one_od(0)).flow, 0)
        with self.assertRaises(ValueError):
            solve(net, one_od(1).T)
        with self.assertRaises(ValueError):
            Sensitivity(solve(net, one_od(0))).forward(one_od(1).T)
        isolated = Network(2, [], [], BPR(1, 1))
        self.assertEqual(Sensitivity(solve(isolated, one_od(0))).jacobian().shape, (0, 4))

    def test_paths_and_removal(self):
        net = parallel()
        eq = solve(net, one_od(4), method="paths", tol=1e-13)
        assert_allclose(eq.flow, [3, 1])
        assert_allclose(eq.times, [4, 4])
        self.assertAlmostEqual(eq.potential, 10.5)
        assert_allclose(solve(net.without(0), one_od(4)).flow, [4])
        self.assertEqual(net.m, 2)


class SensitivityTests(unittest.TestCase):
    def test_derivative_is_not_routing_share(self):
        net, d = parallel(), one_od(4)
        eq = solve(net, d, method="paths")
        s = Sensitivity(eq, eta=0)
        v = one_od(1)
        h = 1e-4 * d[0, 1]
        fd = (
            solve(net, d + h * v, method="paths").flow - solve(net, d - h * v, method="paths").flow
        ) / (2 * h)
        self.assertGreater(s.positivity_margin(), 0)
        assert_allclose(s.forward(v), [2 / 3, 1 / 3], atol=1e-12)
        assert_allclose(s.forward(v), fd, atol=1e-10)
        self.assertGreater(np.linalg.norm(s.forward(v) - eq.flow / 4), 0.1)
        assert_allclose(s.jacobian()[:, [0, 2, 3]], 0)
        assert_allclose(Sensitivity(eq, eta=1).forward(v), [0.6, 0.4])

    def test_switch_has_one_sided_derivatives(self):
        net = parallel()
        base = solve(net, one_od(1))
        self.assertAlmostEqual(Sensitivity(base).positivity_margin(), 0)
        h = 1e-4
        plus = solve(net, one_od(1 + h), method="paths", tol=1e-12)
        minus = solve(net, one_od(1 - h), method="paths", tol=1e-12)
        assert_allclose((plus.flow - base.flow) / h, [2 / 3, 1 / 3])
        assert_allclose((base.flow - minus.flow) / h, [1, 0])

    def test_shared_cycle_regularization_and_signs(self):
        # Two origins meet at node 2, then use two equal parallel links.
        net = Network(4, [0, 1, 2, 2], [2, 2, 3, 3], BPR(1, 1, 1, 1))
        d = np.zeros((4, 4))
        d[:2, 3] = [3, 7]
        eq = solve(net, d, method="paths", tol=1e-14)
        assert_allclose(eq.flow, [3, 7, 5, 5])
        with patch("odivia.sensitivity.splu", wraps=splu) as factor:
            s = Sensitivity(eq, eta=1e-6)
            v = np.zeros_like(d)
            v[:2, 3] = [1, -0.2]
            r = np.array([0.2, -2, 1.5, 0.4])
            jac = s.jacobian(batch=2)
            assert_allclose(s.forward(v), [1, -0.2, 0.4, 0.4], atol=1e-9)
            assert_allclose(jac @ v.ravel(), s.forward(v), atol=1e-9)
            assert_allclose(jac.T @ r, s.adjoint(r).ravel(), atol=1e-9)
            self.assertAlmostEqual(r @ s.forward(v), (s.adjoint(r) * v).sum())
            self.assertEqual(factor.call_count, 1)

    def test_zero_demand_leaf(self):
        g = Network(3, [0, 1], [1, 2], BPR(2, 3))
        d = np.zeros((3, 3))
        d[0, 2] = 1
        # The zero OD at 0->1 is a transit node. Only 1->2 is a zero-demand leaf.
        s = Sensitivity(solve(g, d))
        assert_allclose(s.zero_demand_leaves(), [[1, 2]])
        self.assertEqual(s.positivity_margin(), 0.0)

    def test_tree_link_chain(self):
        g = Network(3, [0, 1], [1, 2], BPR(2, 3))
        d = np.zeros((3, 3))
        d[0, 1], d[0, 2], d[1, 2] = 2, 3, 1
        s = Sensitivity(solve(g, d))
        assert_allclose(s.forward(d), [5, 4])
        assert_allclose(s.adjoint([2, 3]), [[0, 2, 5], [0, 0, 3], [0, 0, 0]])
