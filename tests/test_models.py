import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose

from odivia import (
    BPR,
    Layer,
    Margins,
    Network,
    UserType,
    distribute,
    logsum,
    read_network,
    read_od,
    read_trips,
    recover,
    schedule,
    solve,
    solve_joint,
)


class ChoiceTests(unittest.TestCase):
    def test_logsum_and_mean(self):
        costs = np.array([[10, 30], [10, 40]])
        value, p = logsum(costs, alpha=0.1, level=np.log(2))
        assert_allclose(value, [15.66219, 16.44560], atol=1e-5)
        mean = (p * costs).sum(1)
        self.assertLess(mean[1], mean[0])
        self.assertGreater(value[1], value[0])
        h = 1e-5
        perturbation = np.array([0, h])
        plus, _ = logsum(costs + perturbation, 0.1)
        minus, _ = logsum(costs - perturbation, 0.1)
        assert_allclose((plus - minus) / (2 * h), p[:, 1], atol=1e-8)

    def test_logsum_unavailable_and_extreme(self):
        value, p = logsum([[np.inf, np.inf], [1e4, np.inf]])
        self.assertTrue(np.isinf(value[0]))
        assert_allclose(p, [[0, 0], [1, 0]])

    def test_one_cost_moves_four_cells(self):
        for scales in [(1, 1), (1, 2)]:
            x = 1 / (1 + np.exp(2 / sum(scales)))
            d = distribute([[2, 0], [0, 0]], [1, 1], [1, 1], scales)
            assert_allclose(d, [[x, 1 - x], [1 - x, x]], atol=1e-9)
            shifted = distribute([[14, 10], [2, 0]], [1, 1], [1, 1], scales)
            assert_allclose(d, shifted, atol=1e-9)

    def test_forced_zeros_and_structural_zeros(self):
        m = Margins([2, 1, 1], [2, 1, 1], ~np.eye(3, dtype=bool))
        x = m.project(np.ones((3, 3)))
        assert_allclose(x, [[0, 1, 1], [1, 0, 0], [1, 0, 0]])
        with self.assertRaises(ValueError):
            Margins([30, 30], [50, 10], [[True, False], [True, False]])
        with self.assertRaises(ValueError):
            Margins([1], [2], [[True]])
        with self.assertRaises(RuntimeError):
            Margins([1, 1], [1, 1], np.ones((2, 2), bool)).project([[3, 1], [1, 1]], max_iter=1)

    def test_mode_inside_type_and_type_choice(self):
        g = Network(2, [0, 0], [1, 1], BPR(1, [1, 2], 0))
        a = Layer([1, 0], (UserType((0, 1)), UserType((1,))))
        eq = solve_joint(g, [a], [0, 1], np.eye(2, dtype=bool))
        self.assertTrue(eq.converged)
        p = 1 / (1 + np.exp(-1))
        assert_allclose(eq.flow, [p, 1 - p])
        assert_allclose(eq.trips[0][:, 0, 1], [p, 1 - p])

    def test_layers_and_shared_congestion(self):
        g = Network(4, [0, 0, 1, 1], [2, 3, 2, 3], BPR(1, [2, 1, 1, 2]))
        a = Layer([1, 1, 0, 0], (UserType((0,)),), gamma=1)
        b = Layer([0.3, 0.7, 0, 0], (UserType((1,)),), gamma=2)
        r = solve_joint(g, [a, b], [0, 0, 1, 2], np.ones((2, 4), dtype=bool))
        self.assertTrue(r.converged)
        roundoff = 1e-10
        self.assertTrue((np.diff(r.potentials) <= roundoff).all())
        assert_allclose(r.demand.sum(0), [0, 0, 1, 2], atol=1e-9)
        for t, layer in zip(r.trips, [a, b], strict=True):
            assert_allclose(t.sum(axis=(0, 2)), layer.productions, atol=1e-9)
        assert_allclose(r.flow, solve(g, r.demand).flow, atol=1e-9)

    def test_extreme_type_costs_raise_on_underflow(self):
        net = Network(2, [0], [1], BPR(2, 1))
        layer = Layer([1, 0], (UserType((0,)), UserType((0,), 1000)))
        with self.assertRaises(FloatingPointError):
            solve_joint(net, [layer], [0, 1], [[True]])

    def test_mode_constraints(self):
        net = Network(3, [0, 1], [1, 2], BPR(10, 1))
        # A vehicle cannot switch modes en route to reach a destination.
        with self.assertRaises(ValueError):
            solve_joint(
                net, [Layer([1, 0, 0], (UserType((0, 1)),))], [0, 0, 1], np.eye(2, dtype=bool)
            )


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.net = Network(4, [0, 0, 1, 1], [2, 3, 2, 3], BPR(70, 1))
        self.initial = np.zeros((4, 4))
        self.initial[:2, 2:] = 50
        self.mask = np.array([True, False, False, True])

    def test_full_and_adjoint_ignore_unobserved(self):
        y = [60, np.nan, np.nan, 60]
        a = recover(self.net, self.initial, y, self.mask, steps=20, rate=1)
        b = recover(
            self.net, self.initial, [60, 1e6, 0, 60], self.mask, steps=20, rate=1, gradient="full"
        )
        assert_allclose(a.objective, b.objective)
        assert_allclose(a.best.demand, b.best.demand)
        self.assertEqual(a.best_step, a.objective.argmin())
        self.assertLess(a.objective.min(), a.objective[0])
        self.assertLess(a.best_step, 20)
        assert_allclose(a.best.demand.sum(0), self.initial.sum(0))
        assert_allclose(a.best.demand.sum(1), self.initial.sum(1))
        assert_allclose(a.best.demand.diagonal(), 0)
        assert_allclose(self.initial[:2, 2:], 50)

    def test_zero_step_and_bad_counts(self):
        y = np.array([50, 0, 0, 50])
        a = recover(self.net, self.initial, y, self.mask, steps=0)
        self.assertEqual(a.best_step, 0)
        self.assertAlmostEqual(a.objective[0], 2 * (np.log(50) - 1))
        with self.assertRaises(ValueError):
            recover(self.net, self.initial, y, ~np.ones(4, bool))
        with self.assertRaises(ValueError):
            recover(self.net, self.initial, -y, self.mask)

    def test_inexact_opt_in(self):
        g = Network(2, [0, 0], [1, 1], BPR(1, [1, 2], 1, 1))
        args = (g, [[0, 4], [0, 0]], [3, 1], [True, True])
        with self.assertRaises(RuntimeError):
            recover(*args, assignment={"max_iter": 0}, steps=1)
        result = recover(*args, assignment={"max_iter": 0}, steps=1, allow_inexact=True)
        self.assertEqual(result.unconverged, 2)


class ScheduleTests(unittest.TestCase):
    def test_shadow_price_and_conservation(self):
        g = Network(2, [0], [1], BPR(1, 1))
        d = [[0, 1.5], [0, 0]]
        s = schedule(g, d, slots=2, target=2)
        assert_allclose(s.arrivals[:, 1], [0, 0.5, 1])
        assert_allclose(s.departures[:, 0], [0.5, 1, 0])
        assert_allclose(s.prices.ravel(), [0, 0.5])
        raised = schedule(g, d, slots=2, target=2, capacities=[[1], [1.01]])
        self.assertAlmostEqual((s.objective - raised.objective) / 0.01, s.prices[1, 0])

    def test_shared_capacity_across_origins(self):
        g = Network(4, [0, 1, 2], [2, 2, 3], BPR(1, 1))
        d = np.zeros((4, 4))
        d[:2, 3] = 1
        with self.assertRaises(ValueError):
            schedule(g, d, slots=2, target=2)
        s = schedule(g, d, slots=3, target=2)
        assert_allclose(s.link_entries[:, 2], [0, 1, 1])

    def test_upward_rounding(self):
        g = Network(2, [0], [1], BPR(1, 2.1))
        with self.assertRaises(ValueError):
            schedule(g, [[0, 1], [0, 0]], slots=1, target=2, step=2)


class InputTests(unittest.TestCase):
    def test_tntp_and_csv(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "sample"
            f.write_text("<NUMBER OF NODES> 2\n<NUMBER OF LINKS> 1\n~ nodes\n1 2 4 5 6 0.15 4 ;")
            g = read_network(f)
            self.assertEqual(g.m, 1)
            f.write_text("Origin 1\n1:0; 2:4;\nOrigin 2\n1:0; 2:0;\n")
            x = read_trips(f, g.n)
            f.write_text("O,D,Ton\n1,2,1.5\n1,2,2.5\n")
            assert_allclose(x, read_od(f, g.n))
            assert_allclose(solve(g, x).flow, [4])
            f.write_text("bad,header")
            with self.assertRaises(ValueError):
                read_od(f, g.n)
