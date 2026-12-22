"""Numerical regression tests for the joint response and the synthetic experiment."""

import unittest
from dataclasses import replace

import numpy as np
from experiment import (
    FIRST,
    TRUE,
    UNIT,
    design,
    finite_differences,
    fit,
    local_matrix,
    matched_readings,
    relative_error,
    run,
)
from noise import study
from numpy.testing import assert_allclose
from scenario import city

from odivia import BPR, Layer, Network, UserType
from odivia.experimental import JointResponse, JointScenario


class TestResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = run([0.0, 0.0])

    def test_derivatives_of_wait_and_capacity(self):
        for h in (0.02, 0.01):
            self.assertLess(float(finite_differences(h).max()), 2e-4)

    def test_entropy_scales(self):
        g = np.array([2.0, 1.5])
        h = 0.001
        for direction in np.eye(2):
            a, b = [city(gamma=g + step * direction).solve() for step in (h, -h)]
            self.assertTrue(a.converged and b.converged)
            response = self.s.forward(gamma=direction)
            for name in ("flow", "demand", "mode_trips"):
                fd = (getattr(a, name) - getattr(b, name)) / (2 * h)
                self.assertLess(relative_error(getattr(response, name), fd), 3e-4)

    def test_access_cost(self):
        idx = self.s.cells.index((0, 0, 0, 3))
        v = np.eye(len(self.s.cells))[idx]
        h = 0.01

        def perturb(eps):
            case = city()
            cost = np.zeros((5, 5))
            cost[0, 3] = eps
            workers, students = case.layers
            car, transit = workers.types
            workers = replace(workers, types=(replace(car, access=cost), transit))
            return replace(case, layers=(workers, students)).solve().flow

        fd = (perturb(h) - perturb(-h)) / (2 * h)
        self.assertLess(relative_error(self.s.forward(access=v).flow, fd), 2e-4)

    def test_balances_and_mode_substitution(self):
        change = self.s.forward(time=UNIT[4])
        for layer in change.trips:
            assert_allclose(layer.sum((0, 2)), 0, atol=1e-10)
        assert_allclose(change.demand.sum(0), 0, atol=1e-10)
        assert_allclose(change.demand, sum(t.sum(0) for t in change.trips), atol=1e-10)
        self.assertGreater(change.mode_trips[0, 0, 3], 0)
        self.assertLess(change.mode_trips[1, 0, 3], 0)
        self.assertLess(change.demand[0, 3], 0)

    def test_margin_prices_cancel(self):
        cost = [1.2 * r + 0.1 * i - j for r, _, i, j in self.s.cells]
        change = self.s.forward(access=cost)
        assert_allclose(change.flow, 0, atol=1e-11)

    def test_adjoint(self):
        rng = np.random.default_rng(42)
        r = rng.normal(size=8)
        directions = {
            "time": rng.normal(size=8),
            "capacity": rng.normal(size=8),
            "access": rng.normal(size=len(self.s.cells)),
            "gamma": rng.normal(size=2),
        }
        gradients = self.s.adjoint(r)
        lhs = r @ self.s.forward(**directions).flow
        rhs = sum(gradients[k] @ v for k, v in directions.items())
        assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-11)

    def test_unconverged_base_refused(self):
        with self.assertRaisesRegex(ValueError, "converged"):
            JointResponse(city(), replace(self.s.base, converged=False))

    def test_ties_refused(self):
        net = Network(2, [0, 0], [1, 1], BPR(1, [1, 1], 0))
        for modes, message in [
            (np.ones((1, 2), bool), "route tie"),
            (np.eye(2, dtype=bool), "mode tie"),
        ]:
            layer = Layer([1, 0], (UserType(tuple(range(len(modes)))),))
            case = JointScenario(net, (layer,), np.array([0, 1]), modes)
            with self.assertRaisesRegex(ValueError, message):
                JointResponse(case, case.solve())


class TestExperiment(unittest.TestCase):
    def test_matched_alternatives_and_design(self):
        capacity, wait, expanded = matched_readings()
        self.assertAlmostEqual(capacity * 10, 2.824966, places=4)
        delta = abs(wait - expanded)
        self.assertLess(delta[FIRST], 1e-6)
        self.assertGreater(delta[0], delta[1])
        self.assertGreater(delta[1], 100 * delta[3])
        scores = design(local_matrix(run([0, 0])))
        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[0], 50 * scores[3])

    def test_two_unknowns_and_unseen_links(self):
        truth = run(TRUE).base.flow
        sensors = [FIRST, 1]
        estimate, result = fit(truth[sensors], sensors)
        assert_allclose(estimate, TRUE, atol=1e-5)
        unseen = np.setdiff1d(np.arange(8), sensors)
        self.assertEqual(len(unseen), 6)
        assert_allclose(result.base.flow[unseen], truth[unseen], atol=1e-5)
        with self.assertRaises(ValueError):
            fit(truth[sensors], [FIRST, FIRST])

    def test_paired_trials(self):
        for row in study(draws=2, seed=7).values():
            self.assertEqual(row["failed"], 0)
            self.assertGreater(row["scaled_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
