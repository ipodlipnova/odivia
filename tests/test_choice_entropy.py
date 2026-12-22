"""Independent checks for the choice and accelerated dual calculations."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse

from odivia import distribute, logsum, nested_logsum, share_jacobian, solve_entropy


class ChoiceTests(unittest.TestCase):
    def test_common_cost_and_utility_shifts_preserve_choice(self):
        cost = [1.0, 1.0, 1.0]
        _, expected = logsum(cost, beta=[0, 1, 0])
        _, actual = logsum([1e16] * 3, beta=[0, 1, 0])
        assert_allclose(actual, expected)
        _, expected = logsum([1.0, 2.0, 3.0])
        _, actual = logsum([1.0, 2.0, 3.0], beta=1e16)
        assert_allclose(actual, expected)
        _, nested = nested_logsum(cost, [0, 0, 1], [1, 1], beta=1e16)
        assert_allclose(nested, np.full(3, 1 / 3))

    def test_scale_one_matches_flat_logit(self):
        cost = [[3.0, 1.0, 6.0], [2.0, np.inf, np.inf], [np.inf] * 3]
        opts = {"alpha": 0.3, "beta": [0.1, 0.3, -0.5], "level": 1.5}
        c, p = nested_logsum(cost, [1, 0, 0], [1, 1], **opts)
        expected_c, expected_p = logsum(cost, **opts)
        assert_allclose(c, expected_c)
        assert_allclose(p, expected_p)

    def test_nested_shares_are_cost_derivatives(self):
        cost = np.array([4.0, 7.0, 8.0, 4.0])

        def model(x):
            return nested_logsum(x, [0, 1, 0, 1], [0.8, 0.3], alpha=0.3, beta=[1, 0, 0, 0])

        h = 1e-5
        fd = [(model(cost + h * v)[0] - model(cost - h * v)[0]) / (2 * h) for v in np.eye(4)]
        assert_allclose(model(cost)[1], fd, atol=1e-9)
        self.assertAlmostEqual(model(cost)[1].sum(), 1.0)

    def test_share_jacobian(self):
        c = np.array([[5.0, 8.0, 3.0], [9.0, np.inf, 4.0]])

        def p(x):
            return logsum(x, alpha=0.2)[1]

        h = 1e-5
        jac = share_jacobian(p(c), 0.2)
        fd = np.stack([(p(c + h * v) - p(c - h * v)) / (2 * h) for v in np.eye(3)], axis=-1)
        assert_allclose(jac, fd, atol=1e-10)
        assert_allclose(jac.sum(-2), 0, atol=1e-15)

    def test_bad_choices(self):
        for nests, scales in [([1, 1], [1]), ([0, 1], [0.8, 0]), ([0], [1]), ([0, 0], [2])]:
            with self.assertRaises(ValueError):
                nested_logsum([2, 4], nests, scales)
        with self.assertRaises(ValueError):
            share_jacobian([0, 0])


class EntropyTests(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
        self.x = np.array([0.3, 0.2, 0.1, 0.4])
        self.z = np.array([0.05, -0.10, 0.10, -0.05])
        self.c = self.A.T @ self.z - np.log(self.x)
        self.b = self.A @ self.x
        self.options = {
            "gamma": 1,
            "certificate": [1, 1, 0, 0],
            "feasible": [0.2, 0.3, 0.2, 0.3],
            "radius": 0.16,
            "gap_bound": 0.1,
            "epsilon": 1e-5,
            "delta": 0.1,
            "seed": 42,
        }

    def run_solver(self, **kwargs):
        return solve_entropy(sparse.csr_matrix(self.A), self.b, self.c, **(self.options | kwargs))

    def test_known_solution_and_independent_wilson(self):
        wilson = distribute(self.c.reshape(2, 2), self.b[:2], self.b[2:])
        assert_allclose(wilson.ravel(), self.x, atol=2e-10)
        for blocks in (None, [[0, 1], [2, 3]], [[0, 2, 1, 3]]):
            r = self.run_solver(blocks=blocks)
            self.assertTrue(r.schedule_complete)
            self.assertLess(r.residual, 1e-7)
            assert_allclose(r.response, self.x, atol=1e-7)
            self.assertAlmostEqual(r.sum_exp, 1 - self.b @ self.z, places=9)

    def test_lazy_state_matches_dense_recurrence(self):
        ids = [[0, 1], [2, 3]]
        order = [1, 0, 1, 0, 0, 1, 1]
        with patch("odivia.entropy._Alias.draw", side_effect=order):
            result = self.run_solver(blocks=ids, max_steps=len(order))
        v = u = np.zeros(4)
        time = 0.16**2 / 0.2
        kappa = 2 * np.log(2) * np.array([0.5, 0.6])
        for j in order:
            root = np.sqrt(kappa) + np.sqrt(10 * 0.16**2 / (0.1 * time))
            m = root.sum()
            a = (1 + np.sqrt(1 + 4 * time * m * m)) / (2 * m * m)
            y = (time * u + a * v) / (time + a)
            time += a
            g = self.A @ np.exp(self.A.T @ y - self.c) - self.b
            g[ids[1 - j]] = 0
            u = y - g / root[j] ** 2
            v = v - a * m * g / root[j]
        assert_allclose(result.dual, u, atol=2e-15)
        self.assertFalse(result.schedule_complete)

    def test_dual_identity_at_anchor(self):
        a = self.run_solver(max_steps=0)
        q = np.array(self.options["certificate"])
        b = self.run_solver(anchor=-np.log(a.response.sum()) * q, max_steps=0)
        self.assertAlmostEqual(b.sum_exp, a.log_sum_exp + 1.0)
        assert_allclose(b.response, a.probabilities)
        self.assertFalse(a.schedule_complete)
        r = self.run_solver(anchor=self.z, radius=0)
        self.assertTrue(r.schedule_complete)
        self.assertEqual(r.steps, 0)

    def test_invalid_certificates_and_blocks(self):
        for invalid in [
            {"feasible": self.x * 2},
            {"certificate": np.ones(4)},
            {"delta": 1},
            {"blocks": [[0, 0], [2, 3]]},
            {"blocks": [[0], [1]]},
            {"gamma": 0},
        ]:
            with self.assertRaises(ValueError):
                self.run_solver(**invalid)
