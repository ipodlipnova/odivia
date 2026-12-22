"""Extension contracts on small networks with analytical solutions."""

import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from odivia import BPR, Layer, Network, Sensitivity, UserType, recover, solve, solve_joint
from odivia.experimental import JointResponse, JointScenario, ODBounds, sensor_scores


@dataclass(frozen=True)
class AffineCost:
    """The slope is independent of capacity. Capacity only limits scheduled entries."""

    free_time: np.ndarray
    slope: np.ndarray
    capacity: np.ndarray

    def broadcast(self, m):
        return type(self)(
            *(np.broadcast_to(field, (m,)) for field in (self.free_time, self.slope, self.capacity))
        )

    def subset(self, keep):
        return type(self)(self.free_time[keep], self.slope[keep], self.capacity[keep])

    def __call__(self, flow):
        return self.free_time + self.slope * flow

    def gradient(self, flow):
        return self.slope

    def integral(self, flow):
        return self.free_time * flow + self.slope * flow**2 / 2


class AffineWithDerivative(AffineCost):
    def capacity_derivative(self, flow):
        return np.zeros_like(flow)


class CostLawTests(unittest.TestCase):
    def setUp(self):
        cost = AffineCost(np.ones(2), np.array([1.0, 3.0]), np.full(2, 10.0))
        self.network = Network(2, [0, 0], [1, 1], cost)
        self.demand = np.array([[0.0, 4.0], [0.0, 0.0]])
        self.layer = Layer(np.array([4.0, 0.0]), (UserType((0,)),))

    def test_equilibrium_and_responses_share_the_same_parallel_links(self):
        # At a tie, f0 = 3*f1 and f0 + f1 = 4.
        equilibrium = solve(self.network, self.demand, method="paths")
        self.assertTrue(equilibrium.converged)
        assert_allclose(equilibrium.flow, [3, 1])
        self.assertAlmostEqual(equilibrium.potential, 10)
        response = Sensitivity(equilibrium, eta=0)
        assert_allclose(response.forward(self.demand / 4), [0.75, 0.25])
        bounds = ODBounds([(self.network, equilibrium.flow)], [4, 0], [0, 4])
        interval = bounds.range(0, 1)
        assert_allclose([interval.minimum, interval.maximum], [4, 4])
        with self.assertRaises(ValueError):
            response.forward(self.demand.T)
        self.assertEqual(bounds.range(1, 0).maximum, 0)

    def test_custom_cost_must_have_positive_free_times_and_capacities(self):
        for free_time, capacity in ((0.0, 1.0), (1.0, 0.0), (np.nan, 1.0)):
            with (
                self.subTest(free_time=free_time, capacity=capacity),
                self.assertRaises(ValueError),
            ):
                cost = AffineCost(np.array([free_time]), np.ones(1), np.array([capacity]))
                Network(2, [0], [1], cost)

    def test_removal_preserves_cost_law_and_original_edge_order(self):
        reduced = self.network.without(np.int64(0))
        self.assertIsInstance(reduced.cost, AffineCost)
        assert_allclose(solve(reduced, self.demand).times, [13])
        assert_array_equal(self.network.cost.slope, [1, 3])

    def test_joint_solver_does_not_split_distinct_links_by_capacity(self):
        result = solve_joint(self.network, [self.layer], [0, 4], [[True, True]])
        self.assertTrue(result.converged)
        assert_allclose(result.flow, [3, 1])

    def test_integer_gradient_is_a_valid_affine_law(self):
        cost = AffineCost(np.ones(2), np.array([1, 3]), np.full(2, 10))
        net = Network(2, [0, 0], [1, 1], cost)
        result = solve(net, self.demand, method="paths")
        assert_allclose(Sensitivity(result, eta=0).forward(self.demand / 4), [0.75, 0.25])

    def test_invalid_cost_gradient_is_rejected_before_factorization(self):
        eq = solve(self.network, self.demand, method="paths")
        for slopes in ([np.nan, 3], [-1, 3], [1, 3, 4]):
            with (
                self.subTest(slopes=slopes),
                patch.object(AffineCost, "gradient", return_value=np.array(slopes)),
                self.assertRaisesRegex(ValueError, "link slopes"),
            ):
                Sensitivity(eq)

    def test_capacity_derivative_is_specific_to_the_law(self):
        # With one route per mode, the joint response is well defined.
        layers = (Layer(np.array([4.0, 0.0]), (UserType((0,)), UserType((1,)))),)
        modes = np.eye(2, dtype=bool)
        scenario = JointScenario(self.network, layers, np.array([0.0, 4.0]), modes)
        with self.assertRaisesRegex(TypeError, "capacity_derivative"):
            scenario.linearize()
        cost = self.network.cost
        custom = AffineWithDerivative(cost.free_time, cost.slope, cost.capacity)
        network = Network(2, [0, 0], [1, 1], custom)
        response = JointScenario(network, layers, np.array([0.0, 4.0]), modes).linearize()
        assert_allclose(response.forward(capacity=[1, 0]).flow, [0, 0])
        assert_allclose(response.adjoint([1, 0])["capacity"], [0, 0])


class InputAndStateTests(unittest.TestCase):
    def test_boolean_masks_are_distinct_from_indices(self):
        network = Network(2, [0], [1], BPR(10, 1))
        bounds = ODBounds([(network, [1])], [1, 0], [0, 1])
        for invalid in (False, np.bool_(False)):
            with self.subTest(index=type(invalid)):
                with self.assertRaises(IndexError):
                    network.without(invalid)
                with self.assertRaises(ValueError):
                    bounds.range(invalid, 1)
                with self.assertRaises(ValueError):
                    sensor_scores([[1.0]], [], [invalid])
                layer = Layer(np.array([1.0, 0.0]), (UserType((invalid,)),))
                with self.assertRaises(ValueError):
                    solve_joint(network, [layer], [0, 1], [[True]])

    def test_reusing_an_equilibrium_requires_the_original_scenario(self):
        network = Network(2, [0, 0], [1, 1], BPR(100, [1, 3], alpha=0))
        access = np.zeros(2)
        layer = Layer([10, 0], (UserType((0,), access), UserType((1,))))
        case = JointScenario(network, (layer,), np.array([0, 10]), np.eye(2, dtype=bool))
        old = case.solve()
        JointResponse(case, old)
        new = replace(case, layers=(replace(layer, gamma=2),))
        with self.assertRaisesRegex(ValueError, "scenario"):
            JointResponse(new, old)
        change = new.linearize().forward(time=[1, 0])
        share = 1 / (1 + np.exp(-1))
        self.assertAlmostEqual(change.flow[0], -5 * share * (1 - share))
        access[0] = 0.25
        with self.assertRaisesRegex(ValueError, "scenario"):
            JointResponse(case, old)

    def test_repeated_fits_have_independent_moments(self):
        network = Network(4, [0, 0, 1, 1], [2, 3, 2, 3], BPR(10, 1))
        initial = np.zeros((4, 4))
        initial[:2, 2:] = 5
        original = initial.copy()

        def fit(count):
            return recover(
                network,
                initial,
                [count, np.nan, np.nan, np.nan],
                [True, False, False, False],
                steps=3,
                rate=0.25,
            )

        first = fit(7.0)
        opposite = fit(3.0)
        repeated = fit(7.0)
        self.assertGreater(first.best.demand[0, 2], opposite.best.demand[0, 2])
        assert_array_equal(first.objective, repeated.objective)
        assert_array_equal(first.best.demand, repeated.best.demand)
        assert_array_equal(initial, original)
