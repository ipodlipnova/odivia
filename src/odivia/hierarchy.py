"""Joint trip distribution, type choice, mode selection and Wardrop loading."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from ._validation import MATRIX_NDIM, is_index, vector
from .balance import DEFAULT_BALANCE_TOL, Margins, balance_costs
from .choice import logsum


@dataclass(frozen=True)
class UserType:
    """Travel modes available to this type and a fixed additive cost.

    Access may be a scalar, an origin vector or an OD matrix. Infinite
    access forbids this type for a particular origin or OD pair.
    """

    modes: tuple[int, ...]
    access: float | np.ndarray = 0.0


@dataclass(frozen=True)
class Layer:
    productions: np.ndarray
    types: tuple[UserType, ...]
    gamma: float = 1.0


def _snapshot(values):
    """Copy numeric inputs without retaining aliases to caller-owned arrays."""
    array = np.asarray(values, dtype=float)
    return array.shape, array.tobytes()


def _scenario_key(network, layers, attractions, modes, times):
    # The network owns the cost law. Record its evaluated costs as well, so
    # changes inside a custom law that affect the base travel times are visible.
    populations = tuple(
        (
            _snapshot(layer.productions),
            float(layer.gamma),
            tuple((tuple(user.modes), _snapshot(user.access)) for user in layer.types),
        )
        for layer in layers
    )
    return network, populations, _snapshot(attractions), _snapshot(modes), _snapshot(times)


@dataclass(frozen=True)
class JointEquilibrium:
    trips: tuple[np.ndarray, ...]  # layer -> [type, origin, destination]
    mode_trips: np.ndarray  # [mode, origin, destination]
    mode_flows: np.ndarray  # [mode, edge]
    gap: float
    potentials: np.ndarray
    converged: bool
    _scenario: tuple | None = field(default=None, repr=False, compare=False, kw_only=True)

    def _check_scenario(self, network, layers, attractions, modes, times):
        if self._scenario != _scenario_key(network, layers, attractions, modes, times):
            raise ValueError("the equilibrium belongs to a different or changed scenario")

    @property
    def flow(self):
        return self.mode_flows.sum(0)

    @property
    def demand(self):
        return self.mode_trips.sum(0)


DEFAULT_JOINT_LIMIT = 500
_GAP_ROUNDOFF = 1e-10  # Permit cancellation relative to the potential magnitude.


def _access_costs(layer, node_count, mode_count):
    """Expand each type's scalar, origin vector or OD table to the full grid."""
    if not layer.types:
        raise ValueError("a layer needs at least one type")
    offsets = []
    for user in layer.types:
        if not user.modes or not all(is_index(k, mode_count) for k in user.modes):
            raise ValueError("each type needs valid mode indices")
        cost = np.asarray(user.access, float)
        if np.isnan(cost).any() or np.isneginf(cost).any():
            raise ValueError("invalid access costs")
        if cost.ndim == 1:
            cost = cost[:, None]
        cost = np.broadcast_to(cost, (node_count, node_count)).copy()
        np.fill_diagonal(cost, np.inf)
        offsets.append(cost)
    return np.stack(offsets)


def _parallel_splits(network, modes):
    """Split interchangeable resources only when the cost law admits this rule."""
    parallel_key = getattr(network.cost, "parallel_key", None)
    if parallel_key is None:
        return []
    groups = {}
    for edge in range(network.m):
        key = (network.tail[edge], network.head[edge], parallel_key(edge), modes[:, edge].tobytes())
        groups.setdefault(key, []).append(edge)
    splits = []
    for edges in groups.values():
        if len(edges) > 1:
            capacities = network.cost.capacity[edges]
            splits.append((edges, capacities / capacities.sum()))
    return splits


@dataclass(frozen=True)
class _Loading:
    """The three views of an assignment must advance by the same step."""

    trips: tuple[np.ndarray, ...]
    mode_trips: np.ndarray
    mode_flows: np.ndarray

    @property
    def flow(self):
        return self.mode_flows.sum(0)

    def interpolate(self, candidate, step):
        def mix(current, proposed):
            return (1 - step) * current + step * proposed

        return _Loading(
            tuple(mix(x, y) for x, y in zip(self.trips, candidate.trips, strict=True)),
            mix(self.mode_trips, candidate.mode_trips),
            mix(self.mode_flows, candidate.mode_flows),
        )


def _select_modes(layer, distances):
    """Return mode IDs for each type and OD pair. Ties follow input order."""
    choices = []
    for user in layer.types:
        eligible = np.asarray(user.modes)
        choices.append(eligible[distances[eligible].argmin(axis=0)])
    return np.stack(choices)


class _JointOracle:
    """Solve the entropy problem at fixed link times. Reuse the feasible support."""

    def __init__(self, network, layers, attractions, modes):
        self.network = network
        self.layers = layers
        self.modes = np.asarray(modes)
        if (
            not layers
            or self.modes.ndim != MATRIX_NDIM
            or not len(self.modes)
            or self.modes.shape[1] != network.m
            or self.modes.dtype.kind != "b"
        ):
            raise ValueError("specify layers and a boolean mode-by-edge matrix")
        self.productions = np.stack(
            [vector(layer.productions, network.n, "productions") for layer in layers]
        )
        self.attractions = vector(attractions, network.n, "attractions")
        self.scales = np.array([layer.gamma for layer in layers], float)
        if not np.isfinite(self.scales).all() or (self.scales <= 0).any():
            raise ValueError("every layer needs a positive entropy scale")
        self.row_scales = np.repeat(self.scales, network.n)
        self.access = [_access_costs(layer, network.n, len(self.modes)) for layer in layers]
        # Unavailable cells carry zero mass. Avoid multiplying 0 by infinity.
        self.linear = [np.where(np.isfinite(cost), cost, 0.0) for cost in self.access]
        self.splits = _parallel_splits(network, self.modes)
        self.margins = None

    def _distribute(self, distances, choices):
        aggregate_costs, shares = [], []
        for modes, access, scale in zip(choices, self.access, self.scales, strict=True):
            best = np.take_along_axis(distances, modes, axis=0)
            cost, probabilities = logsum(np.moveaxis(best + access, 0, -1), alpha=1 / scale)
            aggregate_costs.append(cost)
            shares.append(np.moveaxis(probabilities, -1, 0))
        costs = np.vstack(aggregate_costs)
        if self.margins is None:
            self.margins = Margins(self.productions.ravel(), self.attractions, np.isfinite(costs))
        demand = balance_costs(costs, self.margins, self.row_scales)
        demand = demand.reshape(len(self.layers), self.network.n, self.network.n)
        trips = tuple(prob * volume for prob, volume in zip(shares, demand, strict=True))
        for by_type, access, volume, modes in zip(trips, self.access, demand, choices, strict=True):
            if not np.allclose(by_type.sum(0), volume, rtol=DEFAULT_BALANCE_TOL, atol=0):
                raise FloatingPointError("type choice failed to conserve OD volumes")
            reachable = np.isfinite(np.take_along_axis(distances, modes, axis=0))
            if ((by_type == 0) & (volume > 0) & np.isfinite(access) & reachable).any():
                raise FloatingPointError("type weights underflowed; check entropy scales")
        return trips

    def load(self, times):
        trees = [self.network.shortest(times, available) for available in self.modes]
        distances = np.stack([distance for distance, _ in trees])
        choices = [_select_modes(layer, distances) for layer in self.layers]
        trips = self._distribute(distances, choices)
        mode_trips = np.zeros_like(distances)
        for mode in range(len(self.modes)):
            for by_type, winners in zip(trips, choices, strict=True):
                mode_trips[mode] += np.where(winners == mode, by_type, 0).sum(0)
        mode_flows = np.stack(
            [
                self.network.load(volume, parents)
                for volume, (_, parents) in zip(mode_trips, trees, strict=True)
            ]
        )
        for edges, weights in self.splits:
            mode_flows[:, edges] = mode_flows[:, edges].sum(1, keepdims=True) * weights
        return _Loading(trips, mode_trips, mode_flows)

    def check_balances(self, loading):
        """Check the final iterate, including any interpolation and mode aggregation."""
        departures = np.stack([trips.sum(axis=(0, 2)) for trips in loading.trips])
        arrivals = loading.mode_trips.sum(axis=(0, 1))
        tolerance = self.productions.sum() * DEFAULT_BALANCE_TOL
        if not np.allclose(departures, self.productions, atol=tolerance, rtol=0):
            raise FloatingPointError("joint assignment failed to conserve productions")
        if not np.allclose(arrivals, self.attractions, atol=tolerance, rtol=0):
            raise FloatingPointError("joint assignment failed to conserve attractions")

    def choice_value(self, loading):
        return sum(
            (cost * volume + scale * (xlogy(volume, volume) - volume)).sum()
            for scale, cost, volume in zip(self.scales, self.linear, loading.trips, strict=True)
        )

    def line_search(self, current, candidate):
        """Minimize the joint potential along a feasible segment."""
        base_flow, target_flow = current.flow, candidate.flow
        flow_change = target_flow - base_flow
        changes = [y - x for x, y in zip(current.trips, candidate.trips, strict=True)]

        def slope(step):
            times = self.network.cost((1 - step) * base_flow + step * target_flow)
            derivative = times @ flow_change
            for scale, cost, old, new, change in zip(
                self.scales, self.linear, current.trips, candidate.trips, changes, strict=True
            ):
                volume = (1 - step) * old + step * new
                derivative += (cost * change + scale * xlogy(change, volume)).sum()
            return derivative

        return 1.0 if slope(1) <= 0 else brentq(slope, 0, 1)


def solve_joint(network, layers, attractions, modes, *, tol=1e-8, max_iter=DEFAULT_JOINT_LIMIT):
    """Minimize the potential in Theorem 1.6 by partial linearization.

    modes[k,e] indicates whether mode k may use link e. A shared link has
    common congestion. tol bounds the absolute gap in potential units.
    """
    if not 0 < tol < np.inf or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError("invalid joint solver parameters")
    oracle = _JointOracle(network, layers, attractions, modes)
    current = oracle.load(network.cost.free_time)
    history = []
    for iteration in range(max_iter + 1):
        flow = current.flow
        times = network.cost(flow)
        value = oracle.choice_value(current)
        history.append(network.cost.integral(flow).sum() + value)
        candidate = oracle.load(times)
        gap = float(value - oracle.choice_value(candidate) - (candidate.flow - flow) @ times)
        if not np.isfinite(gap) or gap < -max(tol, _GAP_ROUNDOFF * abs(history[-1])):
            raise ArithmeticError("invalid joint gap; check numerical scaling")
        if gap <= tol or iteration == max_iter:
            oracle.check_balances(current)
            return JointEquilibrium(
                current.trips,
                current.mode_trips,
                current.mode_flows,
                max(gap, 0.0),
                np.array(history),
                gap <= tol,
                _scenario=_scenario_key(network, layers, attractions, modes, times),
            )
        step = oracle.line_search(current, candidate)
        current = current.interpolate(candidate, step)
