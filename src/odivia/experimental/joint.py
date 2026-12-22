"""Experimental local derivatives of the joint model on a fixed, unique-route branch."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .._validation import vector
from ..hierarchy import DEFAULT_JOINT_LIMIT, Layer, solve_joint
from ..network import Network

_DEFAULT_JOINT_TOL = 1e-10
_DEFAULT_TIE_TOL = 1e-8  # Absolute cost difference.
_DEFAULT_FEASIBILITY_TOL = 1e-6  # Absolute number of trips.


@dataclass(frozen=True)
class JointScenario:
    """A network, layers, shared attractions and mode masks for solve_joint."""

    network: Network
    layers: tuple[Layer, ...]
    arrivals: np.ndarray
    modes: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "arrivals", np.asarray(self.arrivals, dtype=float))
        object.__setattr__(self, "modes", np.asarray(self.modes))

    def solve(self, *, tol=_DEFAULT_JOINT_TOL, max_iter=DEFAULT_JOINT_LIMIT):
        """Return the joint equilibrium and the numerical gap."""
        return solve_joint(
            self.network, self.layers, self.arrivals, self.modes, tol=tol, max_iter=max_iter
        )

    def linearize(
        self,
        *,
        tol=_DEFAULT_JOINT_TOL,
        max_iter=DEFAULT_JOINT_LIMIT,
        tie_tol=_DEFAULT_TIE_TOL,
        feasibility_tol=_DEFAULT_FEASIBILITY_TOL,
    ):
        """Solve this scenario and construct a local response if eligible."""
        return JointResponse(
            self,
            self.solve(tol=tol, max_iter=max_iter),
            tie_tol=tie_tol,
            feasibility_tol=feasibility_tol,
        )


@dataclass(frozen=True)
class Change:
    trips: tuple  # by layer, type, origin, destination
    demand: np.ndarray
    mode_trips: np.ndarray
    flow: np.ndarray


def _independent_rows(layers, origins, destinations, n, layer_count):
    """Delete one redundant marginal per component of the bipartite support."""
    size = (layer_count + 1) * n
    left, right = layers * n + origins, layer_count * n + destinations
    graph = sp.csr_matrix((np.ones(left.size), (left, right)), shape=(size, size))
    _, component = connected_components(graph, directed=False)
    keep = np.ones(size, dtype=bool)
    keep[np.unique(component, return_index=True)[1]] = False
    rows = np.r_[left, right]
    cols = np.tile(np.arange(left.size), 2)
    return sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(size, left.size))[keep]


def _unique_route(case, times, trees, cell, tol):
    layer_id, type_id, origin, destination = cell
    eligible = case.layers[layer_id].types[type_id].modes
    costs = np.array([trees[mode][0][origin, destination] for mode in eligible])
    if not np.isfinite(costs.min()):
        raise ValueError(f"unreachable positive demand at {cell}")
    best = np.flatnonzero(costs <= costs.min() + tol)
    if len(best) != 1:
        raise ValueError(f"mode tie at {cell}: the smooth branch is ambiguous")
    mode = eligible[best[0]]
    network = case.network
    distances, parents = trees[mode]
    # Check every predecessor up the selected path, including parallel arcs.
    active = (
        case.modes[mode]
        & np.isfinite(distances[origin, network.head])
        & np.isclose(
            distances[origin, network.tail] + times,
            distances[origin, network.head],
            atol=tol,
            rtol=0,
        )
    )
    path = []
    node = destination
    while node != origin:
        if np.count_nonzero(active & (network.head == node)) != 1:
            raise ValueError(f"route tie at {cell}: the smooth branch is ambiguous")
        edge = int(parents[origin, node])
        path.append(edge)
        node = network.tail[edge]
    return mode, tuple(reversed(path))


def _positive_cells(case, equilibrium, tolerance):
    """Enumerate positive type-specific OD entries in layer and row-major order."""
    n = case.network.n
    for layer_id, (layer, trips) in enumerate(zip(case.layers, equilibrium.trips, strict=True)):
        if (
            trips.shape != (len(layer.types), n, n)
            or not np.isfinite(trips).all()
            or (trips < 0).any()
        ):
            raise ValueError("invalid type-specific volumes")
        if np.max(abs(trips.sum((0, 2)) - layer.productions)) > tolerance:
            raise ValueError("inconsistent production totals")
        for type_id, origin, destination in zip(*np.nonzero(trips), strict=True):
            cell = (layer_id, int(type_id), int(origin), int(destination))
            yield cell, trips[type_id, origin, destination], layer.gamma


class JointResponse:
    """Differentiate the joint potential, fixing productions and attractions.

    Each free type-specific OD volume must be positive and use one strict
    minimum-cost route. Link times, capacities and access costs may
    change, as may the positive layer entropy scales. The adjoint maps a
    link residual to gradients in those inputs. The cost law must provide
    capacity_derivative(flow) for the capacity gradient.
    """

    def __init__(
        self,
        case: JointScenario,
        equilibrium,
        *,
        tie_tol=_DEFAULT_TIE_TOL,
        feasibility_tol=_DEFAULT_FEASIBILITY_TOL,
    ):
        if not equilibrium.converged:
            raise ValueError("the joint equilibrium has not converged")
        if not 0 <= tie_tol < np.inf or not 0 < feasibility_tol < np.inf:
            raise ValueError("invalid tolerances")
        self.base = equilibrium
        network = case.network
        if (
            len(case.layers) != len(equilibrium.trips)
            or equilibrium.mode_flows.shape != case.modes.shape
        ):
            raise ValueError("the equilibrium dimensions do not match this scenario")
        times = network.cost(equilibrium.flow)
        equilibrium._check_scenario(network, case.layers, case.arrivals, case.modes, times)
        trees = [network.shortest(times, mode) for mode in case.modes]
        cells, values, scales, edges, columns, routes = [], [], [], [], [], []
        for cell, volume, scale in _positive_cells(case, equilibrium, feasibility_tol):
            mode, path = _unique_route(case, times, trees, cell, tie_tol)
            edges.extend(path)
            columns.extend([len(cells)] * len(path))
            routes.append((mode, path))
            cells.append(cell)
            scales.append(scale)
            values.append(volume)
        if not cells:
            raise ValueError("need a nonempty positive support")
        if np.max(abs(equilibrium.demand.sum(0) - case.arrivals)) > feasibility_tol:
            raise ValueError("inconsistent arrival totals")
        self.cells, self.routes = tuple(cells), tuple(routes)
        self.A = sp.csc_matrix(
            (np.ones(len(edges)), (edges, columns)), shape=(network.m, len(cells))
        )
        if np.max(abs(self.A @ np.array(values) - equilibrium.flow)) > feasibility_tol:
            raise ValueError("the selected branch does not reproduce the base flow")
        layer_ids, _, origins, destinations = np.asarray(cells).T
        self.B = _independent_rows(layer_ids, origins, destinations, network.n, len(case.layers))
        # Mixed derivative of gamma_r * d * (log d - 1) in d and gamma_r.
        self._entropy = sp.csr_matrix(
            (np.log(values), (np.arange(len(cells)), layer_ids)),
            shape=(len(cells), len(case.layers)),
        )
        slope = vector(network.cost.gradient(equilibrium.flow), network.m, "link slopes")
        derivative = getattr(network.cost, "capacity_derivative", None)
        if not callable(derivative):
            raise TypeError("JointResponse requires a cost law with capacity_derivative(flow)")
        self.capacity_effect = vector(
            derivative(equilibrium.flow), network.m, "capacity derivative", nonnegative=False
        )
        curvature = np.asarray(scales) / values
        if not np.isfinite(curvature).all():
            raise ValueError("nonfinite entropy curvature, check the scale of OD volumes")
        hessian = sp.diags(curvature) + self.A.T @ sp.diags(slope) @ self.A
        saddle = sp.bmat([[hessian, self.B.T], [self.B, None]], format="csc")
        self._lu = splu(saddle)

    def _solve(self, rhs, trans="N"):
        augmented_rhs = np.r_[rhs, np.zeros(self.B.shape[0])]
        return self._lu.solve(augmented_rhs, trans=trans)[: len(self.cells)]

    def forward(self, *, time=None, capacity=None, access=None, gamma=None):
        """time is additive travel cost at fixed flow, access follows self.cells."""
        edge_count = self.A.shape[0]
        direct = np.zeros(edge_count)
        if time is not None:
            direct += vector(time, edge_count, "time", nonnegative=False)
        if capacity is not None:
            direct += self.capacity_effect * vector(
                capacity, edge_count, "capacity", nonnegative=False
            )
        gradient = self.A.T @ direct
        if access is not None:
            gradient += vector(access, len(self.cells), "access", nonnegative=False)
        if gamma is not None:
            gradient += self._entropy @ vector(
                gamma, self._entropy.shape[1], "gamma", nonnegative=False
            )
        changes = self._solve(-gradient)
        trips = tuple(np.zeros_like(volume) for volume in self.base.trips)
        modes = np.zeros_like(self.base.mode_trips)
        for change, (layer_id, type_id, origin, destination), (mode, _) in zip(
            changes, self.cells, self.routes, strict=True
        ):
            trips[layer_id][type_id, origin, destination] = change
            modes[mode, origin, destination] += change
        return Change(trips, modes.sum(0), modes, self.A @ changes)

    def adjoint(self, residual):
        """Differentiate a scalar loss whose derivative with respect to f is residual."""
        link_residual = vector(residual, self.A.shape[0], "residual", nonnegative=False)
        access = self._solve(-self.A.T @ link_residual, trans="T")
        time = self.A @ access
        return {
            "time": time,
            "capacity": self.capacity_effect * time,
            "access": access,
            "gamma": self._entropy.T @ access,
        }
