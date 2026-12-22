"""Experimental local derivatives of the joint model on a fixed, unique-route branch."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ..hierarchy import Layer, solve_joint
from ..network import Network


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

    def solve(self, *, tol=1e-10, max_iter=500):
        """Return the joint equilibrium and the numerical gap."""
        return solve_joint(self.network, self.layers, self.arrivals, self.modes,
                           tol=tol, max_iter=max_iter)

    def linearize(self, *, tol=1e-10, max_iter=500, tie_tol=1e-8, feasibility_tol=1e-6):
        """Solve this scenario and construct a local response if eligible."""
        return JointResponse(self, self.solve(tol=tol, max_iter=max_iter),
                             tie_tol=tie_tol, feasibility_tol=feasibility_tol)


@dataclass(frozen=True)
class Change:
    trips: tuple    # by layer, type, origin, destination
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
    return sp.csr_matrix((np.ones(rows.size), (rows, cols)),
                         shape=(size, left.size))[keep]


def _unique_route(case, times, trees, cell, tol):
    r, t, i, j = cell
    ids = case.layers[r].types[t].modes
    costs = np.array([trees[k][0][i, j] for k in ids])
    if not np.isfinite(costs.min()):
        raise ValueError(f"unreachable positive demand at {cell}")
    best = np.flatnonzero(costs <= costs.min() + tol)
    if len(best) != 1:
        raise ValueError(f"mode tie at {cell}: the smooth branch is ambiguous")
    k = ids[best[0]]
    net = case.network
    dist, parents = trees[k]
    # Check every predecessor up the selected path, including parallel arcs.
    active = (case.modes[k] & np.isfinite(dist[i, net.head])
              & np.isclose(dist[i, net.tail] + times, dist[i, net.head], atol=tol, rtol=0))
    path = []
    node = j
    while node != i:
        if np.count_nonzero(active & (net.head == node)) != 1:
            raise ValueError(f"route tie at {cell}: the smooth branch is ambiguous")
        e = int(parents[i, node])
        path.append(e)
        node = net.tail[e]
    return k, tuple(reversed(path))


class JointResponse:
    """Differentiate the joint potential, fixing productions and attractions.

    Each free type-specific OD volume must be positive and use one strict
    minimum-cost route. Link times, BPR capacities and access costs may
    change, as may the positive layer entropy scales. The adjoint maps a
    link residual to gradients in those inputs.
    """

    def __init__(self, case: JointScenario, equilibrium, *, tie_tol=1e-8, feasibility_tol=1e-6):
        if not equilibrium.converged:
            raise ValueError("the joint equilibrium has not converged")
        if not 0 <= tie_tol < np.inf or not 0 < feasibility_tol < np.inf:
            raise ValueError("invalid tolerances")
        self.base = equilibrium
        net = case.network
        if (len(case.layers) != len(equilibrium.trips)
                or equilibrium.mode_flows.shape != case.modes.shape):
            raise ValueError("the equilibrium dimensions do not match this scenario")
        times = net.cost(equilibrium.flow)
        trees = [net.shortest(times, mode) for mode in case.modes]
        cells, values, scales, edges, cols, routes = [], [], [], [], [], []
        for r, (layer, trips) in enumerate(zip(case.layers, equilibrium.trips)):
            if (trips.shape != (len(layer.types), net.n, net.n)
                    or not np.isfinite(trips).all() or (trips < 0).any()):
                raise ValueError("invalid type-specific volumes")
            if np.max(abs(trips.sum((0, 2)) - layer.productions)) > feasibility_tol:
                raise ValueError("inconsistent production totals")
            for t, i, j in zip(*np.nonzero(trips)):
                cell = (r, int(t), int(i), int(j))
                mode, path = _unique_route(case, times, trees, cell, tie_tol)
                edges.extend(path)
                cols.extend([len(cells)] * len(path))
                routes.append((mode, path))
                cells.append(cell)
                scales.append(layer.gamma)
                values.append(trips[t, i, j])
        if not cells or min(values) <= 0:
            raise ValueError("need a nonempty positive support")
        if np.max(abs(equilibrium.demand.sum(0) - case.arrivals)) > feasibility_tol:
            raise ValueError("inconsistent arrival totals")
        self.cells, self.routes = tuple(cells), tuple(routes)
        self.A = sp.csc_matrix((np.ones(len(edges)), (edges, cols)), shape=(net.m, len(cells)))
        if np.max(abs(self.A @ np.array(values) - equilibrium.flow)) > feasibility_tol:
            raise ValueError("the selected branch does not reproduce the base flow")
        r, _, i, j = np.asarray(cells).T
        self.B = _independent_rows(r, i, j, net.n, len(case.layers))
        # Mixed derivative of gamma_r * d * (log d - 1) in d and gamma_r.
        self._entropy = sp.csr_matrix(
            (np.log(values), (np.arange(len(cells)), r)), shape=(len(cells), len(case.layers))
        )
        slope = net.cost.gradient(equilibrium.flow)
        self.capacity_effect = -slope * equilibrium.flow / net.cost.capacity
        curvature = np.asarray(scales) / values
        if not np.isfinite(curvature).all():
            raise ValueError("nonfinite entropy curvature, check the scale of OD volumes")
        q = sp.diags(curvature) + self.A.T @ sp.diags(slope) @ self.A
        saddle = sp.bmat([[q, self.B.T], [self.B, None]], format="csc")
        self._lu = splu(saddle)

    @staticmethod
    def _values(a, length):
        v = np.asarray(a, float)
        if v.shape != (length,) or not np.isfinite(v).all():
            raise ValueError(f"expected a finite vector of length {length}")
        return v

    def _solve(self, rhs, trans="N"):
        b = np.r_[rhs, np.zeros(self.B.shape[0])]
        return self._lu.solve(b, trans=trans)[:len(self.cells)]

    def forward(self, *, time=None, capacity=None, access=None, gamma=None):
        """time is additive travel cost at fixed flow, access follows self.cells."""
        m = self.A.shape[0]
        direct = np.zeros(m)
        if time is not None:
            direct += self._values(time, m)
        if capacity is not None:
            direct += self.capacity_effect * self._values(capacity, m)
        grad = self.A.T @ direct
        if access is not None:
            grad += self._values(access, len(self.cells))
        if gamma is not None:
            grad += self._entropy @ self._values(gamma, self._entropy.shape[1])
        dx = self._solve(-grad)
        trips = tuple(np.zeros_like(x) for x in self.base.trips)
        modes = np.zeros_like(self.base.mode_trips)
        for x, (r, t, i, j), (k, _) in zip(dx, self.cells, self.routes):
            trips[r][t, i, j] = x
            modes[k, i, j] += x
        return Change(trips, modes.sum(0), modes, self.A @ dx)

    def adjoint(self, residual):
        """Differentiate a scalar loss whose derivative with respect to f is residual."""
        r = self._values(residual, self.A.shape[0])
        access = self._solve(-self.A.T @ r, trans="T")
        time = self.A @ access
        return {"time": time, "capacity": self.capacity_effect * time,
                "access": access, "gamma": self._entropy.T @ access}
