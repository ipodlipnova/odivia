"""Fixed-demand assignment and optional high-accuracy path equilibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ._validation import demand_matrix
from .network import Network

_EXCHANGES_PER_SWEEP = 5  # Recompute the shortest-path trees after at most this many passes.
_ROUTE_PRICE_ATOL = 1e-13  # Travel-cost units.
_FLOW_XTOL = 1e-13  # Absolute accuracy of the volume transferred between routes.


@dataclass(frozen=True)
class Equilibrium:
    network: Network
    demand: np.ndarray
    flow: np.ndarray
    times: np.ndarray
    gap: float
    iterations: int
    converged: bool

    @property
    def potential(self):
        return float(self.network.cost.integral(self.flow).sum())


def _gap(flow, times, demand, distances):
    used = demand > 0
    if not np.isfinite(distances[used]).all():
        raise ValueError("positive demand for an unreachable destination")
    cost = flow @ times
    return float(max(0.0, (cost - demand[used] @ distances[used]) / cost)) if cost else 0.0


def solve(network, demand, *, method="fw", tol=5e-5, max_iter=200):
    """Solve Beckmann assignment. Check .converged before interpreting derivatives.

    fw uses the dissertation step 2/(q+2), q starting at one. paths keeps
    route flows and exchanges mass on used routes to resolve near-ties.
    Both methods start at a feasible free-flow all-or-nothing assignment.
    """
    if method not in ("fw", "paths"):
        raise ValueError("method must be 'fw' or 'paths'")
    if not np.isfinite(tol) or tol < 0 or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError("invalid iteration budget or tolerance")
    trips = demand_matrix(demand, network.n).copy()
    _, parents = network.shortest(network.cost.free_time)
    flow = network.load(trips, parents)
    if method == "paths":
        routes = _Routes(network, trips, parents)
    for iteration in range(max_iter + 1):
        times = network.cost(flow)
        distances, parents = network.shortest(times)
        gap = _gap(flow, times, trips, distances)
        if gap <= tol or iteration == max_iter:
            return Equilibrium(network, trips, flow, times, gap, iteration, gap <= tol)
        if method == "fw":
            q = iteration + 1
            flow += 2.0 / (q + 2) * (network.load(trips, parents) - flow)
        else:
            routes.improve(flow, distances, parents, times)


class _Routes:
    """Small-network path solver for numerical checks.

    Each positive OD pair has a dictionary of routes and volumes. Reprice
    shortest paths once per sweep. Shift flow from the most expensive used
    route to the cheapest available route by a scalar convex line search.
    """

    def __init__(self, network, demand, parents):
        self.network = network
        self.ods = list(zip(*np.nonzero(demand), strict=True))
        self.paths = [
            {self._path(origin, destination, parents): demand[origin, destination]}
            for origin, destination in self.ods
        ]

    def _path(self, origin, destination, parents):
        edges = []
        while origin != destination:
            edge = int(parents[origin, destination])
            edges.append(edge)
            destination = self.network.tail[edge]
        return tuple(edges)

    def _active_pools(self, distances, parents, times):
        for (origin, destination), pool in zip(self.ods, self.paths, strict=True):
            if len(pool) == 1:
                price = sum(times[edge] for edge in next(iter(pool)))
                if price <= distances[origin, destination] + _ROUTE_PRICE_ATOL:
                    continue
            pool.setdefault(self._path(origin, destination, parents), 0.0)
            if len(pool) > 1:
                yield pool

    def _exchange(self, pool, flow, times):
        """Transfer flow between two routes in place. Return whether any flow moved."""
        if len(pool) <= 1:
            return False
        prices = {path: sum(times[edge] for edge in path) for path in pool}
        source = max((path for path in pool if pool[path] > 0), key=prices.get)
        target = min(pool, key=prices.get)
        if prices[source] - prices[target] <= _ROUTE_PRICE_ATOL:
            return False
        direction = np.zeros_like(flow)
        direction[list(source)] -= 1
        direction[list(target)] += 1

        def slope(step):
            candidate = np.maximum(flow + step * direction, 0)
            return float(direction @ self.network.cost(candidate))

        # Different summation orders can erase a small price difference.
        if slope(0.0) >= 0:
            return False
        amount = pool[source]
        if slope(amount) > 0:
            amount = brentq(slope, 0, amount, xtol=_FLOW_XTOL)
        pool[source] -= amount
        pool[target] += amount
        if pool[source] == 0:
            del pool[source]
        flow[:] = np.maximum(0, flow + amount * direction)
        return True

    def improve(self, flow, distances, parents, times):
        active = list(self._active_pools(distances, parents, times))
        for _ in range(_EXCHANGES_PER_SWEEP):
            moved = False
            for pool in active:
                if self._exchange(pool, flow, times):
                    times = self.network.cost(flow)
                    moved = True
            if not moved:
                break
        for pool in active:
            for path in list(pool):
                if pool[path] == 0:
                    del pool[path]
