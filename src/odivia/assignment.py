"""Fixed-demand assignment and optional high-accuracy path equilibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .network import Network, demand_matrix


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
    d = demand_matrix(demand, network.n).copy()
    _, parents = network.shortest(network.cost.free_time)
    flow = network.load(d, parents)
    if method == "paths":
        routes = _Routes(network, d, parents)
    for k in range(max_iter + 1):
        times = network.cost(flow)
        dist, parents = network.shortest(times)
        gap = _gap(flow, times, d, dist)
        if gap <= tol or k == max_iter:
            return Equilibrium(network, d, flow, times, gap, k, gap <= tol)
        if method == "fw":
            flow += 2.0 / (k + 3) * (network.load(d, parents) - flow)
        else:
            routes.improve(flow, dist, parents, times)


class _Routes:
    """Small-network path solver for numerical checks.

    Each positive OD pair has a dictionary of routes and volumes. Reprice
    shortest paths once per sweep. Shift flow from the most expensive used
    route to the cheapest available route by a scalar convex line search.
    """

    def __init__(self, network, demand, parents):
        self.network = network
        self.ods = list(zip(*np.nonzero(demand)))
        self.paths = [{self._path(o, j, parents): demand[o, j]} for o, j in self.ods]

    def _path(self, o, j, parents):
        edges = []
        while o != j:
            e = int(parents[o, j])
            edges.append(e)
            j = self.network.tail[e]
        return tuple(edges)

    def improve(self, flow, dist, parents, times):
        active = []
        for (i, j), pool in zip(self.ods, self.paths):
            if len(pool) == 1 and sum(times[e] for e in next(iter(pool))) <= dist[i, j] + 1e-13:
                continue
            pool.setdefault(self._path(i, j, parents), 0.0)
            if len(pool) > 1:
                active.append(pool)
        cost = self.network.cost
        for _ in range(5):
            moved = False
            for pool in active:
                if len(pool) < 2:
                    continue
                prices = {p: sum(times[e] for e in p) for p in pool}
                src = max((p for p in pool if pool[p] > 0), key=prices.get)
                dst = min(pool, key=prices.get)
                if prices[src] - prices[dst] <= 1e-13:
                    continue
                delta = np.zeros_like(flow)
                delta[list(src)] -= 1
                delta[list(dst)] += 1

                def slope(step):
                    return float(delta @ cost(np.maximum(flow + step * delta, 0)))

                # Prices and the sparse directional sum use different
                # summation orders. Do not bracket a root lost to rounding.
                if slope(0.0) >= 0:
                    continue
                amount = pool[src]
                if slope(amount) > 0:
                    amount = brentq(slope, 0, amount, xtol=1e-13)
                pool[src] -= amount
                pool[dst] += amount
                if pool[src] == 0:
                    del pool[src]
                flow[:] = np.maximum(0, flow + amount * delta)
                times = cost(flow)
                moved = True
            if not moved:
                break
        for pool in active:
            for p in list(pool):
                if pool[p] == 0:
                    del pool[p]
