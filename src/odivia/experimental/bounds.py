"""OD bounds under full, noiseless observation of static Wardrop link flows.

This module needs only Odivia, NumPy and SciPy. It never uses the OD table
that generated the observations, unless the caller supplies explicit OD bounds.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from ..sensitivity import active_edges


@dataclass(frozen=True)
class DemandRange:
    minimum: float
    maximum: float
    low_demand: np.ndarray
    high_demand: np.ndarray

    @property
    def width(self):
        return max(0.0, self.maximum - self.minimum)


def _vector(x, n, name):
    v = np.array(x, dtype=float, copy=True)
    if v.shape != (n,) or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError(f"{name} must be a nonnegative finite vector of length {n}")
    return v


def _graph_blocks(net, flow, pair_ids, atol):
    """S sums origin loads. C measures outflow minus inflow by origin."""
    times = net.cost(flow)
    if not np.isfinite(times).all() or (times <= atol).any():
        raise ValueError("need finite travel times greater than the active tolerance")
    origin, link = np.nonzero(active_edges(net, times, atol=atol))
    index = np.arange(len(link))
    S = sp.csr_matrix((np.ones(link.size), (link, index)), shape=(net.m, link.size))
    tail = origin * net.n + net.tail[link]
    head = origin * net.n + net.head[link]
    C = sp.csr_matrix((np.r_[np.ones(link.size), -np.ones(link.size)],
                       (np.r_[tail, head], np.tile(index, 2))),
                      shape=(net.n**2, link.size))
    # Keep even unreachable OD pairs. Their row then forces d_ij = 0.
    return S, C[pair_ids]


class ODBounds:
    """Bound OD entries or linear totals compatible with measured equilibria.

    observations is a nonempty sequence of (network, full link flow) pairs.
    All snapshots must share node IDs, trip units and a common fixed OD matrix.
    A network may lose routes or have different travel cost functions.
    lower and upper optionally bound off-diagonal entries of that matrix.
    Supply zeros in upper for known forbidden trips. Intrazonal trips are excluded.
    """

    def __init__(self, observations, productions, attractions, *,
                 lower=None, upper=None, atol=1e-7, feasibility_tol=1e-7):
        obs = list(observations)
        if not obs or not np.isfinite(atol) or atol < 0:
            raise ValueError("need at least one observation and a finite nonnegative atol")
        if not np.isfinite(feasibility_tol) or not 1e-10 <= feasibility_tol < 1:
            raise ValueError("feasibility_tol must be between 1e-10 and 1 (exclusive at 1)")
        self.tol = feasibility_tol
        self.n = n = obs[0][0].n
        self.rows = _vector(productions, n, "productions")
        self.cols = _vector(attractions, n, "attractions")
        if abs(self.rows.sum() - self.cols.sum()) > self.tol:
            raise ValueError("inconsistent marginal totals")
        self.ids = ids = np.flatnonzero(~np.eye(n, dtype=bool))
        self.p = p = len(ids)
        if not p:
            raise ValueError("at least two zones are required")
        lo = np.zeros((n, n)) if lower is None else np.array(lower, float, copy=True)
        hi = np.full((n, n), np.inf) if upper is None else np.array(upper, float, copy=True)
        if (lo.shape != (n, n) or hi.shape != (n, n)
                or not np.isfinite(lo).all() or np.isnan(hi).any()
                or (lo < 0).any() or (lo > hi).any() or lo.diagonal().any()):
            raise ValueError("invalid OD bounds")
        i, j = np.unravel_index(ids, (n, n))
        margins = sp.csr_matrix((np.ones(2*p), (np.r_[i, n+j], np.tile(np.arange(p), 2))),
                                shape=(2*n, p))
        loads, conservation, flows = [], [], []
        for net, measured in obs:
            if net.n != n:
                raise ValueError("all snapshots must share node IDs")
            f = _vector(measured, net.m, "link flow")
            S, C = _graph_blocks(net, f, ids, atol)
            loads.append(S)
            conservation.append(C)
            flows.append(f)
        # Variables are [d, x_1, ..., x_k]. All variables are nonnegative.
        # Each scenario s satisfies S_s x_s = f_s and C_s x_s + d = 0.
        self.A = sp.bmat([
            [margins, None],
            [None, sp.block_diag(loads)],
            [sp.vstack([sp.eye(p)] * len(obs)), sp.block_diag(conservation)],
        ], format="csc")
        self.b = np.concatenate([self.rows, self.cols, *flows, np.zeros(len(obs)*p)])
        self.bounds = np.zeros((self.A.shape[1], 2))
        self.bounds[:, 1] = np.inf
        self.bounds[:p, 0] = lo.ravel()[ids]
        self.bounds[:p, 1] = hi.ravel()[ids]
        self._solve(np.zeros(p))  # fail immediately on incompatible snapshots

    def _solve(self, weights):
        objective = np.zeros(self.A.shape[1])
        objective[:self.p] = weights
        result = linprog(objective, A_eq=self.A, b_eq=self.b, bounds=self.bounds,
                         method="highs", options={"primal_feasibility_tolerance": self.tol,
                                                  "dual_feasibility_tolerance": self.tol})
        if result.status == 2:
            raise ValueError("no compatible demand; check observations, margins and tolerances")
        if not result.success:
            raise ArithmeticError(result.message)
        x = result.x
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite solution of the bound problem")
        x = np.clip(x, self.bounds[:, 0], self.bounds[:, 1])
        if np.max(abs(self.A @ x - self.b)) > self.tol:
            raise ArithmeticError("balance or link residual exceeds the feasibility tolerance")
        demand = np.zeros((self.n, self.n))
        demand.flat[self.ids] = x[:self.p]
        return demand

    def linear_range(self, weights):
        """Return extrema of sum_ij weights[i,j]*D[i,j] and two witnesses."""
        w = np.asarray(weights, float)
        if w.shape != (self.n, self.n) or not np.isfinite(w).all():
            raise ValueError("use a finite square weight matrix, one weight per OD pair")
        c = w.ravel()[self.ids]
        a = self._solve(c)
        b = self._solve(-c)
        return DemandRange(float(np.sum(w*a)), float(np.sum(w*b)), a, b)

    def range(self, origin, destination):
        """Use zero-based indices. Individual cell bounds are not jointly attainable in general."""
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
               or not 0 <= i < self.n for i in (origin, destination)):
            raise ValueError("invalid OD index")
        w = np.zeros((self.n, self.n))
        w[origin, destination] = 1.0
        return self.linear_range(w)
