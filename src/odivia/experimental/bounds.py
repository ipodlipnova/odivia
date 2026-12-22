"""OD bounds under full, noiseless observation of static Wardrop link flows.

This module needs only Odivia, NumPy and SciPy. It never uses the OD table
that generated the observations, unless the caller supplies explicit OD bounds.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from .._active import DEFAULT_ACTIVE_ATOL, OriginFlows
from .._validation import is_index, vector

_HIGHS_MIN_TOLERANCE = 1e-10
_INFEASIBLE = 2  # scipy.optimize.linprog result status


@dataclass(frozen=True)
class DemandRange:
    minimum: float
    maximum: float
    low_demand: np.ndarray
    high_demand: np.ndarray

    @property
    def width(self):
        return max(0.0, self.maximum - self.minimum)


def _graph_blocks(net, flow, pair_ids, atol):
    """S sums origin loads. C measures outflow minus inflow by origin."""
    times = net.cost(flow)
    if not np.isfinite(times).all() or (times <= atol).any():
        raise ValueError("need finite travel times greater than the active tolerance")
    operators = OriginFlows.from_times(net, times, atol)
    # Keep unreachable pairs. A zero conservation row then imposes D[i,j] = 0.
    return operators.aggregation.tocsr(), operators.conservation[pair_ids]


class ODBounds:
    """Bound OD entries or linear totals compatible with measured equilibria.

    observations is a nonempty sequence of (network, full link flow) pairs.
    All snapshots must share node IDs, trip units and a common fixed OD matrix.
    A network may lose routes or have different travel cost functions.
    lower and upper optionally bound off-diagonal entries of that matrix.
    Supply zeros in upper for known forbidden trips. Intrazonal trips are excluded.
    """

    def __init__(
        self,
        observations,
        productions,
        attractions,
        *,
        lower=None,
        upper=None,
        atol=DEFAULT_ACTIVE_ATOL,
        feasibility_tol=1e-7,
    ):
        snapshots = list(observations)
        if not snapshots or not np.isfinite(atol) or atol < 0:
            raise ValueError("need at least one observation and a finite nonnegative atol")
        if not np.isfinite(feasibility_tol) or not _HIGHS_MIN_TOLERANCE <= feasibility_tol < 1:
            raise ValueError("feasibility_tol must be between 1e-10 and 1 (exclusive at 1)")
        self.tol = feasibility_tol
        self.n = n = snapshots[0][0].n
        self.rows = vector(productions, n, "productions").copy()
        self.cols = vector(attractions, n, "attractions").copy()
        if abs(self.rows.sum() - self.cols.sum()) > self.tol:
            raise ValueError("inconsistent marginal totals")
        self.ids = ids = np.flatnonzero(~np.eye(n, dtype=bool))
        self.p = pair_count = len(ids)
        if not pair_count:
            raise ValueError("at least two zones are required")
        lower_bounds = np.zeros((n, n)) if lower is None else np.array(lower, float, copy=True)
        upper_bounds = (
            np.full((n, n), np.inf) if upper is None else np.array(upper, float, copy=True)
        )
        if (
            lower_bounds.shape != (n, n)
            or upper_bounds.shape != (n, n)
            or not np.isfinite(lower_bounds).all()
            or np.isnan(upper_bounds).any()
            or (lower_bounds < 0).any()
            or (lower_bounds > upper_bounds).any()
            or lower_bounds.diagonal().any()
        ):
            raise ValueError("invalid OD bounds")
        origins, destinations = np.unravel_index(ids, (n, n))
        margins = sp.csr_matrix(
            (
                np.ones(2 * pair_count),
                (np.r_[origins, n + destinations], np.tile(np.arange(pair_count), 2)),
            ),
            shape=(2 * n, pair_count),
        )
        loads, conservation, flows = [], [], []
        for net, measured in snapshots:
            if net.n != n:
                raise ValueError("all snapshots must share node IDs")
            link_flow = vector(measured, net.m, "link flow")
            aggregation, balance = _graph_blocks(net, link_flow, ids, atol)
            loads.append(aggregation)
            conservation.append(balance)
            flows.append(link_flow)
        # Variables are [d, x_1, ..., x_k]. All variables are nonnegative.
        # Each scenario s satisfies S_s x_s = f_s and C_s x_s + d = 0.
        self.A = sp.bmat(
            [
                [margins, None],
                [None, sp.block_diag(loads)],
                [sp.vstack([sp.eye(pair_count)] * len(snapshots)), sp.block_diag(conservation)],
            ],
            format="csc",
        )
        self.b = np.concatenate(
            [self.rows, self.cols, *flows, np.zeros(len(snapshots) * pair_count)]
        )
        self.bounds = np.zeros((self.A.shape[1], 2))
        self.bounds[:, 1] = np.inf
        self.bounds[:pair_count, 0] = lower_bounds.ravel()[ids]
        self.bounds[:pair_count, 1] = upper_bounds.ravel()[ids]
        self._solve(np.zeros(pair_count))  # fail immediately on incompatible snapshots

    def _solve(self, weights):
        objective = np.zeros(self.A.shape[1])
        objective[: self.p] = weights
        result = linprog(
            objective,
            A_eq=self.A,
            b_eq=self.b,
            bounds=self.bounds,
            method="highs",
            options={
                "primal_feasibility_tolerance": self.tol,
                "dual_feasibility_tolerance": self.tol,
            },
        )
        if result.status == _INFEASIBLE:
            raise ValueError("no compatible demand; check observations, margins and tolerances")
        if not result.success:
            raise ArithmeticError(result.message)
        solution = result.x
        if not np.isfinite(solution).all():
            raise ArithmeticError("nonfinite solution of the bound problem")
        solution = np.clip(solution, self.bounds[:, 0], self.bounds[:, 1])
        if np.max(abs(self.A @ solution - self.b)) > self.tol:
            raise ArithmeticError("balance or link residual exceeds the feasibility tolerance")
        demand = np.zeros((self.n, self.n))
        demand.flat[self.ids] = solution[: self.p]
        return demand

    def linear_range(self, weights):
        """Return extrema of sum_ij weights[i,j]*D[i,j] and two witnesses."""
        weights_matrix = np.asarray(weights, float)
        if weights_matrix.shape != (self.n, self.n) or not np.isfinite(weights_matrix).all():
            raise ValueError("use a finite square weight matrix, one weight per OD pair")
        coefficients = weights_matrix.ravel()[self.ids]
        minimum_demand = self._solve(coefficients)
        maximum_demand = self._solve(-coefficients)
        return DemandRange(
            float(np.sum(weights_matrix * minimum_demand)),
            float(np.sum(weights_matrix * maximum_demand)),
            minimum_demand,
            maximum_demand,
        )

    def range(self, origin, destination):
        """Use zero-based indices. Individual cell bounds are not jointly attainable in general."""
        if not is_index(origin, self.n) or not is_index(destination, self.n):
            raise ValueError("invalid OD index")
        weights_matrix = np.zeros((self.n, self.n))
        weights_matrix[origin, destination] = 1.0
        return self.linear_range(weights_matrix)
