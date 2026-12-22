"""Feasibility and matrix scaling with hard structural zeros."""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import least_squares, linprog, minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

_TOTAL_RTOL = 1e-12
DEFAULT_IPF_TOL = 1e-7
DEFAULT_IPF_LIMIT = 500
DEFAULT_BALANCE_TOL = 1e-10  # Bounds error relative to total mass in the price dual.
_PRICE_ITERATION_LIMIT = 1000  # L-BFGS-B iterations before residual refinement.
_DUAL_FUNCTION_TOL = 1e-15
_PRICE_REFINEMENT_TOL = 1e-14


class Margins:
    """Transportation polytope with fixed support, including implied zeros."""

    def __init__(self, rows, columns, allowed):
        productions = np.array(rows, float, copy=True)
        attractions = np.array(columns, float, copy=True)
        support = np.array(allowed, copy=True)
        if (
            productions.ndim != 1
            or attractions.ndim != 1
            or support.shape != (productions.size, attractions.size)
            or support.dtype.kind != "b"
        ):
            raise ValueError("use margin vectors and a matching boolean support matrix")
        if (
            not np.isfinite(np.r_[productions, attractions]).all()
            or (productions < 0).any()
            or (attractions < 0).any()
        ):
            raise ValueError("expected finite nonnegative margins")
        if not np.isclose(productions.sum(), attractions.sum(), rtol=_TOTAL_RTOL, atol=0):
            raise ValueError("departure and arrival totals disagree")
        self.rows, self.columns = productions, attractions
        support &= (productions[:, None] > 0) & (attractions[None, :] > 0)
        self.support = support
        if not productions.any():
            return
        origin, destination = np.nonzero(support)
        if not len(origin):
            raise ValueError("infeasible marginals")
        # A feasible allocation gives reverse arcs in the residual network.
        # An admissible cell can carry positive mass iff its arc is on a cycle.
        cell = np.arange(len(origin))
        constraints = sp.coo_matrix(
            (
                np.ones(2 * len(origin)),
                (np.r_[origin, productions.size + destination], np.r_[cell, cell]),
            ),
            shape=(productions.size + attractions.size, len(origin)),
        )
        result = linprog(
            np.zeros(len(origin)),
            A_eq=constraints,
            b_eq=np.r_[productions, attractions],
            method="highs",
        )
        if not result.success:
            raise ValueError("infeasible marginals on the allowed OD pairs")
        positive = result.x > 0
        tail, head = (
            np.r_[origin, productions.size + destination[positive]],
            np.r_[productions.size + destination, origin[positive]],
        )
        graph = sp.csr_matrix((np.ones(tail.size), (tail, head)), shape=(constraints.shape[0],) * 2)
        _, labels = connected_components(graph, connection="strong")
        support[origin, destination] = labels[origin] == labels[productions.size + destination]
        if (support.any(1) != (productions > 0)).any() or (
            support.any(0) != (attractions > 0)
        ).any():
            raise ValueError("unresolved support; check feasibility or rescale trip units")

    def error(self, x):
        """Largest absolute margin residual."""
        return max(
            np.abs(x.sum(1) - self.rows).max(initial=0),
            np.abs(x.sum(0) - self.columns).max(initial=0),
        )

    def project(self, proposal, *, tol=DEFAULT_IPF_TOL, max_iter=DEFAULT_IPF_LIMIT, floor=1e-12):
        """Clip free entries then apply iterative proportional fitting (IPF)."""
        trips = np.asarray(proposal, float)
        if trips.shape != self.support.shape or not np.isfinite(trips).all():
            raise ValueError("invalid matrix for IPF")
        if not np.isfinite([tol, floor]).all() or tol <= 0 or floor <= 0:
            raise ValueError("IPF needs positive tolerance and floor")
        trips = np.where(self.support, np.maximum(trips, floor), 0.0)
        active_rows, active_columns = self.rows > 0, self.columns > 0
        for _ in range(max_iter):
            trips[active_rows] *= (self.rows[active_rows] / trips.sum(1)[active_rows])[:, None]
            trips[:, active_columns] *= self.columns[active_columns] / trips.sum(0)[active_columns]
            if self.error(trips) <= tol and (trips[self.support] > 0).all():
                return trips
        raise RuntimeError(f"IPF failed to restore margins; residual {self.error(trips):.3g}")


def balance_costs(cost, margins, gamma, tol=DEFAULT_BALANCE_TOL):
    """Solve the destination price dual on a previously verified support."""
    # The dual variable is a common destination price. Separate row scales
    # require price/gamma_i, so simple column multiplication is insufficient.
    scales = np.broadcast_to(np.asarray(gamma, float), margins.rows.shape)
    if not np.isfinite(scales).all() or (scales <= 0).any() or not (0 < tol < np.inf):
        raise ValueError("positive entropy scales and tolerance required")
    trips = np.zeros_like(cost, dtype=float)
    if not margins.support.any():
        return trips
    rows, cols = margins.rows > 0, margins.columns > 0
    submatrix = np.ix_(rows, cols)
    active_costs = np.where(margins.support[submatrix], cost[submatrix], np.inf)
    active_costs -= active_costs.min(axis=0)
    active_costs -= active_costs.min(axis=1, keepdims=True)
    total = margins.rows.sum()
    row_shares, column_shares = margins.rows[rows] / total, margins.columns[cols] / total
    temperatures = scales[rows]

    def allocation(price):
        logits = (price - active_costs) / temperatures[:, None]
        normalizer = logsumexp(logits, axis=1)
        return row_shares[:, None] * np.exp(logits - normalizer[:, None]), normalizer

    def dual(price):
        allocation_shares, normalizer = allocation(price)
        objective = (row_shares * temperatures) @ normalizer - column_shares @ price
        gradient = allocation_shares.sum(0) - column_shares
        return objective, gradient

    def hessian(price):
        allocation_shares, _ = allocation(price)
        return (
            np.diag((allocation_shares / temperatures[:, None]).sum(0))
            - (allocation_shares.T / (row_shares * temperatures)) @ allocation_shares
        )

    price = np.zeros(len(column_shares))
    if np.max(np.abs(dual(price)[1])) > tol:
        fit = minimize(
            dual,
            price,
            jac=True,
            method="L-BFGS-B",
            options={"gtol": tol, "ftol": _DUAL_FUNCTION_TOL, "maxiter": _PRICE_ITERATION_LIMIT},
        )
        price = fit.x
        if np.max(np.abs(dual(price)[1])) > tol:
            price = least_squares(
                lambda p: dual(p)[1],
                price,
                jac=hessian,
                method="dogbox",
                gtol=_PRICE_REFINEMENT_TOL,
            ).x
    trips[submatrix] = total * allocation(price)[0]
    if (trips[margins.support] <= 0).any():
        raise FloatingPointError("trip weights underflowed; check travel cost and entropy scales")
    if margins.error(trips) > total * tol or not np.isfinite(trips).all():
        raise RuntimeError("destination prices did not balance demand; check scales and support")
    return trips
