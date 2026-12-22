"""Fixed-active-set differentiation of Wardrop flows (Proposition 2.15)."""

import warnings

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.sparse.linalg import splu

from ._active import DEFAULT_ACTIVE_ATOL, OriginFlows
from ._active import active_edges as active_edges
from ._validation import demand_matrix, is_index, vector

DEFAULT_REGULARIZATION = 1e-10  # Diagonal shift on disaggregated origin flows.


def _check_support(equilibrium, active, atol, allow_inexact):
    """Check two necessary conditions before using a fixed shortest-path graph."""
    flow = equilibrium.flow
    if not flow.size or not flow.any():
        return

    # A loaded link must be active for at least one origin that produces trips.
    producing = equilibrium.demand.any(axis=1)
    covered = np.any(active, axis=0, where=producing[:, None])
    roundoff = np.finfo(float).eps * max(active.shape)
    uncovered = (flow > roundoff * flow.max()) & ~covered

    # With a compatible decomposition, summing arc slacks along all used
    # paths bounds the total excess cost by atol times the sum of link flows.
    cost = flow @ equilibrium.times
    excess = equilibrium.gap * cost
    if uncovered.any() or excess > atol * flow.sum() + roundoff * cost:
        message = (
            "equilibrium flows are incompatible with the active graph at this tolerance. "
            "Refine the assignment, for example with method='paths' and a tighter tol"
        )
        if not allow_inexact:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


class Sensitivity:
    """One sparse factorization for forward, adjoint and full-Jacobian queries.

    Use at a resolved equilibrium with stable shortest paths. A positive eta
    gives the Tikhonov-regularized linear response. Neither the regularization
    nor a successful solve proves differentiability. The default checks necessary
    conditions for a compatible flow decomposition. For the full LP diagnostic
    use positivity_margin(). See docs/methods.md.
    """

    def __init__(
        self,
        equilibrium,
        *,
        eta=DEFAULT_REGULARIZATION,
        atol=DEFAULT_ACTIVE_ATOL,
        allow_inexact=False,
    ):
        if not equilibrium.converged and not allow_inexact:
            raise ValueError(
                "assignment missed its gap target; refine it or set allow_inexact=True"
            )
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("eta must be nonnegative")
        self.equilibrium = equilibrium
        self.eta = eta
        net = equilibrium.network
        self.n = net.n
        operators = OriginFlows.from_times(net, equilibrium.times, atol)
        self.active = operators.active
        _check_support(equilibrium, self.active, atol, allow_inexact)
        self.size = operators.links.size
        self.reachable = operators.reachable
        # The origin balance is redundant. Unreachable nodes have no inflows.
        self.pairs = np.flatnonzero(self.reachable)
        self.S = operators.aggregation
        self.C = operators.conservation[self.pairs]
        slopes = vector(net.cost.gradient(equilibrium.flow), net.m, "link slopes")
        self.min_slope = np.min(slopes[operators.links], initial=np.inf)
        curvature = self.S.T @ sp.diags(slopes, shape=(net.m, net.m)) @ self.S
        regularized = curvature + eta * sp.eye(self.size, format="csc")
        self.K = sp.bmat([[regularized, self.C.T], [self.C, None]], format="csc")
        try:
            self._lu = splu(self.K) if self.size else None
        except RuntimeError as err:
            raise ValueError("singular sensitivity system; try a positive eta") from err

    def forward(self, direction):
        """Apply G to a zero-diagonal OD perturbation (margins may vary)."""
        perturbation = demand_matrix(direction, self.n, signed=True)
        if perturbation[~self.reachable].any():
            raise ValueError("direction assigns flow to an unreachable pair")
        if not self.size:
            return np.zeros(self.S.shape[0])
        rhs = np.r_[np.zeros(self.size), -perturbation.ravel()[self.pairs]]
        origin_response = self._lu.solve(rhs)[: self.size]
        return self.S @ origin_response

    def adjoint(self, residual):
        """Apply G.T to a link vector, returning an n by n OD matrix."""
        link_residual = vector(residual, self.S.shape[0], "residual", nonnegative=False)
        gradient = np.zeros((self.n, self.n))
        if self.size:
            rhs = np.r_[self.S.T @ link_residual, np.zeros(self.pairs.size)]
            multipliers = self._lu.solve(rhs, trans="T")[self.size :]
            gradient.flat[self.pairs] = -multipliers
        return gradient

    def _selected_columns(self, pairs):
        """Map requested output columns to the compact conservation rows."""
        indices = []
        for origin, destination in pairs:
            if not (is_index(origin, self.n) and is_index(destination, self.n)):
                raise ValueError("expected zero-based integer OD pairs within the network")
            indices.append(int(origin) * self.n + int(destination))
        indices = np.asarray(indices, dtype=np.intp)
        columns = np.flatnonzero(self.reachable.ravel()[indices])
        rows = np.searchsorted(self.pairs, indices[columns])
        return len(indices), columns, rows

    def jacobian(self, batch=32, *, pairs=None):
        """Return all columns of G or just the requested (origin, destination) pairs.

        With pairs=None column i*n+j represents (i,j). A supplied sequence keeps
        its order and duplicates. Diagonal and unreachable columns are zero.
        Only the requested output and a batch of right-hand sides are allocated.
        """
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError("batch must be a positive integer")
        if pairs is None:
            width, columns, rows = self.n**2, self.pairs, np.arange(self.pairs.size)
        else:
            width, columns, rows = self._selected_columns(pairs)
        jacobian = np.zeros((self.S.shape[0], width))
        for start in range(0, len(rows), batch):
            block = slice(start, start + batch)
            count = len(rows[block])
            rhs = np.zeros((self.K.shape[0], count), order="F")
            rhs[self.size + rows[block], np.arange(count)] = -1
            jacobian[:, columns[block]] = self.S @ self._lu.solve(rhs)[: self.size]
        return jacobian

    def zero_demand_leaves(self):
        """Return (origin, destination) pairs forcing an active inflow to zero."""
        net = self.equilibrium.network
        outgoing = np.zeros_like(self.reachable)
        origins, edges = np.nonzero(self.active)
        outgoing[origins, net.tail[edges]] = True
        return np.argwhere(self.reachable & ~outgoing & (self.equilibrium.demand == 0))

    def positivity_margin(self):
        """Maximize the smallest origin flow on the active graph by an auxiliary LP.

        A zero margin flags a boundary. Infeasibility can indicate unresolved
        shortest paths or an inaccurate base flow. This is a numerical diagnostic.
        """
        variable_count = self.size
        if not variable_count:
            return 0.0
        equilibrium = self.equilibrium
        constraints = sp.vstack([self.S, self.C])
        equalities = sp.hstack([constraints, sp.csr_matrix((constraints.shape[0], 1))])
        result = linprog(
            np.r_[np.zeros(variable_count), -1.0],
            A_ub=sp.hstack([-sp.eye(variable_count), np.ones((variable_count, 1))]),
            b_ub=np.zeros(variable_count),
            A_eq=equalities,
            b_eq=np.r_[equilibrium.flow, -equilibrium.demand.ravel()[self.pairs]],
            method="highs",
        )
        if not result.success:
            raise ValueError("no feasible active-flow decomposition: " + result.message)
        return max(0.0, float(result.x[-1]))
