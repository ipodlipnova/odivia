"""Fixed-active-set differentiation of Wardrop flows (Proposition 2.15)."""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.sparse.linalg import splu

from ._active import DEFAULT_ACTIVE_ATOL, OriginFlows
from ._active import active_edges as active_edges
from ._validation import demand_matrix, vector

DEFAULT_REGULARIZATION = 1e-10  # Diagonal shift on disaggregated origin flows.


class Sensitivity:
    """One sparse factorization for forward, adjoint and full-Jacobian queries.

    Use at a resolved equilibrium with stable shortest paths. A positive eta
    gives the Tikhonov-regularized linear response. Neither the regularization
    nor a successful solve proves differentiability. See docs/methods.md.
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
        self.size = operators.links.size
        self.reachable = operators.reachable
        # The origin balance is redundant. Unreachable nodes have no inflows.
        self.pairs = np.flatnonzero(self.reachable)
        self.S = operators.aggregation
        self.C = operators.conservation[self.pairs]
        slopes = net.cost.gradient(equilibrium.flow)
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

    def jacobian(self, batch=32):
        """Return dense G with column i*n+j for pair (i,j). Structural columns are zero."""
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a positive integer")
        jacobian = np.zeros((self.S.shape[0], self.n**2))
        for start in range(0, len(self.pairs), batch):
            batch_indices = np.arange(start, min(start + batch, len(self.pairs)))
            rhs = np.zeros((self.K.shape[0], len(batch_indices)), order="F")
            rhs[self.size + batch_indices, np.arange(len(batch_indices))] = -1
            jacobian[:, self.pairs[batch_indices]] = self.S @ self._lu.solve(rhs)[: self.size]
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
