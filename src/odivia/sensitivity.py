"""Fixed-active-set differentiation of Wardrop flows (Proposition 2.15)."""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.sparse.linalg import splu

from .network import demand_matrix, vector


def active_edges(network, times, atol=1e-7):
    """Boolean [origin, link] array for all shortest paths, including ties."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("the absolute shortest-path tolerance must be nonnegative")
    distance, _ = network.shortest(times)
    left = distance[:, network.tail] + times
    right = distance[:, network.head]
    return np.isfinite(right) & np.isclose(left, right, rtol=0, atol=atol)


class Sensitivity:
    """One sparse factorization for forward, adjoint and full-Jacobian queries.

    Use at a resolved equilibrium with stable shortest paths. A positive eta
    gives the Tikhonov-regularized linear response. Neither the regularization
    nor a successful solve proves differentiability. See docs/methods.md.
    """

    def __init__(self, equilibrium, *, eta=1e-10, atol=1e-7, allow_inexact=False):
        if not equilibrium.converged and not allow_inexact:
            raise ValueError("assignment missed its gap target; refine it or set allow_inexact=True")
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("eta must be nonnegative")
        self.equilibrium = equilibrium
        self.eta = eta
        net = equilibrium.network
        self.n = net.n
        self.active = active_edges(net, equilibrium.times, atol)
        origin, edge = np.nonzero(self.active)
        self.size = p = len(edge)
        # One conservation row per reachable non-origin vertex. With positive
        # times every such vertex has at least one incoming shortest arc.
        reachable = np.zeros((self.n, self.n), dtype=bool)
        reachable[origin, net.head[edge]] = True
        np.fill_diagonal(reachable, False)
        self.pairs = np.flatnonzero(reachable)
        self.reachable = reachable
        col = np.arange(p)
        self.S = sp.csc_matrix((np.ones(p), (edge, col)), shape=(net.m, p))
        plus = self.n * origin + net.tail[edge]
        minus = self.n * origin + net.head[edge]
        self.C = sp.csr_matrix((np.r_[np.ones(p), -np.ones(p)],
                                (np.r_[plus, minus], np.tile(col, 2))),
                               shape=(self.n**2, p))[self.pairs]
        h = net.cost.gradient(equilibrium.flow)
        self.min_slope = np.min(h[edge], initial=np.inf)
        q = self.S.T @ sp.diags(h, shape=(net.m, net.m)) @ self.S
        q = q + eta * sp.eye(p, format="csc")
        self.K = sp.bmat([[q, self.C.T], [self.C, None]], format="csc")
        try:
            self._lu = splu(self.K) if p else None
        except RuntimeError as err:
            raise ValueError("singular sensitivity system; try a positive eta") from err

    def forward(self, direction):
        """Apply G to a zero-diagonal OD perturbation (margins may vary)."""
        d = demand_matrix(direction, self.n, signed=True)
        if d[~self.reachable].any():
            raise ValueError("direction assigns flow to an unreachable pair")
        if not self.size:
            return np.zeros(self.S.shape[0])
        b = np.r_[np.zeros(self.size), -d.ravel()[self.pairs]]
        z = self._lu.solve(b)[:self.size]
        return self.S @ z

    def adjoint(self, residual):
        """Apply G.T to a link vector, returning an n by n OD matrix."""
        r = vector(residual, self.S.shape[0], "residual", nonnegative=False)
        out = np.zeros((self.n, self.n))
        if self.size:
            rhs = np.r_[self.S.T @ r, np.zeros(self.pairs.size)]
            multipliers = self._lu.solve(rhs, trans="T")[self.size:]
            out.flat[self.pairs] = -multipliers
        return out

    def jacobian(self, batch=32):
        """Return dense G with column i*n+j for pair (i,j). Structural columns are zero."""
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a positive integer")
        g = np.zeros((self.S.shape[0], self.n**2))
        for start in range(0, len(self.pairs), batch):
            ids = np.arange(start, min(start + batch, len(self.pairs)))
            rhs = np.zeros((self.K.shape[0], len(ids)), order="F")
            rhs[self.size + ids, np.arange(len(ids))] = -1
            g[:, self.pairs[ids]] = self.S @ self._lu.solve(rhs)[:self.size]
        return g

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
        p = self.size
        if not p:
            return 0.0
        eq = self.equilibrium
        constraints = sp.vstack([self.S, self.C])
        a_eq = sp.hstack([constraints, sp.csr_matrix((constraints.shape[0], 1))])
        result = linprog(np.r_[np.zeros(p), -1.0],
                         A_ub=sp.hstack([-sp.eye(p), np.ones((p, 1))]), b_ub=np.zeros(p),
                         A_eq=a_eq, b_eq=np.r_[eq.flow, -eq.demand.ravel()[self.pairs]],
                         method="highs")
        if not result.success:
            raise ValueError("no feasible active-flow decomposition: " + result.message)
        return max(0.0, float(result.x[-1]))
