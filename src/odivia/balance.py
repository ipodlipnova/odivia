"""Feasibility and matrix scaling with hard structural zeros."""

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components


class Margins:
    """Transportation polytope with fixed support, including implied zeros."""

    def __init__(self, rows, columns, allowed):
        l = np.array(rows, float, copy=True)
        w = np.array(columns, float, copy=True)
        mask = np.array(allowed, copy=True)
        if l.ndim != 1 or w.ndim != 1 or mask.shape != (l.size, w.size) or mask.dtype.kind != "b":
            raise ValueError("use margin vectors and a matching boolean support matrix")
        if not np.isfinite(np.r_[l, w]).all() or (l < 0).any() or (w < 0).any():
            raise ValueError("expected finite nonnegative margins")
        if not np.isclose(l.sum(), w.sum(), rtol=1e-12, atol=0):
            raise ValueError("departure and arrival totals disagree")
        self.rows, self.columns = l, w
        mask &= (l[:, None] > 0) & (w[None, :] > 0)
        self.support = mask
        if not l.any():
            return
        i, j = np.nonzero(mask)
        if not len(i):
            raise ValueError("infeasible marginals")
        # A feasible allocation gives reverse arcs in the residual network.
        # An admissible cell can carry positive mass iff its arc is on a cycle.
        k = np.arange(len(i))
        a = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, l.size + j], np.r_[k, k])),
                          shape=(l.size + w.size, len(i)))
        result = linprog(np.zeros(len(i)), A_eq=a, b_eq=np.r_[l, w], method="highs")
        if not result.success:
            raise ValueError("infeasible marginals on the allowed OD pairs")
        pos = result.x > 0
        src, dst = np.r_[i, l.size + j[pos]], np.r_[l.size + j, i[pos]]
        graph = sp.csr_matrix((np.ones(src.size), (src, dst)), shape=(a.shape[0],) * 2)
        _, labels = connected_components(graph, connection="strong")
        mask[i, j] = labels[i] == labels[l.size + j]
        if (mask.any(1) != (l > 0)).any() or (mask.any(0) != (w > 0)).any():
            raise ValueError("unresolved support; check feasibility or rescale trip units")

    def error(self, x):
        """Largest absolute margin residual."""
        return max(np.abs(x.sum(1) - self.rows).max(initial=0),
                   np.abs(x.sum(0) - self.columns).max(initial=0))

    def project(self, proposal, *, tol=1e-7, max_iter=500, floor=1e-12):
        """Clip free entries then apply iterative proportional fitting (IPF)."""
        x = np.asarray(proposal, float)
        if x.shape != self.support.shape or not np.isfinite(x).all():
            raise ValueError("invalid matrix for IPF")
        if not np.isfinite([tol, floor]).all() or tol <= 0 or floor <= 0:
            raise ValueError("IPF needs positive tolerance and floor")
        x = np.where(self.support, np.maximum(x, floor), 0.0)
        r, c = self.rows > 0, self.columns > 0
        for _ in range(max_iter):
            x[r] *= (self.rows[r] / x.sum(1)[r])[:, None]
            x[:, c] *= self.columns[c] / x.sum(0)[c]
            if self.error(x) <= tol and (x[self.support] > 0).all():
                return x
        raise RuntimeError(f"IPF failed to restore margins; residual {self.error(x):.3g}")
