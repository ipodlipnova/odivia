"""Bilevel OD recovery from partial counts by Adam and proportional fitting."""

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from .assignment import Equilibrium, solve
from .balance import Margins
from .network import demand_matrix
from .sensitivity import Sensitivity


@dataclass(frozen=True)
class Recovery:
    best: Equilibrium
    best_step: int
    objective: np.ndarray
    gaps: np.ndarray
    active_counts: np.ndarray
    unconverged: int


def recover(network, initial, observed, mask, *, steps=100, gamma=0.01,
            rate=4.0, decay=0.03, eta=1e-10, atol=1e-7, allowed=None,
            gradient="adjoint", assignment=None, allow_inexact=False,
            ipf_tol=1e-7, ipf_limit=500):
    """Fit counts on masked edges. Preserve the initial row/column sums.

    Unmeasured entries may be NaN. Only supported OD entries are updated.
    Defaults use high-accuracy path assignment. Pass assignment=dict(method="fw",
    max_iter=200, tol=5e-5) for the thesis schedule. The best evaluated
    objective includes step zero. No monotonicity of Adam is assumed.
    """
    if gradient not in ("adjoint", "full"):
        raise ValueError("gradient must be 'adjoint' or 'full'")
    if not isinstance(steps, int) or steps < 0 or min(gamma, decay, rate) < 0 or rate == 0:
        raise ValueError("invalid recovery parameters")
    if not np.isfinite([gamma, decay, rate]).all():
        raise ValueError("nonfinite recovery parameter")
    mask = np.asarray(mask)
    y = np.asarray(observed, float)
    if mask.dtype.kind != "b" or mask.shape != (network.m,) or y.shape != mask.shape:
        raise ValueError("provide a link-count vector and boolean link mask")
    if not mask.any() or not np.isfinite(y[mask]).all() or (y[mask] < 0).any():
        raise ValueError("provide at least one valid observed count")
    d = demand_matrix(initial, network.n)
    distances, _ = network.shortest(network.cost.free_time)
    valid = np.isfinite(distances) & ~np.eye(network.n, dtype=bool)
    if allowed is not None:
        allowed = np.asarray(allowed)
        if allowed.shape != d.shape or allowed.dtype.kind != "b":
            raise ValueError("allowed must be a boolean OD mask")
        valid &= allowed
    if d[~valid].any():
        raise ValueError("initial demand outside the support")
    margins = Margins(d.sum(1), d.sum(0), valid)
    support = margins.support
    if (d[support] == 0).any():
        d = margins.project(d, tol=ipf_tol, max_iter=ipf_limit)
    options = dict(method="paths", max_iter=300, tol=1e-14)
    if assignment is not None:
        options = dict(assignment)
    p, v = np.zeros_like(d), np.zeros_like(d)
    objectives, gaps, counts = [], [], []
    missed = 0
    best_value = np.inf
    for k in range(steps + 1):
        eq = solve(network, d, **options)
        if not eq.converged:
            missed += 1
            if not allow_inexact:
                raise RuntimeError(f"assignment gap {eq.gap:.3g} at step {k} exceeds tolerance")
        r = np.zeros(network.m)
        r[mask] = eq.flow[mask] - y[mask]
        value = 0.5 * (r @ r) + gamma * (xlogy(d, d) - d).sum()
        if not np.isfinite(value):
            raise FloatingPointError("nonfinite objective")
        objectives.append(value)
        gaps.append(eq.gap)
        if value < best_value:
            best, best_step, best_value = eq, k, value
        if k == steps:
            break
        s = Sensitivity(eq, eta=eta, atol=atol, allow_inexact=allow_inexact)
        counts.append(s.size)
        g = s.adjoint(r) if gradient == "adjoint" else (s.jacobian().T @ r).reshape(d.shape)
        g[~support] = 0
        g[support] += gamma * np.log(d[support])
        p = 0.9 * p + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        update = (p / (1 - 0.9**(k+1))) / (np.sqrt(v / (1 - 0.999**(k+1))) + 1e-8)
        d = margins.project(d - rate / np.sqrt(1 + decay*k) * update,
                            tol=ipf_tol, max_iter=ipf_limit)
    return Recovery(best, best_step, np.array(objectives), np.array(gaps), np.array(counts), missed)
