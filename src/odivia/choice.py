"""Logsum aggregation and entropy-minimizing trip distribution."""

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp

from .balance import Margins


def logsum(cost, alpha=1.0, beta=0.0, level=0.0):
    """Return generalized cost and logit probabilities over the last axis.

    beta holds alternative-specific utility constants. level sets the cost
    normalization. A cost of +inf excludes an option. An empty choice set
    returns cost +inf and all probabilities zero.
    """
    cost, beta = np.broadcast_arrays(np.asarray(cost, float), np.asarray(beta, float))
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(level):
        raise ValueError("invalid logit parameters")
    if cost.ndim < 1 or cost.shape[-1] == 0 or not np.isfinite(beta).all():
        raise ValueError("invalid alternatives")
    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("use finite costs or +inf for unavailable alternatives")
    utilities = beta - alpha * cost
    z = logsumexp(utilities, axis=-1)
    shares = np.exp(utilities - np.where(np.isfinite(z), z, 0)[..., None])
    return (level - z) / alpha, shares


def distribute(cost, productions, attractions, gamma=1.0, *, tol=1e-10):
    """Wilson distribution. gamma may vary by production row. Use +inf for exclusions."""
    cost = np.asarray(cost, float)
    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("use finite costs or +inf")
    poly = Margins(productions, attractions, np.isfinite(cost))
    return _balance_costs(cost, poly, gamma, tol)


def _balance_costs(cost, margins, gamma, tol=1e-10):
    # The dual variable is a common destination price. Separate row scales
    # require price/gamma_i, so simple column multiplication is insufficient.
    scales = np.broadcast_to(np.asarray(gamma, float), margins.rows.shape)
    if not np.isfinite(scales).all() or (scales <= 0).any() or not (0 < tol < np.inf):
        raise ValueError("positive entropy scales and tolerance required")
    out = np.zeros_like(cost, dtype=float)
    if not margins.support.any():
        return out
    rows, cols = margins.rows > 0, margins.columns > 0
    idx = np.ix_(rows, cols)
    c = np.where(margins.support[idx], cost[idx], np.inf)
    c -= c.min(axis=0)
    c -= c.min(axis=1, keepdims=True)
    total = margins.rows.sum()
    l, w = margins.rows[rows] / total, margins.columns[cols] / total
    g = scales[rows]

    def allocation(price):
        logits = (price - c) / g[:, None]
        z = logsumexp(logits, axis=1)
        return l[:, None] * np.exp(logits - z[:, None]), z

    def dual(price):
        x, z = allocation(price)
        return (l * g) @ z - w @ price, x.sum(0) - w

    def hessian(price):
        x, _ = allocation(price)
        return np.diag((x / g[:, None]).sum(0)) - (x.T / (l * g)) @ x

    price = np.zeros(len(w))
    if np.max(np.abs(dual(price)[1])) > tol:
        fit = minimize(dual, price, jac=True, method="L-BFGS-B",
                       options={"gtol": tol, "ftol": 1e-15, "maxiter": 1000})
        price = fit.x
        if np.max(np.abs(dual(price)[1])) > tol:
            price = least_squares(lambda p: dual(p)[1], price, jac=hessian,
                                  method="dogbox", gtol=1e-14).x
    out[idx] = total * allocation(price)[0]
    if (out[margins.support] <= 0).any():
        raise FloatingPointError("trip weights underflowed; check travel cost and entropy scales")
    if margins.error(out) > total * tol or not np.isfinite(out).all():
        raise RuntimeError("destination prices did not balance demand; check scales and support")
    return out


def nested_logsum(cost, nests, scales, *, alpha=1.0, beta=0.0, level=0.0):
    """Two-level nested logit with a unit-scale root, Eqs. (1.29) and (1.30).

    Use one integer nest ID per alternative on the last axis. Supply one
    dissimilarity in (0, 1] per nest. An unavailable nest has zero mass.
    Return the aggregate cost and unconditional alternative shares.
    """
    cost, beta = np.broadcast_arrays(np.asarray(cost, float), np.asarray(beta, float))
    group, theta = np.asarray(nests), np.asarray(scales, float)
    if cost.ndim < 1 or group.shape != cost.shape[-1:] or group.dtype.kind not in "iu":
        raise ValueError("one integer nest ID per alternative required")
    if theta.ndim != 1 or not theta.size or not np.isfinite(theta).all() or (
            (theta <= 0) | (theta > 1)).any():
        raise ValueError("nest scales must belong to (0, 1]")
    if not np.array_equal(np.unique(group), np.arange(theta.size)):
        raise ValueError("nest IDs must cover 0 through len(scales)-1")
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(level):
        raise ValueError("invalid logit parameters")
    conditional = np.zeros_like(cost)
    inclusive = []
    for k, scale in enumerate(theta):
        ids = group == k
        term, conditional[..., ids] = logsum(
            cost[..., ids], alpha=alpha/scale, beta=beta[..., ids]/scale
        )
        inclusive.append(term)
    aggregate, mass = logsum(np.stack(inclusive, axis=-1), alpha=alpha, level=level)
    return aggregate, conditional * mass[..., group]


def share_jacobian(shares, alpha=1.0):
    """Return d p_i / d cost_j for a multinomial logit with fixed choice set."""
    p = np.asarray(shares, float)
    if (p.ndim < 1 or not p.shape[-1] or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(-1), 1.0, rtol=0.0, atol=1e-10)):
        raise ValueError("expected a probability vector along the final axis")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("positive logit sensitivity required")
    return alpha * p[..., :, None] * (p[..., None, :] - np.eye(p.shape[-1]))
