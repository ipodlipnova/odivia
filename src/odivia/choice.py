"""Logsum aggregation and entropy-minimizing trip distribution."""

import numpy as np
from scipy.special import logsumexp

from .balance import DEFAULT_BALANCE_TOL, Margins, balance_costs

_SHARE_SUM_ATOL = 1e-10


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
    normalizer = logsumexp(utilities, axis=-1)
    shares = np.exp(utilities - np.where(np.isfinite(normalizer), normalizer, 0)[..., None])
    return (level - normalizer) / alpha, shares


def distribute(cost, productions, attractions, gamma=1.0, *, tol=DEFAULT_BALANCE_TOL):
    """Wilson distribution. gamma may vary by production row. Use +inf for exclusions."""
    cost = np.asarray(cost, float)
    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("use finite costs or +inf")
    margins = Margins(productions, attractions, np.isfinite(cost))
    return balance_costs(cost, margins, gamma, tol)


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
    if (
        theta.ndim != 1
        or not theta.size
        or not np.isfinite(theta).all()
        or ((theta <= 0) | (theta > 1)).any()
    ):
        raise ValueError("nest scales must belong to (0, 1]")
    if not np.array_equal(np.unique(group), np.arange(theta.size)):
        raise ValueError("nest IDs must cover 0 through len(scales)-1")
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(level):
        raise ValueError("invalid logit parameters")
    conditional = np.zeros_like(cost)
    inclusive = []
    for nest, scale in enumerate(theta):
        members = group == nest
        term, conditional[..., members] = logsum(
            cost[..., members], alpha=alpha / scale, beta=beta[..., members] / scale
        )
        inclusive.append(term)
    aggregate, mass = logsum(np.stack(inclusive, axis=-1), alpha=alpha, level=level)
    return aggregate, conditional * mass[..., group]


def share_jacobian(shares, alpha=1.0):
    """Return d p_i / d cost_j for a multinomial logit with fixed choice set."""
    probabilities = np.asarray(shares, float)
    if (
        probabilities.ndim < 1
        or not probabilities.shape[-1]
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(-1), 1.0, rtol=0.0, atol=_SHARE_SUM_ATOL)
    ):
        raise ValueError("expected a probability vector along the final axis")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("positive logit sensitivity required")
    return (
        alpha
        * probabilities[..., :, None]
        * (probabilities[..., None, :] - np.eye(probabilities.shape[-1]))
    )
