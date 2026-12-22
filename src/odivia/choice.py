"""Logsum aggregation and entropy-minimizing trip distribution."""

import numpy as np
from scipy.special import logsumexp

from .balance import DEFAULT_BALANCE_TOL, Margins, balance_costs

_SHARE_SUM_ATOL = 1e-10


def _center_choices(cost, beta, alpha, level):
    """Remove common terms before mixing costs and alternative-specific utilities."""
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(level):
        raise ValueError("invalid logit parameters")
    if cost.ndim < 1 or cost.shape[-1] == 0 or not np.isfinite(beta).all():
        raise ValueError("invalid alternatives")
    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("use finite costs or +inf for unavailable alternatives")
    available = np.isfinite(cost)
    minimum = cost.min(axis=-1)
    maximum = beta.max(axis=-1, where=available, initial=-np.inf)
    cost_base = np.where(np.isfinite(minimum), minimum, 0.0)
    utility_base = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(over="raise", invalid="raise"):
        offset = cost_base + (level - utility_base) / alpha
        centered_cost = cost - cost_base[..., None]
        centered_beta = np.where(available, beta, utility_base[..., None]) - utility_base[..., None]
    return centered_cost, centered_beta, offset


def logsum(cost, alpha=1.0, beta=0.0, level=0.0):
    """Return generalized cost and logit probabilities over the last axis.

    beta holds alternative-specific utility constants. level sets the cost
    normalization. A cost of +inf excludes an option. An empty choice set
    returns cost +inf and all probabilities zero.
    """
    cost, beta = np.broadcast_arrays(np.asarray(cost, float), np.asarray(beta, float))
    cost, beta, offset = _center_choices(cost, beta, alpha, level)
    # Normalize before adding the common utility offset back. Otherwise the
    # small log partition can vanish next to a very large travel cost.
    with np.errstate(over="raise", invalid="raise"):
        utilities = beta - alpha * cost
        peak = utilities.max(axis=-1, keepdims=True)
        available = np.isfinite(peak)
        centered = utilities - np.where(available, peak, 0.0)
        log_mass = np.where(available, logsumexp(centered, axis=-1, keepdims=True), 0.0)
        shares = np.exp(centered - log_mass)
        aggregate = offset - (peak[..., 0] + log_mass[..., 0]) / alpha
    return aggregate, shares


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
    # Retain small within-nest corrections when comparing the nests.
    cost, beta, offset = _center_choices(cost, beta, alpha, level)
    conditional = np.zeros_like(cost)
    inclusive = []
    for nest, scale in enumerate(theta):
        members = group == nest
        term, conditional[..., members] = logsum(
            cost[..., members], alpha=alpha / scale, beta=beta[..., members] / scale
        )
        inclusive.append(term)
    aggregate, mass = logsum(np.stack(inclusive, axis=-1), alpha=alpha)
    return aggregate + offset, conditional * mass[..., group]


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
