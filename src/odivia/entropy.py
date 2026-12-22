"""Accelerated block descent for the sum-exp dual, Chapter 2, Algorithm 1."""

from dataclasses import dataclass
from math import hypot, log, sqrt

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from ._validation import vector

_CERTIFICATE_ATOL = 1e-10
_SCALE_FACTOR = 5  # Coefficient in the square-root term of Algorithm 1.


@dataclass(frozen=True)
class EntropyResult:
    """The stopping schedule and the actual primal residual are separate diagnostics."""

    dual: np.ndarray
    response: np.ndarray
    probabilities: np.ndarray
    residual: float
    sum_exp: float
    log_sum_exp: float
    steps: int
    schedule_complete: bool


def _partition(a, b, groups, gamma):
    m = a.shape[0]
    if groups is None:
        groups = ([i] for i in range(m))
    rows = [np.asarray(group) for group in groups]
    if not rows or any(
        group.ndim != 1 or not group.size or group.dtype.kind not in "iu" for group in rows
    ):
        raise ValueError("use nonempty blocks of integer row IDs")
    if not np.array_equal(np.sort(np.concatenate(rows)), np.arange(m)):
        raise ValueError("blocks must partition all constraint rows exactly once")
    blocks, constants = [], []
    for row_ids in rows:
        block = a[row_ids]
        if not block.nnz:
            continue
        # A local CSR matrix uses only columns touched by this row block.
        columns, column_ids = np.unique(block.indices, return_inverse=True)
        local_matrix = sparse.csr_matrix(
            (block.data, column_ids, block.indptr), shape=(len(row_ids), len(columns))
        )
        rho_squared = float(local_matrix.power(2).sum(axis=0).max())
        bound = rho_squared / gamma
        if np.all(local_matrix.data >= 0):
            overlap = np.bincount(column_ids)
            row = np.repeat(np.arange(len(row_ids)), np.diff(local_matrix.indptr))
            sharper = np.max(b[row_ids[row]] * overlap[column_ids] * local_matrix.data) / gamma
            bound = min(bound, sharper)
        blocks.append((row_ids, columns, local_matrix))
        constants.append((sqrt(2 * log(2) * bound), sqrt(2 * rho_squared) / gamma))
    return blocks, np.array(constants).T


class _Alias:
    """Walker sampling from a fixed vector of positive weights."""

    def __init__(self, weights):
        n = len(weights)
        scaled = weights * (n / weights.sum())
        small = list(np.flatnonzero(scaled < 1))
        large = list(np.flatnonzero(scaled >= 1))
        self.alias = np.arange(n)
        self.prob = np.ones(n)
        while small and large:
            index, partner = small.pop(), large.pop()
            self.prob[index] = scaled[index]
            self.alias[index] = partner
            scaled[partner] -= 1 - scaled[index]
            (small if scaled[partner] < 1 else large).append(partner)

    def draw(self, rng):
        index = rng.integers(len(self.prob))
        return index if rng.random() < self.prob[index] else self.alias[index]


def _exp(scores):
    with np.errstate(over="raise", invalid="raise"):
        x = np.exp(scores)
    if not np.isfinite(x).all() or (x == 0).any():
        raise FloatingPointError("exponential outside working range, check costs and gamma")
    return x


def _check_certificate(a, b, q, witness):
    if np.max(abs(a.T @ q - 1)) > _CERTIFICATE_ATOL or abs(q @ b - 1) > _CERTIFICATE_ATOL:
        raise ValueError("invalid redundancy certificate")
    if (
        np.min(witness) <= 0
        or np.max(abs(a @ witness - b)) > _CERTIFICATE_ATOL
        or abs(witness.sum() - 1) > _CERTIFICATE_ATOL
    ):
        raise ValueError("a strictly positive feasible probability vector is required")
    if np.any((np.diff(a.indptr) == 0) & (b != 0)):
        raise ValueError("a zero constraint row requires a zero target")


def _result(a, b, c, gamma, dual, steps, complete):
    scores = (a.T @ dual - c) / gamma
    response = _exp(scores)
    log_normalizer = logsumexp(scores)
    return EntropyResult(
        dual,
        response,
        np.exp(scores - log_normalizer),
        float(np.max(abs(a @ response - b))),
        float(gamma * response.sum() - b @ dual),
        float(gamma * log_normalizer - b @ dual),
        steps,
        complete,
    )


def solve_entropy(
    matrix,
    target,
    costs,
    *,
    gamma,
    certificate,
    feasible,
    radius,
    gap_bound,
    epsilon,
    delta=0.1,
    blocks=None,
    anchor=None,
    seed=0,
    max_steps=100_000,
):
    """Run Algorithm 1 with the explicit block step and a finite work limit.

    The constraints are A x = b. Supply a positive feasible vector and q with
    A.T @ q = 1 and q @ b = 1. The caller must bound the anchor's distance
    to a dual minimum and its initial dual gap by radius and gap_bound.
    The method does not estimate or certify these two inputs.

    The dual response need not satisfy the constraints at finite precision.
    Check residual and schedule_complete before using it. See docs/entropy.md.
    """
    a = sparse.csr_matrix(matrix, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    m, n = a.shape
    if not m or not n or not np.isfinite(a.data).all():
        raise ValueError("a finite, nonempty constraint matrix is required")
    if (
        not np.isfinite([gamma, radius, gap_bound, epsilon, delta]).all()
        or min(gamma, epsilon) <= 0
        or min(radius, gap_bound) < 0
        or not 0 < delta < 1
        or not isinstance(max_steps, int)
        or max_steps < 0
    ):
        raise ValueError("invalid schedule parameters")
    b = vector(target, m, "target", nonnegative=False)
    c = vector(costs, n, "costs", nonnegative=False)
    q = vector(certificate, m, "certificate", nonnegative=False)
    witness = vector(feasible, n, "feasible")
    _check_certificate(a, b, q, witness)
    v = np.zeros(m) if anchor is None else vector(anchor, m, "anchor", nonnegative=False).copy()
    parts, roots = _partition(a, b, blocks, gamma)

    if radius == 0 or gap_bound <= epsilon:
        return _result(a, b, c, gamma, v, 0, True)
    if not parts or not np.isfinite(roots).all() or (roots <= 0).any():
        raise ValueError("unusable block curvature bounds")
    # The tables sample in proportion to sqrt(kappa) and sqrt(nu), Eq. (2.28).
    root_kappa_sum, root_nu_sum = roots.sum(axis=1)
    kappa_table, nu_table = map(_Alias, roots)
    rng = np.random.default_rng(seed)
    weight_sum = float(radius) ** 2 / (2 * gap_bound)
    potential_bound = float(radius) ** 2 / delta
    if not 0 < weight_sum < np.inf or not 0 < potential_bound < np.inf:
        raise FloatingPointError("initial schedule outside working range")
    # Store w = T(u-v), with T = weight_sum. Update projections on touched columns only.
    w, base_scores, score_offset = np.zeros(m), a.T @ v - c, np.zeros(n)
    for iteration in range(1, max_steps + 1):
        scale = sqrt(_SCALE_FACTOR * potential_bound / weight_sum)
        total_weight = root_kappa_sum + scale * root_nu_sum
        step = (1 + hypot(1, 2 * total_weight * sqrt(weight_sum))) / (2 * total_weight**2)
        if (
            not np.isfinite(step)
            or not np.isfinite(weight_sum + step)
            or weight_sum + step <= weight_sum
        ):
            raise FloatingPointError("block schedule stalled, check problem scaling")
        weight_sum += step
        table = kappa_table if rng.random() * total_weight < root_kappa_sum else nu_table
        block_index = table.draw(rng)
        rows, columns, block = parts[block_index]
        block_weight = roots[0, block_index] + scale * roots[1, block_index]
        probability = block_weight / total_weight
        response = _exp((base_scores[columns] + score_offset[columns] / weight_sum) / gamma)
        gradient = block @ response - b[rows]
        delta_v = -(step / probability) * gradient
        delta_w = weight_sum * (-gradient / block_weight**2 - delta_v)
        v[rows] += delta_v
        w[rows] += delta_w
        base_scores[columns] += block.T @ delta_v
        score_offset[columns] += block.T @ delta_w
        if weight_sum >= potential_bound / epsilon:
            return _result(a, b, c, gamma, v + w / weight_sum, iteration, True)
    return _result(a, b, c, gamma, v + w / weight_sum, max_steps, False)
