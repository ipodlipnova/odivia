"""Accelerated block descent for the sum-exp dual, Chapter 2, Algorithm 1."""

from dataclasses import dataclass
from math import hypot, log, sqrt

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from .network import vector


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
    if not rows or any(r.ndim != 1 or not r.size or r.dtype.kind not in "iu" for r in rows):
        raise ValueError("use nonempty blocks of integer row IDs")
    if not np.array_equal(np.sort(np.concatenate(rows)), np.arange(m)):
        raise ValueError("blocks must partition all constraint rows exactly once")
    blocks, constants = [], []
    for ids in rows:
        part = a[ids]
        if not part.nnz:
            continue
        # A local CSR matrix uses only columns touched by this row block.
        cols, local = np.unique(part.indices, return_inverse=True)
        mat = sparse.csr_matrix((part.data, local, part.indptr), shape=(len(ids), len(cols)))
        rho2 = float(mat.power(2).sum(axis=0).max())
        bound = rho2 / gamma
        if np.all(mat.data >= 0):
            overlap = np.bincount(local)
            row = np.repeat(np.arange(len(ids)), np.diff(mat.indptr))
            sharper = np.max(b[ids[row]] * overlap[local] * mat.data) / gamma
            bound = min(bound, sharper)
        blocks.append((ids, cols, mat))
        constants.append((sqrt(2 * log(2) * bound), sqrt(2 * rho2) / gamma))
    return blocks, np.array(constants).T


class _Alias:
    """Walker sampling from a fixed vector of positive weights."""

    def __init__(self, weights):
        n = len(weights)
        p = weights * (n / weights.sum())
        small = list(np.flatnonzero(p < 1))
        large = list(np.flatnonzero(p >= 1))
        self.alias = np.arange(n)
        self.prob = np.ones(n)
        while small and large:
            i, j = small.pop(), large.pop()
            self.prob[i] = p[i]
            self.alias[i] = j
            p[j] -= 1 - p[i]
            (small if p[j] < 1 else large).append(j)

    def draw(self, rng):
        i = rng.integers(len(self.prob))
        return i if rng.random() < self.prob[i] else self.alias[i]


def _exp(scores):
    with np.errstate(over="raise", invalid="raise"):
        x = np.exp(scores)
    if not np.isfinite(x).all() or (x == 0).any():
        raise FloatingPointError("exponential outside working range, check costs and gamma")
    return x


def solve_entropy(matrix, target, costs, *, gamma, certificate, feasible, radius,
                  gap_bound, epsilon, delta=0.1, blocks=None, anchor=None, seed=0,
                  max_steps=100_000):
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
    if (not np.isfinite([gamma, radius, gap_bound, epsilon, delta]).all()
            or min(gamma, epsilon) <= 0 or min(radius, gap_bound) < 0
            or not 0 < delta < 1 or not isinstance(max_steps, int) or max_steps < 0):
        raise ValueError("invalid schedule parameters")
    b = vector(target, m, "target", nonnegative=False)
    c = vector(costs, n, "costs", nonnegative=False)
    q = vector(certificate, m, "certificate", nonnegative=False)
    witness = vector(feasible, n, "feasible")
    if (np.max(abs(a.T @ q - 1)) > 1e-10 or abs(q @ b - 1) > 1e-10):
        raise ValueError("invalid redundancy certificate")
    if (np.min(witness) <= 0 or np.max(abs(a @ witness - b)) > 1e-10
            or abs(witness.sum() - 1) > 1e-10):
        raise ValueError("a strictly positive feasible probability vector is required")
    if np.any((np.diff(a.indptr) == 0) & (b != 0)):
        raise ValueError("a zero constraint row requires a zero target")
    v = np.zeros(m) if anchor is None else vector(anchor, m, "anchor", nonnegative=False).copy()
    parts, roots = _partition(a, b, blocks, gamma)

    def finish(u, k, complete):
        score = (a.T @ u - c) / gamma
        x = _exp(score)
        lz = logsumexp(score)
        return EntropyResult(u, x, np.exp(score - lz), float(np.max(abs(a @ x - b))),
                             float(gamma * x.sum() - b @ u), float(gamma * lz - b @ u),
                             k, complete)

    if radius == 0 or gap_bound <= epsilon:
        return finish(v, 0, True)
    if not parts or not np.isfinite(roots).all() or (roots <= 0).any():
        raise ValueError("unusable block curvature bounds")
    c0, c1 = roots.sum(axis=1)
    first, second = map(_Alias, roots)
    rng = np.random.default_rng(seed)
    time = float(radius)**2 / (2 * gap_bound)
    budget = float(radius)**2 / delta
    if not 0 < time < np.inf or not 0 < budget < np.inf:
        raise FloatingPointError("initial schedule outside working range")
    # w = T(u-v), projected = A.T @ v - c, offset = A.T @ w.
    w, projected, offset = np.zeros(m), a.T @ v - c, np.zeros(n)
    for k in range(1, max_steps + 1):
        scale = sqrt(5 * budget / time)
        total = c0 + scale * c1
        step = (1 + hypot(1, 2 * total * sqrt(time))) / (2 * total**2)
        if not np.isfinite(step) or not np.isfinite(time + step) or time + step <= time:
            raise FloatingPointError("block schedule stalled, check problem scaling")
        time += step
        table = first if rng.random() * total < c0 else second
        j = table.draw(rng)
        ids, cols, mat = parts[j]
        root = roots[0, j] + scale * roots[1, j]
        prob = root / total
        x = _exp((projected[cols] + offset[cols] / time) / gamma)
        grad = mat @ x - b[ids]
        dv = -(step / prob) * grad
        dw = time * (-grad / root**2 - dv)
        v[ids] += dv
        w[ids] += dw
        projected[cols] += mat.T @ dv
        offset[cols] += mat.T @ dw
        if time >= budget / epsilon:
            return finish(v + w / time, k, True)
    return finish(v + w / time, max_steps, False)
