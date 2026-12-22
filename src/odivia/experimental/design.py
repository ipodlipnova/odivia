"""Local sensor design with independent measurement errors."""

import numpy as np


def _indices(values, m):
    indices = list(values)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
           or not 0 <= i < m for i in indices):
        raise ValueError("use zero-based integer sensor indices within the Jacobian")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate sensor indices")
    return [int(i) for i in indices]


def sensor_scores(jacobian, installed, candidates, *, noise_sd=1.0, scales=1.0):
    """Score each one-sensor extension by its smallest singular value.

    Rows of jacobian represent potential measurements and columns represent
    physical parameters. Multiply columns by positive parameter scales and
    divide rows by independent measurement standard deviations. Return a
    dict of candidate index to score, with zero for numerical rank deficiency.
    Compare scores only under the same scaling and error model.
    """
    jac = np.asarray(jacobian, dtype=float)
    if jac.ndim != 2 or not all(jac.shape) or not np.isfinite(jac).all():
        raise ValueError("supply a finite, nonempty sensor-by-parameter matrix")
    m, p = jac.shape
    fixed, options = _indices(installed, m), _indices(candidates, m)
    if set(fixed).intersection(options):
        raise ValueError("an installed sensor cannot be a candidate")
    sigma = np.broadcast_to(np.asarray(noise_sd, float), (m,))
    units = np.broadcast_to(np.asarray(scales, float), (p,))
    if not all(np.isfinite(v).all() and (v > 0).all() for v in (sigma, units)):
        raise ValueError("noise standard deviations and parameter scales must be positive")
    weighted = jac * units / sigma[:, None]
    if not np.isfinite(weighted).all():
        raise ValueError("nonfinite scaled Jacobian")
    scores = {}
    for i in options:
        rows = weighted[fixed + [i]]
        if len(rows) < p:
            scores[i] = 0.0
            continue
        s = np.linalg.svd(rows, compute_uv=False)
        threshold = s[0] * np.finfo(float).eps * max(rows.shape)
        scores[i] = float(s[-1]) if s[-1] > threshold else 0.0
    return scores
