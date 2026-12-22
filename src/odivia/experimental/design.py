"""Local sensor design with independent measurement errors."""

import numpy as np

from .._validation import MATRIX_NDIM, is_index


def _indices(values, m):
    indices = list(values)
    if not all(is_index(index, m) for index in indices):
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
    derivatives = np.asarray(jacobian, dtype=float)
    if (
        derivatives.ndim != MATRIX_NDIM
        or not all(derivatives.shape)
        or not np.isfinite(derivatives).all()
    ):
        raise ValueError("supply a finite, nonempty sensor-by-parameter matrix")
    sensor_count, parameter_count = derivatives.shape
    fixed, options = _indices(installed, sensor_count), _indices(candidates, sensor_count)
    if set(fixed).intersection(options):
        raise ValueError("an installed sensor cannot be a candidate")
    sigma = np.broadcast_to(np.asarray(noise_sd, float), (sensor_count,))
    units = np.broadcast_to(np.asarray(scales, float), (parameter_count,))
    if not all(np.isfinite(v).all() and (v > 0).all() for v in (sigma, units)):
        raise ValueError("noise standard deviations and parameter scales must be positive")
    weighted = derivatives * units / sigma[:, None]
    if not np.isfinite(weighted).all():
        raise ValueError("nonfinite scaled Jacobian")
    scores = {}
    for candidate in options:
        rows = weighted[[*fixed, candidate]]
        if len(rows) < parameter_count:
            scores[candidate] = 0.0
            continue
        singular_values = np.linalg.svd(rows, compute_uv=False)
        threshold = singular_values[0] * np.finfo(float).eps * max(rows.shape)
        scores[candidate] = float(singular_values[-1]) if singular_values[-1] > threshold else 0.0
    return scores
