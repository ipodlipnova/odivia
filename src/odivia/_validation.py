"""Shape and domain checks shared by the numerical routines."""

import numpy as np

MATRIX_NDIM = 2


def vector(values, size, name, *, nonnegative=True):
    array = np.asarray(values, dtype=float)
    if (
        array.shape != (size,)
        or not np.isfinite(array).all()
        or (nonnegative and (array < 0).any())
    ):
        raise ValueError(
            f"{name} must be a finite vector of length {size}"
            + (" with nonnegative entries" if nonnegative else "")
        )
    return array


def demand_matrix(values, n, *, signed=False):
    array = np.asarray(values, dtype=float)
    if array.shape != (n, n) or not np.isfinite(array).all() or array.diagonal().any():
        raise ValueError(f"expected a finite {n} by {n} OD matrix with zero diagonal")
    if not signed and (array < 0).any():
        raise ValueError("negative demand")
    return array


def is_index(value, upper):
    """Python and NumPy booleans are masks, never node, mode or link IDs."""
    return (
        isinstance(value, (int, np.integer)) and not isinstance(value, bool) and 0 <= value < upper
    )
