"""Bilevel OD recovery from partial counts by Adam and proportional fitting."""

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from ._active import DEFAULT_ACTIVE_ATOL
from ._validation import demand_matrix
from .assignment import Equilibrium, solve
from .balance import DEFAULT_IPF_LIMIT, DEFAULT_IPF_TOL, Margins
from .sensitivity import DEFAULT_REGULARIZATION, Sensitivity

# The derivative needs a tighter equilibrium than a typical forward solve.
_PATH_ASSIGNMENT = {"method": "paths", "max_iter": 300, "tol": 1e-14}
# (history, new sample) weights. Keep the decimal weights for reproducibility.
_FIRST_MOMENT = (0.9, 0.1)
_SECOND_MOMENT = (0.999, 0.001)
_ADAM_EPSILON = 1e-8


@dataclass(frozen=True)
class Recovery:
    best: Equilibrium
    best_step: int
    objective: np.ndarray
    gaps: np.ndarray
    active_counts: np.ndarray
    unconverged: int


def _observations(network, observed, mask):
    mask = np.asarray(mask)
    measurements = np.asarray(observed, float)
    if mask.dtype.kind != "b" or mask.shape != (network.m,) or measurements.shape != mask.shape:
        raise ValueError("provide a link-count vector and boolean link mask")
    if (
        not mask.any()
        or not np.isfinite(measurements[mask]).all()
        or (measurements[mask] < 0).any()
    ):
        raise ValueError("provide at least one valid observed count")
    return measurements, mask


def _margins(network, demand, allowed):
    distances, _ = network.shortest(network.cost.free_time)
    valid = np.isfinite(distances) & ~np.eye(network.n, dtype=bool)
    if allowed is not None:
        allowed = np.asarray(allowed)
        if allowed.shape != demand.shape or allowed.dtype.kind != "b":
            raise ValueError("allowed must be a boolean OD mask")
        valid &= allowed
    if demand[~valid].any():
        raise ValueError("initial demand outside the support")
    return Margins(demand.sum(1), demand.sum(0), valid)


class _Adam:
    """Moment estimates for one recovery run, with bias correction."""

    def __init__(self, demand):
        self.first = np.zeros_like(demand)
        self.second = np.zeros_like(demand)

    def direction(self, gradient, step):
        beta1, sample1 = _FIRST_MOMENT
        beta2, sample2 = _SECOND_MOMENT
        self.first = beta1 * self.first + sample1 * gradient
        self.second = beta2 * self.second + sample2 * gradient**2
        mean = self.first / (1 - beta1**step)
        mean_square = self.second / (1 - beta2**step)
        return mean / (np.sqrt(mean_square) + _ADAM_EPSILON)


def _loss_gradient(response, method, residual, demand, support, gamma):
    if method == "adjoint":
        gradient = response.adjoint(residual)
    else:
        gradient = (response.jacobian().T @ residual).reshape(demand.shape)
    gradient[~support] = 0
    gradient[support] += gamma * np.log(demand[support])
    return gradient


def _validate_parameters(gradient, steps, gamma, decay, rate):
    if gradient not in ("adjoint", "full"):
        raise ValueError("gradient must be 'adjoint' or 'full'")
    if not isinstance(steps, int) or steps < 0 or min(gamma, decay, rate) < 0 or rate == 0:
        raise ValueError("invalid recovery parameters")
    if not np.isfinite([gamma, decay, rate]).all():
        raise ValueError("nonfinite recovery parameter")


def _assignment_options(assignment):
    """Override settings within the chosen method, keeping its own defaults."""
    overrides = {} if assignment is None else dict(assignment)
    if overrides.get("method", "paths") == "paths":
        return _PATH_ASSIGNMENT | overrides
    return overrides  # solve supplies the Frank-Wolfe defaults and validates the method.


def recover(
    network,
    initial,
    observed,
    mask,
    *,
    steps=100,
    gamma=0.01,
    rate=4.0,
    decay=0.03,
    eta=DEFAULT_REGULARIZATION,
    atol=DEFAULT_ACTIVE_ATOL,
    allowed=None,
    gradient="adjoint",
    assignment=None,
    allow_inexact=False,
    ipf_tol=DEFAULT_IPF_TOL,
    ipf_limit=DEFAULT_IPF_LIMIT,
):
    """Fit counts on masked edges. Preserve the initial row/column sums.

    Unmeasured entries may be NaN. Only supported OD entries are updated.
    Partial assignment settings override the high-accuracy path defaults.
    Pass assignment={"method": "fw"} for Frank-Wolfe defaults. The best evaluated
    objective includes step zero. No monotonicity of Adam is assumed.
    """
    _validate_parameters(gradient, steps, gamma, decay, rate)
    measurements, mask = _observations(network, observed, mask)
    demand = demand_matrix(initial, network.n)
    margins = _margins(network, demand, allowed)
    support = margins.support
    if (demand[support] == 0).any():
        demand = margins.project(demand, tol=ipf_tol, max_iter=ipf_limit)
    options = _assignment_options(assignment)
    optimizer = _Adam(demand)
    objectives, gaps, active_counts = [], [], []
    unconverged = 0
    best_value = np.inf
    for step in range(steps + 1):
        equilibrium = solve(network, demand, **options)
        if not equilibrium.converged:
            unconverged += 1
            if not allow_inexact:
                raise RuntimeError(
                    f"assignment gap {equilibrium.gap:.3g} at step {step} exceeds tolerance"
                )
        residual = np.zeros(network.m)
        residual[mask] = equilibrium.flow[mask] - measurements[mask]
        value = 0.5 * (residual @ residual) + gamma * (xlogy(demand, demand) - demand).sum()
        if not np.isfinite(value):
            raise FloatingPointError("nonfinite objective")
        objectives.append(value)
        gaps.append(equilibrium.gap)
        if value < best_value:
            best, best_step, best_value = equilibrium, step, value
        if step == steps:
            break
        response = Sensitivity(equilibrium, eta=eta, atol=atol, allow_inexact=allow_inexact)
        active_counts.append(response.size)
        loss_gradient = _loss_gradient(response, gradient, residual, demand, support, gamma)
        update = optimizer.direction(loss_gradient, step + 1)
        step_size = rate / np.sqrt(1 + decay * step)
        demand = margins.project(demand - step_size * update, tol=ipf_tol, max_iter=ipf_limit)
    return Recovery(
        best, best_step, np.array(objectives), np.array(gaps), np.array(active_counts), unconverged
    )
