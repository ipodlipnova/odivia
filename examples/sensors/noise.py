"""A paired noise experiment. All observations come from the same model."""

import numpy as np
from experiment import (
    CAPACITY_PERCENT,
    COUNT_SD,
    FIRST,
    NAMES,
    SECONDS_PER_MINUTE,
    TRUE,
    design,
    fit,
    local_matrix,
    run,
)

DEFAULT_DRAWS = 50
DEFAULT_SEED = 2026


def study(draws=DEFAULT_DRAWS, sd=COUNT_SD, seed=DEFAULT_SEED):
    """Compare two candidate sensors at fixed first sensor and equal error variance."""
    if draws < 1 or sd < 0 or not np.isfinite(sd):
        raise ValueError("specify positive draws and nonnegative finite noise")
    jacobian = local_matrix(run([0, 0]))
    scores = design(jacobian)
    ranking = sorted(scores, key=scores.get, reverse=True)
    truth = run(TRUE).base.flow
    # Common noise draws make comparisons between placements paired.
    noise = np.random.default_rng(seed).normal(scale=sd, size=(draws, 2))
    results = {}
    for second in ranking[:2]:
        selected = [FIRST, second]
        unseen = np.setdiff1d(np.arange(len(truth)), selected)
        errors = []
        for delta in noise:
            try:
                parameters, fitted = fit(truth[selected] + delta, selected)
            except (ArithmeticError, np.linalg.LinAlgError, ValueError):
                continue
            holdout = fitted.base.flow[unseen] - truth[unseen]
            errors.append([*(parameters - TRUE), np.sqrt(np.mean(holdout**2))])
        row = {"failed": draws - len(errors)}
        if errors:
            samples = np.array(errors)
            row.update(
                wait_mae_seconds=float(np.mean(abs(samples[:, 0])) * SECONDS_PER_MINUTE),
                capacity_mae_pp=float(np.mean(abs(samples[:, 1])) * CAPACITY_PERCENT),
                scaled_rmse=float(np.sqrt(np.mean(np.sum(samples[:, :2] ** 2, axis=1)))),
                mean_heldout_rmse=float(np.mean(samples[:, 2])),
            )
        results[NAMES[second]] = row
    return results


if __name__ == "__main__":
    print(
        f"Paired trials: {DEFAULT_DRAWS}, Gaussian sd: {COUNT_SD} trips, RNG seed: {DEFAULT_SEED}"
    )
    for road, result in study().items():
        print(road)
        for key, value in result.items():
            print(f"  {key:<22} {value:.7g}")
