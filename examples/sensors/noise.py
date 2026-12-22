"""A paired noise experiment. All observations come from the same model."""

import numpy as np

from experiment import FIRST, NAMES, TRUE, design, fit, local_matrix, run


def study(draws=50, sd=0.1, seed=2026):
    """Compare two candidate sensors at fixed first sensor and equal error variance."""
    if draws < 1 or sd < 0 or not np.isfinite(sd):
        raise ValueError("specify positive draws and nonnegative finite noise")
    jac = local_matrix(run([0, 0]))
    scores = design(jac)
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
                p, fitted = fit(truth[selected] + delta, selected)
            except (ArithmeticError, np.linalg.LinAlgError, ValueError):
                continue
            holdout = fitted.base.flow[unseen] - truth[unseen]
            errors.append([*(p - TRUE), np.sqrt(np.mean(holdout**2))])
        row = {"failed": draws - len(errors)}
        if errors:
            e = np.array(errors)
            row.update(
                wait_mae_seconds=float(np.mean(abs(e[:, 0])) * 60),
                capacity_mae_pp=float(np.mean(abs(e[:, 1])) * 10),
                scaled_rmse=float(np.sqrt(np.mean(np.sum(e[:, :2]**2, axis=1)))),
                mean_heldout_rmse=float(np.mean(e[:, 2])),
            )
        results[NAMES[second]] = row
    return results


if __name__ == "__main__":
    print("Paired trials: 50, Gaussian sd: 0.1 trips, RNG seed: 2026")
    for road, result in study().items():
        print(road)
        for key, value in result.items():
            print(f"  {key:<22} {value:.7g}")
