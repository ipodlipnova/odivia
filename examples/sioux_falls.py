"""Numerical checks and recovery experiments on an external TNTP data directory."""

import argparse
from pathlib import Path

import numpy as np

from odivia import (
    Margins,
    Sensitivity,
    active_edges,
    read_network,
    read_od,
    read_trips,
    recover,
    solve,
)

# TNTP uses one-based zone IDs. Convert only at the NumPy indexing boundary.
_SINGLE_PAIRS = ((2, 1), (1, 2), (12, 13), (1, 3), (3, 1), (12, 3))
_EXCHANGES = ((1, 2, 3, 4), (1, 12, 2, 3))
_EXPECTED_DATA = (24, 76, 528, 360600)  # Nodes, links, positive OD pairs, total trips.
_PATHS = {"method": "paths", "max_iter": 300, "tol": 1e-14}
_FRANK_WOLFE = {"method": "fw", "tol": 5e-5, "max_iter": 200}
_REFERENCE_ITERATIONS = 1000
_ADJOINT_ATOL = 1e-7
_FORWARD_ATOL = 1e-9
_RELATIVE_STEP = 1e-4
_DISCREPANCY_LIMIT = 1e-4
_STEP_FACTORS = (1.0, 2.0, 0.5)
_SEED = 42
_MASK_SEEDS = {"random": 1045, "random2": 1046}
_INITIAL_NOISE_SCALE = 1.6  # Multiples of mean positive demand.


def load_data(folder):
    network = read_network(folder / "SiouxFalls_net.tntp")
    od_file = folder / "SiouxFalls_od.csv"
    demand = (
        read_od(od_file, network.n)
        if od_file.exists()
        else read_trips(folder / "SiouxFalls_trips.tntp", network.n)
    )
    if (network.n, network.m, np.count_nonzero(demand), demand.sum()) != _EXPECTED_DATA:
        raise ValueError("unexpected Sioux Falls variant; check trip units and network")
    return network, demand


def _directions(demand):
    for origin, destination in _SINGLE_PAIRS:
        direction = np.zeros_like(demand)
        direction[origin - 1, destination - 1] = 1.0
        yield f"{origin}->{destination}", direction, "relative"
    for first, second, left, right in _EXCHANGES:
        direction = np.zeros_like(demand)
        direction[first - 1, left - 1] = direction[second - 1, right - 1] = 1
        direction[first - 1, right - 1] = direction[second - 1, left - 1] = -1
        yield f"exchange {first}/{second} to {left}/{right}", direction, "absolute"


def _central_difference(network, demand, direction, step, active):
    if step <= 0:
        raise ValueError("the two-sided step must preserve demand support")
    plus, minus = [solve(network, demand + sign * step * direction, **_PATHS) for sign in (1, -1)]
    if not (plus.converged and minus.converged):
        raise ArithmeticError("unresolved finite-difference assignment")
    changed = [int(np.sum(active != active_edges(network, eq.times))) for eq in (plus, minus)]
    return (plus.flow - minus.flow) / (2 * step), changed


def check(network, demand):
    response = Sensitivity(solve(network, demand, **_PATHS))
    print(
        "Gap, active arcs, positivity margin:",
        response.equilibrium.gap,
        response.size,
        response.positivity_margin(),
    )
    print("Zero-demand leaves (one-based):", (response.zero_demand_leaves() + 1).tolist())
    jacobian = response.jacobian()
    residual = np.random.default_rng(_SEED).standard_normal(network.m)
    discrepancy = np.max(np.abs(jacobian.T @ residual - response.adjoint(residual).ravel()))
    print("Max adjoint discrepancy:", discrepancy)
    if not np.isfinite(discrepancy) or discrepancy > _ADJOINT_ATOL:
        raise ArithmeticError("adjoint check failed")
    print("Direction | step | changed active arcs (+,-) | discrepancy")
    for name, direction, metric in _directions(demand):
        analytical = response.forward(direction)
        np.testing.assert_allclose(analytical, jacobian @ direction.ravel(), atol=_FORWARD_ATOL)
        for factor in _STEP_FACTORS:
            step = factor * _RELATIVE_STEP * np.min(demand[direction != 0])
            numerical, changed = _central_difference(
                network, demand, direction, step, response.active
            )
            error = np.linalg.norm(numerical - analytical)
            if metric == "relative":
                if not np.linalg.norm(numerical):
                    raise ArithmeticError("zero finite-difference norm")
                error /= np.linalg.norm(numerical)
            print(f"{name} | {step:.3g} | {changed} | {error:.6e} {metric}")
            if any(changed) or not error < _DISCREPANCY_LIMIT:
                raise ArithmeticError("check the active set and inner accuracy")


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def evaluate(network, truth, estimate, options):
    """Mean relative error on the 12 directed deletions from Section 3.3.3."""
    edges = [
        (8, 16),
        (11, 12),
        (13, 12),
        (14, 15),
        (16, 8),
        (17, 19),
        (18, 7),
        (19, 20),
        (21, 24),
        (22, 20),
        (24, 13),
        (24, 23),
    ]
    errors, worst = [], 0.0
    for tail, head in edges:
        (edge,) = np.flatnonzero((network.tail == tail - 1) & (network.head == head - 1))
        reduced = network.without(edge)
        baseline, forecast = [solve(reduced, trips, **options) for trips in (truth, estimate)]
        errors.append(relative(forecast.flow, baseline.flow))
        worst = max(worst, baseline.gap, forecast.gap)
    return float(np.mean(errors)), worst


def experiment(network, demand, args):
    rng = np.random.default_rng(_SEED)
    margins = Margins(demand.sum(1), demand.sum(0), ~np.eye(network.n, dtype=bool))
    initial = margins.project(
        demand + rng.normal(0, _INITIAL_NOISE_SCALE * demand[demand > 0].mean(), demand.shape)
    )
    use_fw = args.solver == "fw"
    options = _FRANK_WOLFE if use_fw else _PATHS
    reference = solve(
        network, demand, **({**options, "max_iter": _REFERENCE_ITERATIONS} if use_fw else options)
    )
    reference_flow = reference.flow
    if not 1 <= args.links <= network.m:
        raise ValueError("invalid number of observed links")
    if args.mask in _MASK_SEEDS:
        order = np.random.default_rng(_MASK_SEEDS[args.mask]).permutation(network.m)
    else:
        order = np.argsort(-reference_flow if args.mask == "largest" else reference_flow)
    mask = np.zeros(network.m, dtype=bool)
    mask[order[: args.links]] = True
    print(
        "Reference gap:",
        reference.gap,
        "Initial relative OD L1:",
        abs(initial - demand).sum() / demand.sum(),
    )
    print("Inner solver:", args.solver, "Mask:", args.mask, int(mask.sum()), "steps:", args.steps)
    result = recover(
        network,
        initial,
        np.where(mask, reference_flow, np.nan),
        mask,
        steps=args.steps,
        assignment=options,
        gradient=args.gradient,
        allow_inexact=use_fw,
    )
    print(
        "Best step:",
        result.best_step,
        "Objective (initial, best):",
        result.objective[0],
        result.objective.min(),
    )
    print(
        "Full-flow error:",
        relative(result.best.flow, reference_flow),
        "Maximum marginal error:",
        margins.error(result.best.demand),
    )
    print(
        "Missed gap targets:",
        result.unconverged,
        "of",
        len(result.gaps),
        "Max gap:",
        result.gaps.max(),
    )
    if result.active_counts.size:
        print("Active arc count range:", result.active_counts.min(), result.active_counts.max())
    if result.unconverged:
        print("Inexact equilibrium. A tight active tolerance can leave only one tree per origin.")
    if args.deletions:
        print(
            "Mean deletion error and worst inner gap:",
            evaluate(network, demand, result.best.demand, options),
        )
    if args.out:
        np.savez_compressed(
            args.out,
            demand=result.best.demand,
            flow=result.best.flow,
            mask=mask,
            objective=result.objective,
            gaps=result.gaps,
            active_counts=result.active_counts,
            best_step=result.best_step,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--recover", action="store_true", help="fit OD instead of testing derivatives"
    )
    parser.add_argument("--solver", default="paths", choices=("paths", "fw"))
    parser.add_argument("--gradient", default="adjoint", choices=("adjoint", "full"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--mask", choices=("largest", "smallest", "random", "random2"), default="largest"
    )
    parser.add_argument("--links", type=int, default=38)
    parser.add_argument("--deletions", action="store_true")
    parser.add_argument("--out", type=Path)
    config = parser.parse_args()
    network, demand = load_data(config.folder)
    if config.recover:
        experiment(network, demand, config)
    else:
        check(network, demand)
