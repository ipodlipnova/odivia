"""Numerical checks and recovery experiments on an external TNTP data directory."""

import argparse
from pathlib import Path

import numpy as np

from odivia import Margins, Sensitivity, active_edges, read_network, read_od, read_trips
from odivia import recover, solve


def load_data(folder):
    g = read_network(folder / "SiouxFalls_net.tntp")
    csv = folder / "SiouxFalls_od.csv"
    d = read_od(csv, g.n) if csv.exists() else read_trips(folder / "SiouxFalls_trips.tntp", g.n)
    if (g.n, g.m, np.count_nonzero(d), d.sum()) != (24, 76, 528, 360600):
        raise ValueError("unexpected Sioux Falls variant; check trip units and network")
    return g, d


def check(g, d):
    options = dict(method="paths", max_iter=300, tol=1e-14)
    s = Sensitivity(solve(g, d, **options))
    print("Gap, active arcs, positivity margin:", s.equilibrium.gap, s.size, s.positivity_margin())
    print("Zero-demand leaves (one-based):", (s.zero_demand_leaves() + 1).tolist())
    jac = s.jacobian()
    r = np.random.default_rng(42).standard_normal(g.m)
    err = np.max(np.abs(jac.T @ r - s.adjoint(r).ravel()))
    print("Max adjoint discrepancy:", err)
    if err > 1e-7:
        raise ArithmeticError("adjoint check failed")
    print("Direction | step | changed active arcs (+,-) | discrepancy")
    directions = []
    for i, j in [(2, 1), (1, 2), (12, 13), (1, 3), (3, 1), (12, 3)]:
        v = np.zeros_like(d)
        v[i-1, j-1] = 1.0
        directions.append((f"{i}->{j}", v, True))
    for i, k, j, l in ((1, 2, 3, 4), (1, 12, 2, 3)):
        v = np.zeros_like(d)
        v[i-1, j-1] = v[k-1, l-1] = 1
        v[i-1, l-1] = v[k-1, j-1] = -1
        directions.append((f"exchange {i}/{k} to {j}/{l}", v, False))
    for name, v, single in directions:
        analytical = s.forward(v)
        np.testing.assert_allclose(analytical, jac @ v.ravel(), atol=1e-9)
        for factor in (1., 2., .5):
            h = factor * 1e-4 * np.min(d[v != 0])
            if h <= 0:
                raise ValueError("the two-sided step must preserve demand support")
            a, b = [solve(g, d + sign*h*v, **options) for sign in (1, -1)]
            if not (a.converged and b.converged):
                raise ArithmeticError("unresolved finite-difference assignment")
            changed = [int(np.sum(s.active != active_edges(g, e.times))) for e in (a, b)]
            fd = (a.flow - b.flow) / (2*h)
            error = np.linalg.norm(fd - analytical)
            if single:
                if not np.linalg.norm(fd):
                    raise ArithmeticError("zero finite-difference norm")
                error /= np.linalg.norm(fd)
            metric = "relative" if single else "absolute"
            print(f"{name} | {h:.3g} | {changed} | {error:.6e} {metric}")
            if any(changed) or not error < 1e-4:
                raise ArithmeticError("check the active set and inner accuracy")


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def evaluate(g, truth, estimate, options):
    """Mean relative error on the 12 directed deletions from Section 3.3.3."""
    edges = [(8, 16), (11, 12), (13, 12), (14, 15), (16, 8), (17, 19),
             (18, 7), (19, 20), (21, 24), (22, 20), (24, 13), (24, 23)]
    errors, worst = [], 0.0
    for i, j in edges:
        edge, = np.flatnonzero((g.tail == i-1) & (g.head == j-1))
        sub = g.without(edge)
        a, b = [solve(sub, x, **options) for x in (truth, estimate)]
        errors.append(relative(b.flow, a.flow))
        worst = max(worst, a.gap, b.gap)
    return float(np.mean(errors)), worst


def experiment(g, d, args):
    rng = np.random.default_rng(42)
    margins = Margins(d.sum(1), d.sum(0), ~np.eye(g.n, dtype=bool))
    x = margins.project(d + rng.normal(0, 1.6 * d[d > 0].mean(), d.shape))
    fw = args.solver == "fw"
    options = (dict(method="fw", tol=5e-5, max_iter=200) if fw else
               dict(method="paths", tol=1e-14, max_iter=300))
    reference = solve(g, d, **({**options, "max_iter": 1000} if fw else options))
    f = reference.flow
    if not 1 <= args.links <= g.m:
        raise ValueError("invalid number of observed links")
    order = {"largest": np.argsort(-f), "smallest": np.argsort(f),
             "random": np.random.default_rng(1045).permutation(g.m),
             "random2": np.random.default_rng(1046).permutation(g.m)}[args.mask]
    mask = np.zeros(g.m, dtype=bool)
    mask[order[:args.links]] = True
    print("Reference gap:", reference.gap, "Initial relative OD L1:", abs(x-d).sum()/d.sum())
    print("Inner solver:", args.solver, "Mask:", args.mask, int(mask.sum()), "steps:", args.steps)
    result = recover(g, x, np.where(mask, f, np.nan), mask, steps=args.steps,
                     assignment=options, gradient=args.gradient, allow_inexact=fw)
    print("Best step:", result.best_step, "Objective (initial, best):",
          result.objective[0], result.objective.min())
    print("Full-flow error:", relative(result.best.flow, f),
          "Maximum marginal error:", margins.error(result.best.demand))
    print("Missed gap targets:", result.unconverged, "of", len(result.gaps),
          "Max gap:", result.gaps.max())
    if result.active_counts.size:
        print("Active arc count range:", result.active_counts.min(), result.active_counts.max())
    if result.unconverged:
        print("Inexact equilibrium. A tight active tolerance can leave only one tree per origin.")
    if args.deletions:
        print("Mean deletion error and worst inner gap:", evaluate(g, d, result.best.demand, options))
    if args.out:
        np.savez_compressed(args.out, demand=result.best.demand, flow=result.best.flow,
                            mask=mask, objective=result.objective, gaps=result.gaps,
                            active_counts=result.active_counts, best_step=result.best_step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--recover", action="store_true", help="fit OD instead of testing derivatives")
    parser.add_argument("--solver", default="paths", choices=("paths", "fw"))
    parser.add_argument("--gradient", default="adjoint", choices=("adjoint", "full"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--mask", choices=("largest", "smallest", "random", "random2"), default="largest")
    parser.add_argument("--links", type=int, default=38)
    parser.add_argument("--deletions", action="store_true")
    parser.add_argument("--out", type=Path)
    config = parser.parse_args()
    network, demand = load_data(config.folder)
    if config.recover:
        experiment(network, demand, config)
    else:
        check(network, demand)
