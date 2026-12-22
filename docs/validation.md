# Numerical validation

The results below are new runs with this package. The reference for the protocol is [I. V. Podlipnova's dissertation](https://mipt.ru/institute/departments/dissertatio/soiskateli/fm/podlipnova-irina-vyacheslavovna), Sections 2.2 and 3.3.3. Environment for these runs — Python 3.14.5, NumPy 2.5.0 and SciPy 1.18.1. Results near ties can vary across platforms.

## Analytic cases

Run `python -m unittest discover -s tests -v` and the examples from the project root.

- **Parallel links.** At demand 4 the two flows are 3 and 1. Their marginal responses are $2/3$ and $1/3$. The fraction of trips on each link differs from its marginal response. At demand 1 the derivative of the first flow changes from 1 to $2/3$. The positivity diagnostic is zero at that switch.
- **Joint equilibrium.** The two-origin, two-destination example in `examples/joint.py` gives congested car volume 0.476204644. Two parallel links split it equally. A second experiment changes the layer scales and mode eligibility.
- **Aggregate recovery.** In `examples/inverse.py` simulated diagonal-block trips are 60.13317 and off-diagonal entries are 39.86683. Starting at 50 per cell, the selected matrix has entries 60.13561 and 39.86439. This simple case has one free scalar after balancing.
- **Capacity prices.** With 1.5 trips and two departure slots, increasing the last slot capacity by 0.01 reduces the objective by 0.005. Its multiplier is 0.5.

## Sioux Falls derivatives

```bash
python examples/get_sioux_falls.py
python examples/sioux_falls.py data/SiouxFalls
```

Data source — Transportation Networks for Research Core Team, [Sioux Falls network and trips](https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls), accessed December 12, 2026. The input has 24 nodes, 76 directed edges, 528 positive OD entries and 360,600 trips. The public TNTP trip matrix matched the original local CSV cell by cell. Node numbers below start at one.

As in Table 3.5, perturb one OD entry at a time by $h=10^{-4}D_{ij}$. This tests individual columns of the assignment derivative. A feasible direction in the outer optimization must separately preserve the margins. The table uses the relative Euclidean discrepancy between the computed column and central differences, normalized by the norm of the latter. The additional path solver used a relative gap tolerance of $10^{-14}$, at most 300 sweeps, an active tolerance of $10^{-7}$ and $\eta=10^{-10}$ in the sensitivity system.

| OD | Step | Changed active arcs, plus / minus | Relative discrepancy |
| --- | ---: | ---: | ---: |
| 2 → 1 | 0.01 | 0 / 0 | 2.396e-6 |
| 1 → 2 | 0.01 | 0 / 0 | 1.315e-6 |
| 12 → 13 | 0.13 | 0 / 0 | 7.378e-8 |
| 1 → 3 | 0.01 | 0 / 0 | 1.435e-7 |
| 3 → 1 | 0.01 | 0 / 0 | 2.027e-6 |
| 12 → 3 | 0.02 | 0 / 0 | 1.103e-6 |

These six numbers are a new numerical check. They differ from the six errors printed in Table 3.5. The benchmark repeats each direction at half and double the stated step, and adds two 2 × 2 exchanges preserving all row and column sums. For exchanges the denominator can vanish, so the script checks absolute Euclidean errors. The largest error across the 18 single-entry comparisons was about 2.87e-6 (relative), and across the six exchanges about 2.80e-6 (absolute). The script requires unchanged active graphs and errors below 1e-4.

The base relative gap was $6.47\cdot10^{-15}$. The 656 active origin–edge variables and 552 balance equations produced a 1208 × 1208 matrix with 9180 nonzeros. For a seeded residual the largest absolute difference between the adjoint and the full Jacobian transpose product was $3.44\cdot10^{-15}$.

**Regularity caveat.** The maximum common positive flow on all active origin arcs was zero. In particular, destination 21 is a leaf of the shortest-path graph from origin 2 and $D_{2,21}=0$. Its active incoming arc 20 → 21 must carry zero flow from that origin. There are eight such origin–leaf pairs. Strict positivity in Proposition 2.15 fails for this full graph. The six successful tests provide directional evidence only. They do not establish that the equality system gives a derivative in all directions at this demand.

## Recovery under two computational budgets

```bash
python examples/sioux_falls.py data/SiouxFalls --recover --solver fw --steps 5000 --deletions
python examples/sioux_falls.py data/SiouxFalls --recover --solver paths --steps 30 --deletions
```

Both runs use 38 links with the largest reference volumes, noiseless observations and the adjoint. Initial demand is perturbed using seed 42, standard deviation 1.6 times the positive-entry mean, then balanced to the true margins. Initial relative OD error is 66.34%. Each run computes its own reference and observation ranking. The deletion metric averages the relative Euclidean flow errors after the 12 directed link deletions listed in Section 3.3.3. It is evaluated at the selected estimate. No holdout metric enters selection.

| Diagnostic | Frank–Wolfe, 200 inner steps | Path solver, up to 300 sweeps |
| --- | ---: | ---: |
| Outer updates | 5,000 | 30 |
| Inner relative gap target | 5e-5 | 1e-14 |
| Inner solves missing target, including step 0 | 5,001 / 5,001 | 0 / 31 |
| Largest inner gap | 1.941e-3 | 9.998e-15 |
| Active origin arcs during updates | 552 | 642–665 |
| Selected step | 4,982 | 30 |
| Initial objective | 58,034,677 | 54,443,401 |
| Selected objective | 16,297,257 | 32,437,943 |
| Maximum absolute margin residual | 5.78e-8 | 1.74e-9 |
| Full-network relative error | 7.794% | 9.348% |
| Mean deletion error | 8.988% | 9.848% |
| Worst gap across deletion evaluations | 1.284e-3 | 9.857e-15 |

These budgets, references and stopping criteria differ. The table cannot rank the algorithms. In the first run even the 1,000-step reference missed its target (gap 1.52e-4). The tight active tolerance retained only one incoming arc per reachable non-origin vertex, masking alternative routes. The example deliberately uses `allow_inexact=True` in this mode to expose the effect of the budget. The library rejects such results by default.

The dissertation's 38-largest-flow row reports 5.271% and 6.891%. **This implementation did not reproduce those two values.** The package changes feasibility initialization, gap evaluation and gradient construction relative to the archived scripts. The new path-based check uses a different inner solver. The original dissertation does not specify the exact numerical active tolerance and regularization used here. A separate replication with the archived routing average and ordered accumulation reproduced all 11 printed recovery rows in Tables 3.6–3.8. Those runs use a different gradient calculation from this package. The archived results are excluded from the distribution.

For other masks use `--mask random`, `--mask random2` or `--mask smallest` with `--links N`. The nested random sequence uses seed 1045. The independent random selection uses seed 1046. Add `--gradient full` for the explicit Jacobian or `--out run.npz` to save the selected OD matrix, flows, mask, objective history, gap trace, active counts and selected step.
