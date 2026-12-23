# Release notes

## 0.3.2 · Joint equilibrium example

- Check car demand in `examples/joint.py` against an independent scalar solution using a tolerance derived from the potential gap. The example also checks convergence and the equal flow split between identical roads.
- Document the reference calculation and the volume tolerance in [Numerical validation](docs/validation.md). The solver and its default settings are unchanged.

## 0.3.1 · Numerical safeguards

- Check that loaded links and the total excess travel cost are compatible with the active graph before computing sensitivities. Inexact calculations require an explicit opt-in when a check fails.
- Compute selected columns with `Sensitivity.jacobian(pairs=...)`. Validate slopes from custom link costs, including integer-valued derivatives.
- Normalize logit shares before restoring the common cost offset. Check type volumes and the final joint balances. Reject reuse of an equilibrium from a different scenario in `JointResponse`.
- Keep the path solver when overriding only part of the assignment settings in `recover`. Validate demand and predecessor edges in `Network.load`.
- Treat a duration one floating-point step above an integer as a grid boundary when scheduling trips.
- Run the full suite with `python -m unittest discover`. Test minimum dependencies on Python 3.10 with NumPy 1.24.0 and SciPy 1.11.1.

### Architecture and tooling

- Support separable cost laws through the LinkCost protocol, including link removal and optional derivatives with respect to capacity.
- Share shortest-path and conservation operators between sensitivity analysis and OD bounds. Keep the two formulations’ different row selections.
- Separate network loading, price balancing, time-grid construction and the recovery update. Reject boolean link, zone, sensor and mode indices where integer IDs are required.
- Add an affine-cost example in the tests and automate linting and formatting checks with Ruff.

## 0.3.0 · First standalone release

The version follows the local 0.2 and 0.3 development builds. This is the first release under the Odivia name. Use `import odivia`. [Migration from pytraffic](docs/migration.md) and [acknowledgements](CREDITS.md) describe the starting point and the differences.

### Included

- Multinomial and two-level nested logit, choice derivatives and balanced trip distribution.
- A joint potential model for several populations, mode availability and congestible links.
- Beckmann assignment with feasible Frank–Wolfe initialization and a path solver for numerical checks.
- Sparse forward, adjoint and full-Jacobian calculations for a fixed active graph.
- OD recovery with partial link counts, entropy regularization, Adam and iterative proportional fitting.
- A time-expanded linear program with shared entry capacities and arrival penalties.
- Accelerated block updates on the sum-exp dual, with sparse projections and two fixed alias tables.
- Experimental OD bounds, joint responses and sensor selection. These extensions have narrower assumptions and may change independently of the main API.

### Numerical scope

The package implements the mathematical methods with new numerical choices. The [validation notes](docs/validation.md) distinguish the six derivative checks from the historical errors of Table 3.5. Comparisons with archived route averages belong to a separate replication project. The sparse block algorithm uses bounds specified before sampling. The adaptive runtime study is outside this distribution.

### Tests

Run both test commands in the [README](README.md). The optional real-network study needs external inputs. The offline examples and tests use synthetic data.
