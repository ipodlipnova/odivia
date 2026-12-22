# Release notes

## Unreleased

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
