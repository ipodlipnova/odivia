# Moving from the original experiment scripts

Odivia is a separate research implementation with a new API. The original project contains the article, precomputed figures, exploratory regularizers and additional datasets. Those assets stay in the original project.

| Earlier code | New code |
| --- | --- |
| `CSRGraph.from_edges(n, tail, head)` plus `BRP(cap, t0)` | `Network(n, tail, head, BPR(cap, t0))` |
| `fw_beckmann(csr, cost, D)` | `eq = solve(network, D)` followed by `eq.flow`, `eq.gap` and `eq.converged` |
| Averaged all-or-nothing routing matrices | `s = Sensitivity(eq)` and `s.jacobian()` |
| Multiplication of a stored matrix by masked residuals | `s.adjoint(residual)` |
| Adam and IPF in experiment drivers | `recover(network, initial, observed, mask)` |
| Network and CSV readers in examples | `read_network(path)`, `read_od(path, n)` or `read_trips(path, n)` |
| Single-purpose two-zone experiment | `solve_joint` and `examples/joint.py` |

The Python import is now `odivia`. The library can coexist with an installation of `pytraffic`. The two packages have their own network and solver classes.

## Numerical changes

The earlier solver began with zero flow at positive demand. The new Frank–Wolfe implementation starts with a feasible free-flow assignment. Its gap uses current link times for both the current flow cost and the all-or-nothing minimum. The BPR primitive includes free time, capacity scaling and the denominator $b+1$. Disconnected zero-demand pairs contribute zero. A positive trip request to an unreachable destination raises an error.

The sensitivity system applies to the fixed-demand equilibrium. Its output is a local linear map under the assumptions in [methods.md](methods.md). Differentiating a finite sequence of routing decisions, averaging route fractions and differentiating the equilibrium can produce different answers.

## Inputs and outputs

Use a boolean link mask for observations, a boolean OD mask for optional admissibility restrictions and a boolean mode-by-link matrix for the joint model. These arrays describe three different kinds of restrictions. Unobserved link values can be NaN. Use zero trip entries for absent demand. Use infinite costs to forbid choices in a cost table.

The input readers use one-based IDs on disk and zero-based IDs in Python. The network reader accepts TNTP links with all vertices available for through traffic. Only endpoints and BPR cost fields enter the model. A supplied `SiouxFalls_od.csv` takes precedence over `SiouxFalls_trips.tntp` in the benchmark driver.

See [validation.md](validation.md) before comparing scientific results across versions.
