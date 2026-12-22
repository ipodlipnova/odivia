# Odivia

**Transport equilibrium, discrete choice and origin–destination inference in Python**

Odivia models how travellers choose destinations, modes, routes and departure times. It also asks what a set of traffic counts can tell us about the trips behind them.

## Authors and origins

**Irina V. Podlipnova** develops and maintains Odivia as an independent research library. The starting point was [pytraffic](https://github.com/zabara-id/pytraffic), created by **Ilya Zabara**. The project draws on its network representation, Beckmann assignment and OD recovery experiments. The upstream history also credits **[Abrackadabrr](https://github.com/Abrackadabrr)** for work on the [Beckmann solver](https://github.com/zabara-id/pytraffic/commit/beb2a004f30ae8721fdbe2cda443dd1793e69da7) and [gradient calculations](https://github.com/zabara-id/pytraffic/commit/1cff0d1443f1a6a7f4fa43e65f2e6bf6c7348c18).

Odivia uses its own Python API and adds a sparse equilibrium sensitivity system, joint choice and assignment models, scheduling and numerical experiments. The [reference revision](https://github.com/zabara-id/pytraffic/tree/ed656322d4117feeec6def32d7e0d17cafa8d048) and its [original MIT notice](LICENSE) identify the software used as the starting point.

[Contributor roles](AUTHORS.md) · [Research and data credits](CREDITS.md) · [Migration from pytraffic](docs/migration.md) · [How to cite Odivia](CITATION.cff)

## Install and check the package

Use Python 3.10 or later. Run the following commands in the directory containing `pyproject.toml`. Installing the package also installs NumPy and SciPy from [requirements.txt](requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m pip check
python examples/junction.py
```

In Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. For editable installation, tests and building a distribution, see [Contributing](CONTRIBUTING.md). The examples run offline once installed, except for the optional Sioux Falls download.

## One junction, two forecasts

Two origins each send 50 trips through one junction. Two destinations each receive 50. Every link carries the same flow under the two demand patterns below. Close the junction exit to C and the forecasts diverge.

| Demand pattern | A → C | A → D | B → C | B → D | Trips on the direct A → C road after closure |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 0 | 50 | 50 | 0 | 0 |
| Second | 50 | 0 | 0 | 50 | 50 |

The [junction example](examples/junction.py) computes the two extremes from link counts and trip totals. A second set of counts after the closure identifies A → C demand as 40 trips under the assumption that demand stayed fixed. The [walkthrough](docs/forecast.md) explains the assumptions behind both calculations.

## What happens to one extra trip?

Two parallel roads have costs $1+f_1$ and $2+2f_2$. With four trips, three take the first road. For a small increase in demand, equal travel times imply $df_1=2df_2$. The first road takes two thirds of the increment.

```python
from odivia import BPR, Network, Sensitivity, solve

roads = Network(2, [0, 0], [1, 1], BPR(1, [1, 2], alpha=1, beta=1))
eq = solve(roads, [[0, 4], [0, 0]], method="paths", tol=1e-13)
response = Sensitivity(eq, eta=0)
print(eq.flow)                               # [3. 1.]
print(response.forward([[0, 1], [0, 0]]))   # [0.66666667 0.33333333]
print(response.adjoint([1, 0])[0, 1])        # 0.6666666666666666
```

For a few OD pairs, use `response.jacobian(pairs=[(0, 1)])`. This allocates one column per requested pair. Calling `jacobian()` with no arguments builds the full dense matrix.

A small assignment gap alone does not guarantee reliable derivatives. If `Sensitivity` reports an incompatible active graph, refine the assignment before taking a derivative. The solver uses one sparse factorization for forward and adjoint calculations. Inspect `eq.gap` and check the active routes under perturbation. See [the mathematical specification](docs/methods.md) for indexing, hypotheses and numerical limitations.

## Methods and experiments

| Question | API | Example |
| --- | --- | --- |
| How do choices respond to costs? | `logsum`, `nested_logsum`, `share_jacobian` | [Four modes](examples/choice.py) |
| How do fixed margins constrain a transport plan? | `distribute`, `solve_entropy` | [Two marginal blocks](examples/entropy.py) |
| Which routes carry the demand? | `solve`, `Sensitivity` | [Parallel roads](examples/equilibrium.py) |
| How do destinations, modes and congestion interact? | `Layer`, `UserType`, `solve_joint` | [Two population layers](examples/joint.py) |
| Which departures fit the available capacities? | `schedule` | [Time-expanded network](examples/schedule.py) |
| Which demands fit partial counts? | `Margins`, `recover` | [Recovery from simulated measurements](examples/inverse.py) |

The experimental API adds [demand bounds](examples/junction.py), a [local forecast](examples/sensors/forecast.py), [sensor selection](examples/sensors/experiment.py) and a [noise study](examples/sensors/noise.py). Its interfaces can change as the research progresses.

## Tests and numerical validation

Run both offline test suites from the repository root.

```bash
python -m unittest discover -v
```

The GitHub Actions workflow in `.github/workflows/tests.yml` builds a source distribution and wheel and runs both suites on Python 3.10 through 3.14.

## Relation to the dissertation

The [method guide](docs/methods.md) covers the transport models. The [entropy solver](docs/entropy.md) implements the precomputed schedule of Algorithm 1. Its iteration counts cannot be compared directly to the adaptive timings in Chapter 3.

The optional Sioux Falls study checks the six directions in Table 3.5 and two exchanges preserving the trip totals. It uses a high-accuracy path solver. The [validation report](docs/validation.md) describes the numerical differences from the dissertation, including the distinction between averaged routing matrices and the equilibrium Jacobian.

```bash
python examples/get_sioux_falls.py
python examples/sioux_falls.py data/SiouxFalls
python examples/sioux_falls.py data/SiouxFalls --recover --steps 4
```

Review the [data provider's terms](https://github.com/bstabler/TransportationNetworks#license) before downloading the Sioux Falls network and trips. The script verifies both files by SHA-256.

## Citation and license

When using Odivia, cite the software version from [CITATION.cff](CITATION.cff), the [research behind the methods](CREDITS.md) and the datasets used. Please credit Ilya Zabara and the pytraffic contributors for the upstream implementation. Odivia is distributed under the [MIT license](LICENSE).

[Architecture and extensions](docs/architecture.md) · [Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)
