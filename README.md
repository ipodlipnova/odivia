# Odivia

**Transport equilibrium, discrete choice and origin–destination inference in Python**

Odivia models how travellers choose destinations, modes, routes and departure times. It also asks what a set of traffic counts can tell us about the trips behind them.

Irina V. Podlipnova maintains this research library. It builds on [pytraffic by Ilya Zabara and contributors](https://github.com/zabara-id/pytraffic). The original [MIT notice](LICENSE) is preserved. See [credits and research sources](CREDITS.md) and [changes from pytraffic](docs/migration.md).

## One junction, two forecasts

Two origins each send 50 trips through one junction. Two destinations each receive 50. Every link carries the same flow under the two demand patterns below. Close the junction exit to C and the forecasts diverge.

| Demand pattern | A → C | A → D | B → C | B → D | Trips on the direct A → C road after closure |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 0 | 50 | 50 | 0 | 0 |
| Second | 50 | 0 | 0 | 50 | 50 |

The [junction example](examples/junction.py) computes the two extremes from link counts and trip totals. A second set of counts after the closure identifies A → C demand as 40 trips under the assumption that demand stayed fixed. The [walkthrough](docs/forecast.md) explains the assumptions behind both calculations.

## Install from a source checkout

Use Python 3.10 or later. The runtime dependencies are NumPy and SciPy. Run these commands from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/junction.py
python -m unittest discover -s tests -v
python -m unittest discover -s examples/sensors -v
```

For an installation from a wheel, pass the path to the `.whl` file to `python -m pip install`. The examples, tests and documentation are included in the source distribution. They run offline after installation, except for the optional data download.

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

The solver uses one sparse factorization for forward and adjoint calculations. Inspect `eq.gap` and check the active routes under perturbation. See [the mathematical specification](docs/methods.md) for indexing, hypotheses and numerical limitations.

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

## Relation to the dissertation

The [method guide](docs/methods.md) covers the transport models. The [entropy solver](docs/entropy.md) implements the precomputed schedule of Algorithm 1. Its iteration counts cannot be compared directly to the adaptive timings in Chapter 3.

The optional Sioux Falls study checks the six directions in Table 3.5 and two exchanges preserving the trip totals. It uses a high-accuracy path solver. The [validation report](docs/validation.md) describes the numerical differences from the dissertation, including the distinction between averaged routing matrices and the equilibrium Jacobian.

```bash
python examples/get_sioux_falls.py
python examples/sioux_falls.py data/SiouxFalls
python examples/sioux_falls.py data/SiouxFalls --recover --steps 4
```

Review the [data provider's terms](https://github.com/bstabler/TransportationNetworks#license) before downloading the Sioux Falls network and trips. The script verifies both files by SHA-256.

[Release notes](CHANGELOG.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)
