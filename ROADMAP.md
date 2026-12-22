# Research roadmap

Odivia studies how much confidence a transport forecast warrants when observations are incomplete. Irina V. Podlipnova maintains this project, which builds on [Ilya Zabara’s pytraffic](CREDITS.md).

## 0.3 · Baseline

[Choice, equilibrium and estimation](docs/methods.md) share a network representation. The [two forecast examples](docs/forecast.md) illustrate ambiguity in demand recovery and errors in local extrapolation. Experimental methods use `odivia.experimental`.

## Next experiments

1. **Repeat network changes.** Compare warm and cold starts at equal accuracy after closing a link. Measure route transfer time, failed solves and feasibility. Repeat on a second network.
2. **Route changes.** Check one-sided derivatives near an active-set switch. Identify cases where a linear forecast should be withheld.
3. **Demand uncertainty.** Extend the full-count bounds to measurement error and partial observation. Report which constraints narrow the range of a forecast.
4. **Sensor placement.** Compare sensitivity-based placement with high-flow and random selection at equal budgets. Reserve independent observations before tuning.

Each study should record data provenance, numerical assumptions and failure cases. See [Contributing](CONTRIBUTING.md).
