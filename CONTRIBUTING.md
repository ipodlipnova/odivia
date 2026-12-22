# Contributing a research method

The [roadmap](ROADMAP.md) tracks release priorities and open research questions.

Start with a small experiment that another researcher can reproduce from a clean checkout. Use the existing `Network`, `BPR`, `Layer` and `UserType` where their semantics fit. Keep methods with changing APIs under `odivia.experimental` and give each example its own data generator or a documented download with checksums.

## Record the scientific claim

Copy these fields into a short document in `docs/` and link it from the README. See the [joint response study](docs/joint-response.md) for a worked example.

| Field | What a reviewer will need |
| --- | --- |
| Source and credit | Contributors, paper or preprint, equation or theorem, implementation provenance, status of unpublished extensions |
| Mathematical model | Variables, objective or equilibrium conditions, units, constraints, regularity and excluded cases |
| Algorithm | Entry point, stopping criterion, absolute or relative gap, computational cost, failure signals |
| Verification | Analytic limit or independently computed reference, tolerances, counterexample outside the assumptions |
| Comparison | Baselines solving the same problem, data provenance, identical observation masks, time and memory at comparable accuracy |
| Reproduction | Command, seeds, environment, expected output and known discrepancies |
| Distribution | Terms for code, data and figures, attribution and permission to redistribute |

## Review checklist

- Expose convergence and feasibility information alongside numerical results. Keep model parameters, numerical stabilization and inverse-problem penalties separately named.
- Test conservation, indexing, alternate routes and missing observations where applicable. For gradients test directional differences, stable support and the adjoint inner product.
- Reserve held-out observations before tuning. Report the runs that missed their tolerance and any discarded results.
- Keep small deterministic tests offline. Put longer runs in `examples/` with a documented protocol. Check that results do not depend on untracked files.
- Keep private data, submission drafts and third-party code without redistribution rights outside the release. Preserve the license and credit of the original project.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m unittest discover -s examples/sensors -v
python examples/sensors/experiment.py
```
