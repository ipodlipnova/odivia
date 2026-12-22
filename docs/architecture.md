# Extending Odivia

## Where a change belongs

| Change | Entry point | What to keep fixed |
| --- | --- | --- |
| Link delay or its derivative | [`network.LinkCost`](../src/odivia/network.py) | One value per directed link, in input order |
| Fixed-demand assignment | [`assignment.solve`](../src/odivia/assignment.py) | Feasible flows and a reported relative gap |
| Destination or mode choice | [`choice`](../src/odivia/choice.py) and [`hierarchy`](../src/odivia/hierarchy.py) | Feasible OD support and the same step for trips and link flows |
| Marginal constraints | [`balance.Margins`](../src/odivia/balance.py) | Row sums, column sums and forbidden cells |
| Departure and arrival times | [`dynamic.schedule`](../src/odivia/dynamic.py) | Entry capacities per slot shared by origins |
| Local response to demand | [`sensitivity.Sensitivity`](../src/odivia/sensitivity.py) | Active links, conservation and the adjoint identity |
| Count fitting | [`recovery.recover`](../src/odivia/recovery.py) | Observation mask, initial margins and gap history |
| Sparse block descent | [`entropy.solve_entropy`](../src/odivia/entropy.py) | The certificate, feasible witness and stopping schedule |

The main API is exported by [`odivia`](../src/odivia/__init__.py). The core has no dependency on [`odivia.experimental`](../src/odivia/experimental/__init__.py). OD bounds, joint responses and sensor selection live there while their interfaces evolve. Keep network downloads, random seeds for studies and benchmark thresholds in `examples/`.

## Implement a link cost

Pass a cost object as the last argument to `Network`. The [affine example in the tests](../tests/test_extensions.py) implements the protocol without inheriting from `BPR`. For a link with time $t(f)=a+bf$, $a>0$, $b\geq0$, implement the following operations elementwise.

| Operation | Affine example |
| --- | --- |
| `broadcast(m)` | Expand all parameters to length `m`, including positive `free_time` and `capacity` |
| `subset(keep)` | Select the same links in every parameter array and retain the cost law |
| `cost(flow)` | $a+bf$ |
| `gradient(flow)` | $b$ |
| `integral(flow)` | $af+bf^2/2$ |

Static assignment assumes positive, separable, nondecreasing times. The sensitivity system uses the derivative with respect to flow. A cost that couples different links would require a different curvature operator.

Two optional methods have narrower meanings.

- `parallel_key(edge)` lets the joint solver split flow in proportion to capacities. Use equal keys only when the time functions agree at every equal flow-to-capacity ratio. The solver also checks endpoints and mode eligibility. Omit the method to let assignment resolve the split.
- `capacity_derivative(flow)` gives the partial derivative of travel time at fixed flow. The experimental `JointResponse` needs it to return a capacity gradient. For an affine law whose coefficients are independent of capacity, this vector is zero.

## Reuse the active graph

[`OriginFlows.from_times`](../src/odivia/_active.py) builds one column per active `(origin, edge)` in row-major order. For origin flows $x$, the aggregation matrix $S$ gives link loads $Sx$. The conservation matrix $C$ gives outflow minus inflow by origin and node.

`Sensitivity` removes redundant origin rows and keeps reachable destinations. Its right-hand side for a demand perturbation has sign $-\Delta D$. The [bounds LP](../src/odivia/experimental/bounds.py) keeps **all** off-diagonal rows. For an unreachable pair the equation $0+D_{ij}=0$ rules out spurious demand. Applying the same row filter to both problems would lose that constraint.

## Numerical conventions

- `solve(tol=...)` controls the relative assignment gap. `solve_joint(tol=...)` controls an absolute potential gap. Their values have different units.
- `atol` in the active graph is an absolute cost tolerance. `eta` shifts the origin-flow curvature. The recovery penalty `gamma` weights entropy in the OD objective. Changing one of these quantities changes a different part of the calculation.
- IPF compares the largest marginal error with a tolerance in trips. The destination price solver works with shares of total trips.
- Each recovery run creates fresh optimizer moments. Each sensitivity object owns a factorization for one equilibrium. Rebuild it after changing the network, demand or cost law.

For numerical experiments see [validation](validation.md). For installation and checks see [contributing](../CONTRIBUTING.md).
