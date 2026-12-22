# Can two road counters separate two changes?

This study uses `odivia.experimental`. The question is whether a change in transit waiting time can be distinguished from a change in road capacity when destinations, modes and congestion adjust together. The example uses simulated, continuous flows.

## Run the study

After installing the project in an isolated environment, run these commands from the repository root.

```bash
python examples/sensors/experiment.py
python examples/sensors/noise.py
python -m unittest discover -s examples/sensors -v
```

The [scenario](../examples/sensors/scenario.py) has 200 trips, two population layers, two origins A and B, a junction and two destinations C and D. One car link is congestible, from the junction to C. Each OD pair also has a direct transit service. Workers and students have different access costs and entropy scales. The time of service A–C includes waiting. All trips are in the same model period. The link IDs are 0–3 for roads and 4–7 for transit.

### Apply the method to a scenario

Pass the same network, layers, attractions and Boolean link masks as in [solve_joint](methods.md#choice-and-loading). For a runnable version using the bundled city, start Python in `examples/sensors` after installing the package.

```python
import numpy as np
from scenario import city
from odivia.experimental import sensor_scores

case = city()
response = case.linearize()
q = response.base
edge = np.eye(case.network.m)
wait = response.forward(time=edge[4])
capacity = response.forward(capacity=edge[2])
print(q.gap, wait.demand[0, 3], wait.mode_trips[:, 0, 3])

J = np.column_stack([wait.flow, capacity.flow])
scores = sensor_scores(J, installed=[2], candidates=[0, 1, 3],
                       noise_sd=1.0, scales=[1.0, 5.5])
print(scores)
print(response.adjoint(edge[2])["gamma"])
```

`JointScenario.solve()` returns the ordinary joint equilibrium. `linearize()` solves once and factors the local system. `JointResponse(case, eq)` can reuse an existing converged solution of the **same unchanged scenario**. Reuse requires the same `Network` instance. The result stores a snapshot of the population inputs, mode masks, attractions and equilibrium times. A mismatch raises `ValueError`. Keep custom link cost parameters fixed between solving and linearization, including parameters that change only slopes. Re-solve after any edit.

## Method and limits

The potential is the [joint model](methods.md#choice-and-loading) with separable BPR link costs. The derivative below is an experimental extension. The [fixed-demand sensitivity](methods.md#equilibrium-sensitivity) in Section 2.2.3 of the dissertation takes a different input, a perturbation of an exogenous OD matrix.

Let $x_a$ denote a positive trip volume with $a=(r,t,i,j)$ indexing layer, type, origin and destination. Each such cell must have one strictly cheapest mode and route **within the type**. Let $A$ map cells to link loads $f=Ax$. Let $B$ encode layer-specific productions and common arrivals, omitting one redundant equality per connected component of the bipartite support. With fixed support, fixed routes and fixed margins, the linearized stationarity and balance equations are

$$
\begin{bmatrix}Q & B^\top\\B & 0\end{bmatrix}
\begin{bmatrix}\delta x\\ \delta\lambda\end{bmatrix}
= -\begin{bmatrix}
 A^\top(\delta u + v\odot\delta c)+\delta\xi+L\delta\gamma\\0
\end{bmatrix},
\qquad \delta f=A\delta x,
$$

$$
Q=\operatorname{diag}(\gamma_{r(a)}/x_a)
+A^\top\operatorname{diag}(t'_e(f_e))A,\qquad
v_e=-t'_e(f_e)f_e/c_e,\quad L_{ar}=\mathbf 1_{r=r(a)}\log x_a.
$$

| Direction in `forward` | Units and meaning |
| --- | --- |
| `time` | Additive link cost in minutes at fixed flow. For a change to BPR free time multiply by $1+\alpha_e(f_e/c_e)^{\beta_e}$ first. This factor is one on the transit links in this example. |
| `capacity` | Absolute capacity change per period, one entry per link. |
| `access` | Additive cost in the order of `response.cells`. |
| `gamma` | Entropy scale per layer, in cost units. This parameter governs choice. The regularizer of the inverse OD objective has a separate role. |

`forward` returns signed changes to layer and type volumes, aggregate OD demand, trips by mode and link flow. `adjoint(r)` computes the gradients of a scalar objective with link gradient $r$ using the transpose of the same sparse system. No dense link-by-cell Jacobian is needed.

For the supplied base case, a unit increase in A–C waiting time has a local car derivative of +2.51034 and a transit derivative of −5.35429 trips per minute. Total A–C demand changes by −2.84396 trips per minute. The balances redistribute the difference to other OD cells. Central differences with steps 0.01 minute and 0.01 capacity unit gave relative flow derivative errors of $6.0\cdot10^{-7}$ and $5.5\cdot10^{-6}$ on the development machine. Tests also cover both entropy scales, access cost, conservation, transpose consistency and rejected ties.

An unconverged base, ambiguous shortest route or mode, inconsistent totals, or a route loading that fails to reproduce the base flow causes an exception. Positive support and a stable branch remain assumptions. Check cells and routes again for finite perturbations. Network edits, switches, multiple active routes within a type and changing margins require separate analysis. Explicit sparse factorization and all-pairs shortest paths limit scale.

## Three distinct experiments

1. **Distinguish two fixed alternatives.** Solve separately for 15 extra seconds of A–C waiting and a capacity increase chosen by scalar root finding. A 2.824966% increase on junction–C gives the same reading of 42.301204 there. The second readings differ by 0.707293 on A–junction, 0.702539 on B–junction and 0.004754 on junction–D. A gives the largest separation for these two alternatives.
2. **Estimate two continuous parameters.** The first sensor is fixed on junction–C. For each additional location, `sensor_scores` computes the smallest singular value of the selected rows of $\operatorname{diag}(1/\sigma)J\operatorname{diag}(s)$. Here $s$ is one minute and 5.5 capacity units (10% of baseline) and the standard deviations are equal to one for scoring. The best worst-direction score is 1.830660 at B, followed by 1.199077 at A and 0.016113 at D. The choice depends on units, noise and the goal. With both changes present (+15 seconds and +2% capacity), Newton iteration from the baseline recovers them to rounding using only two exact counts. The largest error on six other links is below $10^{-6}$ trips.
3. **Repeat with noisy counts.** The two highest-scoring designs use the same 50 pairs of independent Gaussian errors with standard deviation 0.1 trips and seed 2026. Each run solves the nonlinear model again. The table shows sample means of absolute parameter errors and the root mean squared Euclidean error in the scaled parameters.

| Second sensor | Waiting MAE, s | Capacity MAE, percentage points | Scaled RMSE | Failed fits |
| --- | ---: | ---: | ---: | ---: |
| B–junction | 1.964 | 0.381 | 0.0667 | 0/50 |
| A–junction | 1.882 | 0.626 | 0.0868 | 0/50 |

The error level is illustrative. The observations and estimates share the same model. The six remaining links include four transit services. These checks show internal consistency only. A deployment study needs independent observations, a realistic noise model, alternative demand assumptions and explicit treatment of route switches. A zero score indicates local rank deficiency at the selected numerical tolerance. A positive score cannot establish global identifiability.
