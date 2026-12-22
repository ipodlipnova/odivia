# Mathematical specification

The section and proposition numbers refer to [I. V. Podlipnova's dissertation](https://mipt.ru/institute/departments/dissertatio/soiskateli/fm/podlipnova-irina-vyacheslavovna). Models share one directed multigraph and zero-based edge IDs. The input order is preserved. Use parallel links for independent resources and one link for shared congestion.

## Choice and loading

`logsum(cost, alpha, beta, level)` acts on the last dimension of `cost`. With positive sensitivity $\alpha$, utility constants $\beta$ and normalization $\bar\beta$, it returns

$$
C = \frac{\bar\beta - \log\sum_k\exp(\beta_k-\alpha c_k)}{\alpha},
\qquad p_k = \partial C/\partial c_k.
$$

A cost of $+\infty$ makes an option unavailable. When every option is unavailable the cost is infinite and all shares vanish. A level of at least $\log\sum_k e^{\beta_k}$ ensures a nonnegative logsum on nonnegative costs.

`distribute` balances a fixed cost matrix to specified row and column sums. For unit margins, raising just the upper left entry from zero to two gives $D_{11}=D_{22}=1/(1+e)$ at $\gamma=1$.

```python
from odivia import distribute, logsum

generalized, shares = logsum([[10, 30], [10, 40]], alpha=0.1)
trips = distribute([[2, 0], [0, 0]], [1, 1], [1, 1], gamma=1)
```

`solve_joint` implements the convex potential of Theorem 1.6 for separable BPR links. Productions are fixed per layer and origin. Attractions are shared across layers. Each user type has a set of modes and an optional access cost. Use `np.inf` to remove type-specific OD options. Each mode has a link mask. A single trip uses one mode and a path in that mode's network. Self trips are excluded.

$$
\min_{d,x} \quad \sum_e\int_0^{f_e(x)}t_e(s)\,ds
 + \sum_{r,t,i,j}\left(\xi^t_{ij}d^{rt}_{ij}
 +\gamma_r d^{rt}_{ij}(\log d^{rt}_{ij}-1)\right).
$$

The row and column potential terms of the dissertation are constant under the hard balances and are omitted. Cost units and capacities must correspond to the same observation period. The solver works in the supplied trip units.

1. Linearize the congestion integral at the current aggregate flow. For each type take the minimum over allowed modes and shortest paths. Entropy is on type-specific OD volumes. Tied routes inside a type can split through successive iterations. Identical parallel resources with the same eligibility split in proportion to capacity.
2. Aggregate type costs at scale $\gamma_r$ by logsum and compute conditional logit shares. Stack each $(r,i)$ as one production row. For destination prices $u$, assign the row by the softmax of $(u_j-C_{rij})/\gamma_r$. Minimize the smooth price dual with L-BFGS and refine its balance residual by least squares if needed. The price is common to the layers even when their scales differ.
3. Load those trips to form a feasible candidate $(y,g)$. If $R$ denotes the entropy and fixed terms, the exact partial-linearization gap is $R(d)-R(y)+t(f)^\top(f-g)$. Convexity bounds the primal suboptimality by this gap when the oracle is exact. The reported gap uses a numerical oracle and an absolute tolerance. The solver minimizes the full potential on the segment to the candidate.

`JointEquilibrium.trips[r][t,i,j]` is the type volume. `mode_trips[k,i,j]` and `mode_flows[k,e]` retain the aggregate volumes by vehicle. A path decomposition can be nonunique. When costs are nearly tied, inspect the gap and the potential history before reporting the result.

## Choice derivatives and nests

For multinomial logit, `share_jacobian(p, alpha)` returns the matrix with entries $-\alpha p_i(\delta_{ij}-p_j)$. Use the final two axes for the response and cost indices. The input must be a probability vector. For `nested_logsum` give one zero-based nest ID per option and one scale in $(0,1]$ per nest. With a unit-scale root, the nest utility is the scale times the log-sum-exp of the utilities divided by that scale. The unconditional share is the nest probability times the conditional share. Setting all scales to one recovers flat logit. The multinomial derivative formula requires a flat choice set.

The [accelerated entropy solver](entropy.md) handles general equality constraints on a probability vector. The Wilson solver accepts unnormalized margins and supports distinct row temperatures.

## Fixed-demand assignment

`solve` uses a nonnegative OD matrix with zero diagonal. Each vertex may be a zone. The BPR function and its primitive are

$$
t_e(f)=t_e^0(1+a_e(f/c_e)^{b_e}),\qquad
\Phi_e(f)=t_e^0 f(1+a_e(f/c_e)^{b_e}/(b_e+1)).
$$

The library requires positive capacities and free times, $a_e\ge0$, $b_e\ge1$. With $a_e=0$ a link has constant cost. Uniqueness of flows then requires separate justification.

- `method="fw"` starts with free-flow assignment. For $q=1,2,\ldots$ it takes the step $2/(q+2)$ toward an all-or-nothing loading. The relative gap uses the same cost field for the current flow and the shortest paths.
- `method="paths"` is an additional high-accuracy option for modest networks. It adds shortest routes and shifts mass between expensive and cheap routes of a pair by scalar line search. The solver maintains feasible OD volumes during these exchanges.

Both stop at the specified relative gap or the iteration limit. A small global gap can coexist with incorrect classification of a local tie.

## Equilibrium sensitivity

For origin $i$, `active_edges` selects every finite arc $(u,v)$ such that $|\pi_i(u)+t_{uv}-\pi_i(v)|\le\mathrm{atol}$. The tolerance is absolute in travel-cost units. The sparse matrix $S$ sums active origin flows by physical edge. $C$ takes outflow minus inflow by origin, omitting the origin's own row and unreachable vertices. $B$ maps $\Delta D$ to the retained values $-\Delta D_{iv}$.

With $H=\mathrm{diag}(t'_e(f_e))$, the method in Section 2.2.3 solves

$$
K_\eta \begin{bmatrix}z\\\lambda\end{bmatrix}
=\begin{bmatrix}0\\B\,\mathrm{vec}(\Delta D)\end{bmatrix},\qquad
K_\eta=\begin{bmatrix}S^\top H S+\eta I & C^\top\\C&0\end{bmatrix},\qquad
\Delta f = Sz.
$$

`Sensitivity` factors this sparse matrix once using SuperLU. `forward` accepts one OD direction. `jacobian` solves in batches, with column `i*n+j`. Diagonal and unreachable columns are structural zeros. A nonzero perturbation of an unreachable pair is rejected. For link residual $r$, `adjoint` solves $K_\eta^\top(p,q)=(S^\top r,0)$ and returns the OD reshape of $B^\top q$. Thus the sign on the retained dual variables is negative.

Before factorization, `Sensitivity` checks two necessary conditions. Every link with flow above roundoff must be active for at least one origin with trips. The total excess cost must be at most `atol` times the sum of link flows, up to roundoff. The latter follows by summing the shortest-path slacks weighted by origin flows. A failure raises `ValueError` by default. Refine the solve, for example with `method="paths", tol=1e-13` on small networks. Passing `allow_inexact=True` permits the calculation with a warning when a support check fails.

`jacobian(pairs=[(i, j), (k, l)])` returns two columns in that order. Repeated pairs are allowed. The output for $p$ requested pairs is $m$ by $p$. Without `pairs` the dense output is $m$ by $n^2$, even with a small batch size.

The conditions of Proposition 2.15 include differentiability and strict increase of link costs, existence of the directional derivative, a stable active subgraph and positive origin flow on each active arc. Zero base flow may require one-sided constraints. The equality system alone cannot decide which directions remain feasible. `positivity_margin()` checks whether the aggregate flow admits an origin decomposition with a positive lower bound on every active arc. It solves an extra linear program. An infeasible LP can indicate an inaccurate equilibrium. This diagnostic cannot certify active-set stability.

A positive `eta` resolves nonuniqueness in the disaggregated variables and perturbs the result. Its default $10^{-10}$ is a numerical choice in this implementation. Check the effect of scaling and repeat near-sensitive calculations with other values. Use zero only if the unregularized saddle matrix is nonsingular.

## Recovery

By default `recover` uses `method="paths"` with `tol=1e-14` and `max_iter=300`. Partial settings such as `assignment={"max_iter": 500}` only replace the specified fields. Use `assignment={"method": "fw"}` to select the Frank–Wolfe defaults, then override the tolerance or budget as needed.

`recover` infers the marginals from the supplied initial matrix. The admissible cells combine reachability, a zero diagonal and an optional support mask. `Margins` checks feasibility by a transportation LP. It removes forced zeros using strongly connected components of the residual graph. Free entries are clipped before iterative proportional fitting (IPF), which stops at an absolute margin tolerance.

The data loss uses only observed counts. With a binary sensor mask $M$, define $r=M\odot(f-\widehat f)$.

$$
J(D)=\tfrac12\|r\|_2^2+\gamma\sum_{ij}D_{ij}(\log D_{ij}-1),
\qquad \widehat{\nabla J}=\mathrm{unvec}(\widehat G^\top r)+\gamma\log D.
$$

Take the logarithm only on the free support. Each outer iteration applies bias-corrected Adam with $(0.9,0.999)$, denominator offset $10^{-8}$ and step $\alpha_0/\sqrt{1+\delta k}$ at zero-based step $k$. IPF restores the margins. The minimum objective over all evaluated steps, including initialization, selects the returned matrix. The procedure is heuristic.

The inverse problem estimates **aggregate OD demand under fixed-demand Beckmann assignment**. It does not differentiate the entire hierarchical optimizer or identify separate layer matrices. For the end-to-end example the types share identical routing opportunities. With type restrictions, mode-specific networks or endogenous destinations, the aggregate assignment map can differ.

## Departure-time allocation

`schedule` implements the link-flow LP in Section 1.3.6. Travel times are rounded upward to grid steps. Waiting at a vertex costs one step. The LP chooses departure times and routes with shared link-entry capacities. Artificial destination arcs charge asymmetric early and late arrival penalties. Prices are negative derivatives of optimal cost with respect to capacity where differentiable. They can be nonunique at kinks. The LP models fixed timetable allocation and leaves physical queue propagation and spillback outside its scope.

## Computational scope

The code targets research and small to medium experiments. All-pairs distances and the OD matrix take quadratic space in the vertex count. The explicit Jacobian needs $mn^2$ entries. The adjoint avoids that matrix, but retains the sparse factorization and its fill-in. The time-expanded LP grows with both the horizon and the number of origins. The path solver and the LP diagnostics prioritize verification on small instances.
