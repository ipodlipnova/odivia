# Sparse block acceleration

[The transport example](../examples/entropy.py) solves a probability transport problem in two ways. It uses Wilson balancing and an independent implementation of Algorithm 1 in Section 2.1 of [the dissertation](../CREDITS.md). Run `python examples/entropy.py` from the repository root.

## Inputs and outputs

Minimize $c^\top x+\gamma\sum_j x_j(\log x_j-1)$ over $x\ge 0$, $Ax=b$. The interface requires a strictly positive feasible probability vector and a certificate $q$ such that $A^\top q=\mathbf 1$ and $q^\top b=1$. These assumptions give unit mass. Remove structural zeros before forming this problem. The blocks partition the dual coordinates, which index rows of $A$.

At $u$, define $s=(A^\top u-c)/\gamma$. The two objective values returned by `solve_entropy` are

$$
\phi_{\mathrm{se}}(u)=\gamma\sum_j e^{s_j}-b^\top u,\qquad
\phi_{\mathrm{lse}}(u)=\gamma\log\sum_j e^{s_j}-b^\top u .
$$

`response` gives the unnormalized exponential vector. `probabilities` gives its normalization. Neither automatically satisfies all constraints at a finite iterate. `residual` is the maximum absolute entry of $A\exp(s)-b$.

## Schedule and implementation

The caller supplies upper bounds `radius` on the distance from `anchor` to a dual minimum and `gap_bound` on the initial sum-exp gap. The code checks the certificate and the witness. It cannot verify the two upper bounds. The default anchor is zero. `epsilon` is an absolute dual target and `delta` is the failure level in the theoretical bound. `schedule_complete` records whether the schedule finished before or at `max_steps`. A completed schedule alone does not measure a realized dual gap.

For block $B$ the code uses $\rho_B^2=\max_j\|A_{B,j}\|^2$ and $\bar H_B=\rho_B^2/\gamma$. For nonnegative block entries it also evaluates (2.12) and takes the smaller upper bound. With $\kappa_B=2\log(2)\bar H_B$ and $\nu_B=2\rho_B^2/\gamma^2$, two fixed alias tables implement the sampling law in (2.28). The step uses the explicit candidate in line 10 of Algorithm 1. Zero blocks with zero target are skipped.

The implementation stores $v$, $w=T(u-v)$ and both sparse projections $A^\top v-c$ and $A^\top w$. At the new time $T'$ the interpolation is $v+w/T'$. Only the selected rows and their incident columns need updating. The final objective and feasibility checks use full products. The tests compare the lazy state against seven full-vector updates with prescribed block indices.

## A case with known bounds

The transport plan is $(0.3,0.2,0.1,0.4)$ in row-major order. With $\gamma=1$, the example sets $c=A^\top u^\star-\log x^\star$. The known optimum provides a radius below 0.16 and an initial gap below 0.1. The input witness is the product of the two margins. The algorithm receives no optimal plan. With seed 42, target $10^{-4}$ and failure level 0.1 the example uses 206 block updates. Its measured balance residual is about $4.1\times10^{-11}$.

The adaptive variant, timing harness and other solvers compared in Section 3.3.2 are outside this implementation.
