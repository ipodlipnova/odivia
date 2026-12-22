"""A route share and a flow derivative answer different questions."""

import numpy as np

from odivia import BPR, Network, Sensitivity, solve

# Costs are 1 + f_1 and 2 + 2*f_2. At demand 4 the flows are 3 and 1.
network = Network(2, [0, 0], [1, 1], BPR(1, [1, 2], alpha=1, beta=1))
demand = np.array([[0, 4], [0, 0]], dtype=float)
eq = solve(network, demand, method="paths", tol=1e-13)
response = Sensitivity(eq, eta=0)
direction = np.array([[0, 1], [0, 0]])
print("Equilibrium flows:", eq.flow)
print("Flow fractions:", eq.flow / demand.sum())
print("Marginal link flows:", response.forward(direction))
print("Adjoint for a unit residual on link 0:", response.adjoint([1, 0]))
np.testing.assert_allclose(response.forward(direction), [2 / 3, 1 / 3])
