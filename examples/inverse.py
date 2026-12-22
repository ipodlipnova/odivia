"""Use the two-layer forward model to generate a masked inverse problem."""

import numpy as np

from odivia import BPR, Layer, Network, UserType, recover, solve_joint

network = Network(4, [0, 0, 1, 1], [2, 3, 2, 3], BPR(70, [1, 2, 2, 1]))
# All users can use the same resources, so the aggregate OD has the same
# assignment in both solvers. Only their dispersion parameters differ.
first_layer = Layer([60, 60, 0, 0], (UserType((0,)),), gamma=2)
second_layer = Layer([40, 40, 0, 0], (UserType((0,)),), gamma=3)
truth = solve_joint(network, [first_layer, second_layer], [0, 0, 100, 100], np.ones((1, 4), bool))
if not truth.converged:
    raise ArithmeticError("unresolved forward model")
initial = np.zeros((4, 4))
initial[:2, 2:] = 50
mask = np.array([True, False, False, True])
observations = np.where(mask, truth.flow, np.nan)
fit = recover(network, initial, observations, mask, steps=180, rate=0.15)
print("Best iteration:", fit.best_step)
print("Simulated and recovered aggregate OD:")
print(truth.demand[:2, 2:])
print(fit.best.demand[:2, 2:])
print("Initial and best objective:", fit.objective[0], fit.objective.min())
np.testing.assert_allclose(fit.best.demand, truth.demand, atol=0.05)
