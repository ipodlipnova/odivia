"""Joint destination and mode choice with two parallel roads."""

import numpy as np

from odivia import BPR, Layer, Network, UserType, solve_joint

# Origins 0 and 1, destinations 2 and 3. Five car links and four transit
# links. Two interchangeable roads share the congested car connection.
network = Network(
    4,
    [0, 0, 0, 1, 1, 0, 0, 1, 1],
    [2, 2, 3, 2, 3, 2, 3, 2, 3],
    BPR([0.225, 0.225] + [1] * 7, [9, 9] + [12] * 7, [0.15, 0.15] + [0] * 7),
)
road_count = 5
car = np.arange(network.m) < road_count
modes = np.stack([car, ~car])
workers = Layer([1, 1, 0, 0], (UserType((0,)), UserType((1,))))
eq = solve_joint(network, [workers], [0, 0, 1, 1], modes, tol=1e-11)
print("Congested car demand:", eq.mode_trips[0, 0, 2])
print("Potential history:", eq.potentials)
np.testing.assert_allclose(eq.mode_trips[0, 0, 2], 0.476204644, atol=1e-8)

# A second layer with a different scale and eligibility. The first type
# takes the cheapest available mode. The second pays one extra minute.
students = Layer([0.3, 0.2, 0, 0], (UserType((0, 1)), UserType((1,), 1)), gamma=0.4)
mixed = solve_joint(network, [workers, students], [0, 0, 1.3, 1.2], modes)
print("Two layers, shared destinations and congestion:")
print(mixed.demand[:2, 2:])
print("Potential gap:", mixed.gap)
if not mixed.converged:
    raise ArithmeticError("joint assignment did not reach target gap")
