"""Two origins A, B and two destinations C, D share a congested access road."""

import numpy as np

from odivia import BPR, Layer, Network, UserType
from odivia.experimental import JointScenario

# A and B have IDs 0 and 1, the junction is 2, C and D are 3 and 4.
# The roads precede the four transit services A-C, A-D, B-C and B-D.
TAIL = (0, 1, 2, 2, 0, 0, 1, 1)
HEAD = (2, 2, 3, 4, 3, 4, 3, 4)
ROAD_NAMES = ("A to junction", "B to junction", "junction to C", "junction to D")
JUNCTION_C = 2
TRANSIT_AC = 4
BASE_CAPACITY = 55.0


def city(wait=0.0, capacity_change=0.0, *, gamma=(2.0, 1.5)):
    """Add wait in minutes on A-C transit and capacity in trips per period on junction-C."""
    capacity = np.full(len(TAIL), 100.0)
    capacity[JUNCTION_C] = BASE_CAPACITY + capacity_change
    free_time = np.array([4.0, 6.0, 8.0, 10.0, 14.0, 15.0, 13.0, 17.0])
    free_time[TRANSIT_AC] += wait
    congestion = np.zeros(len(TAIL))
    congestion[JUNCTION_C] = 0.3
    network = Network(5, TAIL, HEAD, BPR(capacity, free_time, congestion))
    workers = Layer([70, 50, 0, 0, 0], (UserType((0,)), UserType((1,), 1.0)), gamma=gamma[0])
    students = Layer([30, 50, 0, 0, 0], (UserType((0,), 2.0), UserType((1,))), gamma=gamma[1])
    car = np.arange(network.m) < len(ROAD_NAMES)
    return JointScenario(network, (workers, students), [0, 0, 0, 110, 90], np.stack([car, ~car]))
