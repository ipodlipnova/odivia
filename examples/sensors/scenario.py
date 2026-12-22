"""Two origins A, B and two destinations C, D share a congested access road."""

import numpy as np

from odivia import BPR, Layer, Network, UserType
from odivia.experimental import JointScenario


def city(wait=0.0, capacity_change=0.0, *, gamma=(2.0, 1.5)):
    """wait in additional A-C transit minutes; capacity_change in trips per period."""
    # A and B have IDs 0 and 1, the junction is 2, C and D are 3 and 4.
    # Links 0..3 are roads. Only link 2 (junction to C) is congestible.
    # Links 4..7 are A-C, A-D, B-C and B-D public transport services.
    net = Network(
        5, [0, 1, 2, 2, 0, 0, 1, 1], [2, 2, 3, 4, 3, 4, 3, 4],
        BPR([100, 100, 55 + capacity_change, 100, 100, 100, 100, 100],
            [4, 6, 8, 10, 14 + wait, 15, 13, 17], [0, 0, 0.3, 0, 0, 0, 0, 0]),
    )
    workers = Layer([70, 50, 0, 0, 0], (UserType((0,)), UserType((1,), 1.0)), gamma=gamma[0])
    students = Layer([30, 50, 0, 0, 0], (UserType((0,), 2.0), UserType((1,))), gamma=gamma[1])
    car = np.arange(net.m) < 4
    return JointScenario(net, (workers, students), [0, 0, 0, 110, 90], np.stack([car, ~car]))
