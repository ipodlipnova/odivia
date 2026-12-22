"""A fixed timetable with a binding transfer capacity."""

import numpy as np

from odivia import BPR, Network, schedule

network = Network(3, [0, 1], [1, 2], BPR(10, [2, 1]))
d = np.zeros((3, 3))
d[0, 2] = 1.5
# A feeder may depart in any slot. A service leaves node 1 at times 2 and 4.
caps = np.zeros((6, 2))
caps[:, 0] = 10
caps[[2, 4], 1] = 1
allocation = schedule(network, d, slots=6, target=3, capacities=caps)
print("Service loads at times 2 and 4:", allocation.link_entries[[2, 4], 1])
print("Price of one more seat at time 2:", allocation.prices[2, 1])
np.testing.assert_allclose(allocation.link_entries[[2, 4], 1], [1, 0.5])
