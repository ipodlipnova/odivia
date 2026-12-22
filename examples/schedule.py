"""A fixed timetable with a binding transfer capacity."""

import numpy as np

from odivia import BPR, Network, schedule

network = Network(3, [0, 1], [1, 2], BPR(10, [2, 1]))
demand = np.zeros((3, 3))
demand[0, 2] = 1.5
# A feeder may depart in any slot. A service leaves node 1 at times 2 and 4.
slots = 6
service_times = [2, 4]
capacities = np.zeros((slots, network.m))
capacities[:, 0] = 10
capacities[service_times, 1] = 1
allocation = schedule(network, demand, slots=slots, target=3, capacities=capacities)
print("Service loads at times 2 and 4:", allocation.link_entries[service_times, 1])
print("Price of one more seat at time 2:", allocation.prices[2, 1])
np.testing.assert_allclose(allocation.link_entries[service_times, 1], [1, 0.5])
