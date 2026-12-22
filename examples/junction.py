"""A five-node example of two travel patterns hidden by identical traffic counts."""

import numpy as np

from odivia import BPR, Network, solve
from odivia.experimental import ODBounds


def example():
    # A and B have IDs 0 and 1, junction 2, C and D have IDs 3 and 4.
    # The last two links are longer direct roads to C, unused until the closure.
    network = Network(5, [0, 1, 2, 2, 0, 1], [2, 2, 3, 4, 3, 3], BPR(100, [1, 1, 1, 1, 5, 5]))
    demand = np.zeros((5, 5))
    demand[:2, 3:] = [[40, 10], [10, 40]]
    return network, demand


def main():
    network, demand = example()
    margins = demand.sum(1), demand.sum(0)
    base = solve(network, demand)
    first = [(network, base.flow)]
    interval = ODBounds(first, *margins).range(0, 3)
    print("A-C interval with all baseline counts:", interval.minimum, interval.maximum)
    detour = network.without(2)  # close junction -> C
    for name, witness in [("low", interval.low_demand), ("high", interval.high_demand)]:
        before = solve(network, witness)
        after = solve(detour, witness)
        if not (before.converged and after.converged):
            raise ArithmeticError("assignment missed its tolerance")
        print(name, "OD rows A, B and columns C, D:\n", witness[:2, 3:])
        print("Before closure:", before.flow, "After closure:", after.flow)
    second = (detour, solve(detour, demand).flow)
    interval = ODBounds([*first, second], *margins).range(0, 3)
    print("A-C interval with both sets of counts:", interval.minimum, interval.maximum)


if __name__ == "__main__":
    main()
