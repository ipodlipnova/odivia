"""A five-node example of two travel patterns hidden by identical traffic counts."""

import numpy as np

from odivia.experimental import ODBounds
from odivia import BPR, Network, solve


def example():
    # A and B have IDs 0 and 1, junction 2, C and D have IDs 3 and 4.
    # The last two links are longer direct roads to C, unused until the closure.
    g = Network(5, [0, 1, 2, 2, 0, 1], [2, 2, 3, 4, 3, 3],
                BPR(100, [1, 1, 1, 1, 5, 5]))
    d = np.zeros((5, 5))
    d[:2, 3:] = [[40, 10], [10, 40]]
    return g, d


def main():
    g, d = example()
    margins = d.sum(1), d.sum(0)
    base = solve(g, d)
    first = [(g, base.flow)]
    r = ODBounds(first, *margins).range(0, 3)
    print("A-C interval with all baseline counts:", r.minimum, r.maximum)
    detour = g.without(2)  # close junction -> C
    for name, x in [("low", r.low_demand), ("high", r.high_demand)]:
        before = solve(g, x)
        after = solve(detour, x)
        if not (before.converged and after.converged):
            raise ArithmeticError("assignment missed its tolerance")
        print(name, "OD rows A, B and columns C, D:\n", x[:2, 3:])
        print("Before closure:", before.flow, "After closure:", after.flow)
    second = (detour, solve(detour, d).flow)
    r = ODBounds(first + [second], *margins).range(0, 3)
    print("A-C interval with both sets of counts:", r.minimum, r.maximum)


if __name__ == "__main__":
    main()
