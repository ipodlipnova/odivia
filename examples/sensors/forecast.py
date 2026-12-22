"""Forecast the response of traffic to an increase in A-C transit time."""

import numpy as np
from scenario import JUNCTION_C, TRANSIT_AC, city


def main():
    scenario = city()
    response = scenario.linearize()
    per_minute = response.forward(time=np.eye(scenario.network.m)[TRANSIT_AC])
    print("Minutes added | predicted change on junction-C | recomputed | absolute error")
    for minutes in (0.1, 0.5, 1.0, 2.0):
        after = city(wait=minutes).solve()
        if not after.converged:
            raise ArithmeticError("the updated equilibrium did not converge")
        predicted = minutes * per_minute.flow[JUNCTION_C]
        observed = after.flow[JUNCTION_C] - response.base.flow[JUNCTION_C]
        print(
            f"{minutes:13.1f} | {predicted:30.6f} | {observed:10.6f} | "
            f"{abs(predicted - observed):14.6f}"
        )


if __name__ == "__main__":
    main()
