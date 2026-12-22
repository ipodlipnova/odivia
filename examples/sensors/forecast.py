"""Forecast the response of traffic to an increase in A-C transit time."""

import numpy as np
from scenario import city


def main():
    response = city().linearize()
    per_minute = response.forward(time=np.eye(8)[4])
    print("Minutes added | predicted change on junction-C | recomputed | absolute error")
    for minutes in (.1, .5, 1., 2.):
        after = city(wait=minutes).solve()
        if not after.converged:
            raise ArithmeticError("the updated equilibrium did not converge")
        predicted = minutes * per_minute.flow[2]
        observed = after.flow[2] - response.base.flow[2]
        print(f"{minutes:13.1f} | {predicted:30.6f} | {observed:10.6f} | "
              f"{abs(predicted-observed):14.6f}")


if __name__ == "__main__":
    main()
