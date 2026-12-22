"""Which second road sensor distinguishes a transit delay from a capacity change?"""

import numpy as np
from scipy.optimize import brentq

from odivia.experimental import sensor_scores
from scenario import city

NAMES = ["A to junction", "B to junction", "junction to C", "junction to D"]
FIRST = 2
OTHER_ROADS = (0, 1, 3)
CAPACITY_UNIT = 5.5  # 10% of baseline capacity, per model period
TRUE = np.array([0.25, 0.20])  # +15 s waiting, +2% capacity
UNIT = np.eye(8)


def run(parameters):
    case = city(wait=parameters[0], capacity_change=parameters[1] * CAPACITY_UNIT)
    return case.linearize()


def local_matrix(response):
    wait = response.forward(time=UNIT[4])
    capacity = response.forward(capacity=CAPACITY_UNIT * UNIT[2])
    return np.column_stack((wait.flow, capacity.flow))


def relative_error(expected, measured):
    return float(np.linalg.norm(expected - measured) / np.linalg.norm(measured))


def finite_differences(h=0.01):
    """Use physical units: h minutes and h trips of capacity, respectively."""
    base = run([0, 0])
    errors = []
    for v in (np.array([1., 0.]), np.array([0., 1. / CAPACITY_UNIT])):
        plus, minus = run(h * v), run(-h * v)
        for alt in (plus, minus):
            if (base.cells, base.routes) != (alt.cells, alt.routes):
                raise ValueError("the active branch changed under perturbation")
        fd = (plus.base.flow - minus.base.flow) / (2*h)
        errors.append(relative_error(local_matrix(base) @ v, fd))
    return np.array(errors)


def design(jac):
    """Rank second road sensors by E-optimality, assuming equal count noise."""
    return sensor_scores(jac, [FIRST], OTHER_ROADS)


def fit(counts, sensors):
    """Local nonlinear fit from two counts. No extra readings enter selection or fitting."""
    sensors = np.asarray(sensors)
    counts = np.asarray(counts, dtype=float)
    if (sensors.shape != (2,) or not np.issubdtype(sensors.dtype, np.integer)
            or np.any(sensors < 0) or np.any(sensors >= len(NAMES))
            or sensors[0] == sensors[1] or counts.shape != (2,) or not np.isfinite(counts).all()):
        raise ValueError("two distinct road sensors and two finite counts are required")
    p = np.zeros(2)
    for _ in range(8):
        current = run(p)
        residual = current.base.flow[sensors] - counts
        if np.linalg.norm(residual, np.inf) < 1e-6:
            return p, current
        j = local_matrix(current)[sensors]
        p -= np.linalg.solve(j, residual)
    raise ArithmeticError("two-parameter fit did not converge")


def matched_readings():
    """Find a capacity change with the same first reading as 15 s extra wait."""
    delay = run([0.25, 0.0]).base.flow

    def residual(units):
        return run([0.0, units]).base.flow[FIRST] - delay[FIRST]

    units = brentq(residual, 0.0, 1.0, xtol=1e-10)
    capacity = run([0, units]).base.flow
    return units, delay, capacity


def main():
    np.set_printoptions(precision=7, suppress=True)
    s = run([0, 0])
    j = local_matrix(s)
    print("A-C demand derivative per unit of workers' entropy scale:",
          s.forward(gamma=[1, 0]).demand[0, 3])
    response = s.forward(time=UNIT[4])
    print("Physical derivative checks, wait and capacity:", finite_differences())
    print("A-C derivative by mode [car, transit] per extra minute:",
          response.mode_trips[:, 0, 3])
    print("OD response per extra minute, origins A/B and destinations C/D:")
    print(response.demand[:2, 3:])
    print("Local sensitivity to +1 minute and +10% capacity (scaled columns):")
    print(j[:4])
    units, delay, expanded = matched_readings()
    print("Capacity increase matching 15 extra seconds of wait (%):", 10 * units)
    print("Road counts for the two alternatives and absolute differences:")
    print(np.column_stack((delay, expanded, abs(delay - expanded)))[:4])
    scores = design(j)
    for e, value in scores.items():
        print(f"Second road sensor {NAMES[e]:16s}  sigma_min={value:.6f}")
    best = max(scores, key=scores.get)
    sensors = [FIRST, best]
    held_out = np.setdiff1d(np.arange(8), sensors)
    truth = run(TRUE).base
    estimate, estimated = fit(truth.flow[sensors], sensors)
    print("Selected:", [NAMES[i] for i in sensors])
    print("True change (seconds, percent):", TRUE * [60, 10])
    print("Recovered change (seconds, percent):", estimate * [60, 10])
    print("Largest absolute error on 6 unobserved links:",
          np.max(abs(estimated.base.flow[held_out] - truth.flow[held_out])))
    print("Equal independent noise, sd=0.1 trips. Local standard errors (seconds, percent):")
    for e in OTHER_ROADS:
        # Linearized estimate uncertainty with two independent counters.
        inv = np.linalg.inv(j[[FIRST, e]])
        sd = 0.1 * np.linalg.norm(inv, axis=1)
        print(f"{NAMES[e]:16s}", sd * [60, 10])


if __name__ == "__main__":
    main()
