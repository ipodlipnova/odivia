"""Which second road sensor distinguishes a transit delay from a capacity change?"""

import numpy as np
from scenario import BASE_CAPACITY, JUNCTION_C, ROAD_NAMES, TAIL, TRANSIT_AC, city
from scipy.optimize import brentq

from odivia.experimental import sensor_scores

NAMES = ROAD_NAMES
FIRST = JUNCTION_C
OTHER_ROADS = tuple(edge for edge in range(len(NAMES)) if edge != FIRST)
CAPACITY_PERCENT = 10
CAPACITY_UNIT = BASE_CAPACITY * CAPACITY_PERCENT / 100
SECONDS_PER_MINUTE = 60
DISPLAY_UNITS = np.array([SECONDS_PER_MINUTE, CAPACITY_PERCENT])
TRUE = np.array([0.25, 0.20])  # +15 s waiting, +2% capacity
UNIT = np.eye(len(TAIL))
COUNT_SD = 0.1  # Independent count noise in trips.
_COUNT_ATOL = 1e-6
_MAX_NEWTON_STEPS = 8
_MATCH_XTOL = 1e-10


def run(parameters):
    case = city(wait=parameters[0], capacity_change=parameters[1] * CAPACITY_UNIT)
    return case.linearize()


def local_matrix(response):
    wait = response.forward(time=UNIT[TRANSIT_AC])
    capacity = response.forward(capacity=CAPACITY_UNIT * UNIT[JUNCTION_C])
    return np.column_stack((wait.flow, capacity.flow))


def relative_error(expected, measured):
    return float(np.linalg.norm(expected - measured) / np.linalg.norm(measured))


def finite_differences(h=0.01):
    """Use physical units: h minutes and h trips of capacity, respectively."""
    base = run([0, 0])
    errors = []
    for direction in (np.array([1.0, 0.0]), np.array([0.0, 1.0 / CAPACITY_UNIT])):
        plus, minus = run(h * direction), run(-h * direction)
        for perturbed in (plus, minus):
            if (base.cells, base.routes) != (perturbed.cells, perturbed.routes):
                raise ValueError("the active branch changed under perturbation")
        numerical = (plus.base.flow - minus.base.flow) / (2 * h)
        errors.append(relative_error(local_matrix(base) @ direction, numerical))
    return np.array(errors)


def design(jac):
    """Rank second road sensors by E-optimality, assuming equal count noise."""
    return sensor_scores(jac, [FIRST], OTHER_ROADS)


def fit(counts, sensors):
    """Local nonlinear fit from two counts. No extra readings enter selection or fitting."""
    sensors = np.asarray(sensors)
    counts = np.asarray(counts, dtype=float)
    if (
        sensors.shape != (2,)
        or not np.issubdtype(sensors.dtype, np.integer)
        or np.any(sensors < 0)
        or np.any(sensors >= len(NAMES))
        or sensors[0] == sensors[1]
        or counts.shape != (2,)
        or not np.isfinite(counts).all()
    ):
        raise ValueError("two distinct road sensors and two finite counts are required")
    parameters = np.zeros(2)
    for _ in range(_MAX_NEWTON_STEPS):
        current = run(parameters)
        residual = current.base.flow[sensors] - counts
        if np.linalg.norm(residual, np.inf) < _COUNT_ATOL:
            return parameters, current
        jacobian = local_matrix(current)[sensors]
        parameters -= np.linalg.solve(jacobian, residual)
    raise ArithmeticError("two-parameter fit did not converge")


def matched_readings():
    """Find a capacity change with the same first reading as 15 s extra wait."""
    delay = run([TRUE[0], 0.0]).base.flow

    def residual(units):
        return run([0.0, units]).base.flow[FIRST] - delay[FIRST]

    units = brentq(residual, 0.0, 1.0, xtol=_MATCH_XTOL)
    capacity = run([0, units]).base.flow
    return units, delay, capacity


def main():
    np.set_printoptions(precision=7, suppress=True)
    baseline = run([0, 0])
    jacobian = local_matrix(baseline)
    print(
        "A-C demand derivative per unit of workers' entropy scale:",
        baseline.forward(gamma=[1, 0]).demand[0, 3],
    )
    response = baseline.forward(time=UNIT[TRANSIT_AC])
    print("Physical derivative checks, wait and capacity:", finite_differences())
    print("A-C derivative by mode [car, transit] per extra minute:", response.mode_trips[:, 0, 3])
    print("OD response per extra minute, origins A/B and destinations C/D:")
    print(response.demand[:2, 3:])
    print("Local sensitivity to +1 minute and +10% capacity (scaled columns):")
    print(jacobian[: len(NAMES)])
    units, delay, expanded = matched_readings()
    print("Capacity increase matching 15 extra seconds of wait (%):", CAPACITY_PERCENT * units)
    print("Road counts for the two alternatives and absolute differences:")
    print(np.column_stack((delay, expanded, abs(delay - expanded)))[: len(NAMES)])
    scores = design(jacobian)
    for edge, value in scores.items():
        print(f"Second road sensor {NAMES[edge]:16s}  sigma_min={value:.6f}")
    best = max(scores, key=scores.get)
    sensors = [FIRST, best]
    held_out = np.setdiff1d(np.arange(len(UNIT)), sensors)
    truth = run(TRUE).base
    estimate, estimated = fit(truth.flow[sensors], sensors)
    print("Selected:", [NAMES[i] for i in sensors])
    print("True change (seconds, percent):", TRUE * DISPLAY_UNITS)
    print("Recovered change (seconds, percent):", estimate * DISPLAY_UNITS)
    print(
        f"Largest absolute error on {len(held_out)} unobserved links:",
        np.max(abs(estimated.base.flow[held_out] - truth.flow[held_out])),
    )
    print(
        f"Equal independent noise, sd={COUNT_SD} trips. Local standard errors (seconds, percent):"
    )
    for edge in OTHER_ROADS:
        # Linearized estimate uncertainty with two independent counters.
        inverse = np.linalg.inv(jacobian[[FIRST, edge]])
        standard_errors = COUNT_SD * np.linalg.norm(inverse, axis=1)
        print(f"{NAMES[edge]:16s}", standard_errors * DISPLAY_UNITS)


if __name__ == "__main__":
    main()
