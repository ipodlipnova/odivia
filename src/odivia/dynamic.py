"""Fixed-time, capacitated departure allocation on a discrete time grid."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from ._validation import demand_matrix, vector


@dataclass(frozen=True)
class Schedule:
    objective: float
    departures: np.ndarray  # [slot, origin]
    arrivals: np.ndarray  # [slot, destination]
    link_entries: np.ndarray  # [entry slot, edge]
    prices: np.ndarray  # same indexing, nonnegative shadow prices


@dataclass(frozen=True)
class _TimeGrid:
    """Travel arcs come first so their flows and prices map directly to link entries."""

    incidence: sp.coo_matrix
    costs: np.ndarray
    entry_slots: np.ndarray
    links: np.ndarray
    departures: list[tuple[int, int, int]]
    arrivals: list[tuple[int, int, int]]
    source_start: int
    sink_start: int


def _time_grid(network, demand, slots, step, target, early, late):
    n = network.n
    # Division can put an exact grid boundary one float above its integer
    # (2.1 / 0.3). Longer trips need one sentinel beyond the horizon.
    with np.errstate(over="ignore"):
        intervals = np.minimum(network.cost.free_time / step, slots + 1)
    duration = np.maximum(1, np.ceil(np.nextafter(intervals, 0.0))).astype(int)
    entry_slots, links = np.nonzero(np.arange(slots)[:, None] + duration <= slots)
    start = list(entry_slots * n + network.tail[links])
    end = list((entry_slots + duration[links]) * n + network.head[links])
    costs = list(step * duration[links])

    def add_arc(tail, head, price):
        start.append(tail)
        end.append(head)
        costs.append(price)
        return len(start) - 1

    source_start = (slots + 1) * n
    sink_start = source_start + n
    node_count = sink_start + n
    departures, arrivals = [], []
    for slot in range(slots + 1):
        for zone in range(n):
            node = slot * n + zone
            if slot < slots:
                add_arc(node, node + n, step)
            if demand[zone].any():
                departures.append((slot, zone, add_arc(source_start + zone, node, 0.0)))
            if demand[:, zone].any():
                delay = slot * step - target[zone]
                penalty = late * max(0, delay) + early * max(0, -delay)
                arrivals.append((slot, zone, add_arc(node, sink_start + zone, penalty)))

    arc_count = len(costs)
    incidence = sp.coo_matrix(
        (
            np.r_[np.ones(arc_count), -np.ones(arc_count)],
            (np.r_[start, end], np.tile(np.arange(arc_count), 2)),
        ),
        shape=(node_count, arc_count),
    )
    return _TimeGrid(
        incidence,
        np.asarray(costs),
        entry_slots,
        links,
        departures,
        arrivals,
        source_start,
        sink_start,
    )


def _allocate(grid, demand, origins, capacities):
    """Enforce conservation by origin and share entry capacities across origins."""
    origin_count = len(origins)
    node_count, arc_count = grid.incidence.shape
    balance = np.zeros((origin_count, node_count))
    balance[np.arange(origin_count), grid.source_start + origins] = demand[origins].sum(1)
    balance[:, grid.sink_start :] = -demand[origins]
    travel = sp.eye(len(grid.links), arc_count, format="csr")
    result = linprog(
        np.tile(grid.costs, origin_count),
        A_eq=sp.kron(sp.eye(origin_count), grid.incidence, format="csr"),
        b_eq=balance.ravel(),
        A_ub=sp.hstack([travel] * origin_count),
        b_ub=capacities[grid.entry_slots, grid.links],
        method="highs",
    )
    if not result.success:
        raise ValueError("time-expanded allocation failed: " + result.message)
    flows = result.x.reshape(origin_count, arc_count).sum(0)
    return float(result.fun), flows, -result.ineqlin.marginals


def _slot_capacities(network, capacities, slots, step):
    shape = (slots, network.m)
    if capacities is None:
        capacities = np.broadcast_to(network.cost.capacity * step, shape)
    volumes = np.asarray(capacities, float)
    if volumes.shape != shape or (volumes < 0).any() or not np.isfinite(volumes).all():
        raise ValueError("capacities must be a nonnegative slot-by-edge matrix")
    return volumes


def schedule(network, demand, *, slots, target, step=1.0, early=0.5, late=2.0, capacities=None):
    """Solve the link LP of Section 1.3.6 with free departure times.

    Grid points are 0, step, ..., slots*step. Each travel arc consumes
    capacity on entry. By default network capacities are rates per unit time.
    Explicit capacities[slot, edge] are volumes per slot. Waiting at a node
    costs step. No physical queue dynamics or spillback are modeled.
    """
    n = network.n
    demand = demand_matrix(demand, n)
    if not isinstance(slots, int) or slots < 1:
        raise ValueError("slots must be a positive integer")
    if not np.isfinite([step, early, late]).all() or step <= 0 or min(early, late) < 0:
        raise ValueError("invalid grid or schedule penalties")
    target = vector(np.broadcast_to(target, (n,)), n, "target times")
    capacities = _slot_capacities(network, capacities, slots, step)
    departures = np.zeros((slots + 1, n))
    arrivals = np.zeros_like(departures)
    entries, prices = np.zeros_like(capacities), np.zeros_like(capacities)
    origins = np.flatnonzero(demand.sum(1))
    if not len(origins):
        return Schedule(0.0, departures, arrivals, entries, prices)

    grid = _time_grid(network, demand, slots, step, target, early, late)
    objective, flows, shadow_prices = _allocate(grid, demand, origins, capacities)
    entries[grid.entry_slots, grid.links] = flows[: len(grid.links)]
    prices[grid.entry_slots, grid.links] = shadow_prices
    for slot, origin, arc in grid.departures:
        departures[slot, origin] = flows[arc]
    for slot, destination, arc in grid.arrivals:
        arrivals[slot, destination] = flows[arc]
    return Schedule(objective, departures, arrivals, entries, prices)
