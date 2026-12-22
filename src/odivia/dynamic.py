"""Fixed-time, capacitated departure allocation on a discrete time grid."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

from .network import demand_matrix, vector


@dataclass(frozen=True)
class Schedule:
    objective: float
    departures: np.ndarray  # [slot, origin]
    arrivals: np.ndarray    # [slot, destination]
    link_entries: np.ndarray  # [entry slot, edge]
    prices: np.ndarray        # same indexing, nonnegative shadow prices


def schedule(network, demand, *, slots, target, step=1.0, early=0.5, late=2.0,
             capacities=None):
    """Solve the link LP of Section 1.3.6 with free departure times.

    Grid points are 0, step, ..., slots*step. Each travel arc consumes
    capacity on entry. By default network capacities are rates per unit time.
    Explicit capacities[slot, edge] are volumes per slot. Waiting at a node
    costs step. No physical queue dynamics or spillback are modeled.
    """
    n, m = network.n, network.m
    d = demand_matrix(demand, n)
    if not isinstance(slots, int) or slots < 1:
        raise ValueError("slots must be a positive integer")
    if not np.isfinite([step, early, late]).all() or step <= 0 or min(early, late) < 0:
        raise ValueError("invalid grid or schedule penalties")
    target = vector(np.broadcast_to(target, (n,)), n, "target times")
    if capacities is None:
        capacities = np.broadcast_to(network.cost.capacity * step, (slots, m))
    cap = np.asarray(capacities, float)
    if cap.shape != (slots, m) or (cap < 0).any() or not np.isfinite(cap).all():
        raise ValueError("capacities must be a nonnegative slot-by-edge matrix")
    dep, arr = np.zeros((slots + 1, n)), np.zeros((slots + 1, n))
    entries, prices = np.zeros_like(cap), np.zeros_like(cap)
    origins = np.flatnonzero(d.sum(1))
    if not len(origins):
        return Schedule(0.0, dep, arr, entries, prices)

    # The first block contains travel arcs. Only these have capacity rows.
    duration = np.ceil(network.cost.free_time / step).astype(int)
    t, e = np.nonzero(np.arange(slots)[:, None] + duration <= slots)
    start = list(t*n + network.tail[e])
    end = list((t + duration[e])*n + network.head[e])
    costs = list(step * duration[e])

    def arc(u, v, price):
        start.append(u)
        end.append(v)
        costs.append(price)
        return len(start) - 1

    source = (slots + 1) * n
    sink = source + n
    nodes = sink + n
    departures, arrivals = [], []
    for k in range(slots + 1):
        for i in range(n):
            node = k*n + i
            if k < slots:
                arc(node, node+n, step)
            if d[i].any():
                departures.append((k, i, arc(source+i, node, 0.0)))
            if d[:, i].any():
                delay = k*step - target[i]
                penalty = late*max(0, delay) + early*max(0, -delay)
                arrivals.append((k, i, arc(node, sink+i, penalty)))

    # Outflow minus inflow by origin, with shared physical capacities.
    p, num = len(costs), len(origins)
    incidence = sp.coo_matrix((np.r_[np.ones(p), -np.ones(p)],
                               (np.r_[start, end], np.tile(np.arange(p), 2))),
                              shape=(nodes, p))
    rhs = np.zeros((num, nodes))
    rhs[np.arange(num), source+origins] = d[origins].sum(1)
    rhs[:, sink:] = -d[origins]
    shared = sp.hstack([sp.eye(len(t), p, format="csr")] * num)
    result = linprog(np.tile(costs, num), A_eq=sp.kron(sp.eye(num), incidence, format="csr"),
                     b_eq=rhs.ravel(), A_ub=shared, b_ub=cap[t, e], method="highs")
    if not result.success:
        raise ValueError("time-expanded allocation failed: " + result.message)
    flows = result.x.reshape(num, p).sum(0)
    entries[t, e] = flows[:len(t)]
    prices[t, e] = -result.ineqlin.marginals
    for k, i, idx in departures:
        dep[k, i] = flows[idx]
    for k, j, idx in arrivals:
        arr[k, j] = flows[idx]
    return Schedule(float(result.fun), dep, arr, entries, prices)
