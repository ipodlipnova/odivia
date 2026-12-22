"""Directed networks. Link IDs follow input order, including parallel links."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def vector(values, size, name, *, nonnegative=True):
    a = np.asarray(values, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all() or (nonnegative and (a < 0).any()):
        raise ValueError(f"{name} must be a finite vector of length {size}"
                         + (" with nonnegative entries" if nonnegative else ""))
    return a


def demand_matrix(values, n, *, signed=False):
    a = np.asarray(values, dtype=float)
    if a.shape != (n, n) or not np.isfinite(a).all() or a.diagonal().any():
        raise ValueError(f"expected a finite {n} by {n} OD matrix with zero diagonal")
    if not signed and (a < 0).any():
        raise ValueError("negative demand")
    return a


@dataclass(frozen=True, eq=False)
class BPR:
    """Power delay. Input may be scalar or one value per edge. alpha=0 models fixed costs."""

    capacity: np.ndarray
    free_time: np.ndarray
    alpha: np.ndarray | float = 0.15
    beta: np.ndarray | float = 4.0

    def __post_init__(self):
        names = ("capacity", "free_time", "alpha", "beta")
        for key in names:
            value = np.array(getattr(self, key), dtype=float, copy=True)
            if value.ndim > 1 or not np.isfinite(value).all():
                raise ValueError(f"invalid BPR {key}")
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        if (self.capacity <= 0).any() or (self.free_time <= 0).any():
            raise ValueError("capacity and free_time must be positive")
        if (self.alpha < 0).any() or (self.beta < 1).any():
            raise ValueError("BPR needs alpha >= 0 and beta >= 1")

    def broadcast(self, m):
        return BPR(*(np.broadcast_to(x, (m,)) for x in
                     (self.capacity, self.free_time, self.alpha, self.beta)))

    def __call__(self, flow):
        return self.free_time * (1 + self.alpha * (flow / self.capacity) ** self.beta)

    def gradient(self, flow):
        return (self.free_time * self.alpha * self.beta / self.capacity
                * (flow / self.capacity) ** (self.beta - 1))

    def integral(self, flow):
        """One Beckmann primitive per edge, with value zero at zero flow."""
        return (self.free_time * flow
                * (1 + self.alpha * (flow / self.capacity) ** self.beta / (self.beta + 1)))


@dataclass(frozen=True, eq=False)
class Network:
    """All vertices may be zones. Input IDs are zero-based."""

    n: int
    tail: np.ndarray
    head: np.ndarray
    cost: BPR

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("n must be a positive integer")
        for key in ("tail", "head"):
            a = np.asarray(getattr(self, key))
            if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
                raise ValueError("node IDs must be integer vectors")
            if (a < 0).any() or (a >= self.n).any():
                raise ValueError("node ID out of range")
            a = a.astype(np.int64)
            a.setflags(write=False)
            object.__setattr__(self, key, a)
        if self.head.size != self.m or (self.tail == self.head).any():
            raise ValueError("need matching endpoints and no self-loops")
        object.__setattr__(self, "cost", self.cost.broadcast(self.m))

    @property
    def m(self):
        return self.tail.size

    def without(self, edge):
        """Return a new network, preserving the relative order of remaining links."""
        if not isinstance(edge, (int, np.integer)) or not 0 <= edge < self.m:
            raise IndexError("invalid edge")
        keep = np.arange(self.m) != edge
        c = self.cost
        return Network(self.n, self.tail[keep], self.head[keep],
                       BPR(c.capacity[keep], c.free_time[keep], c.alpha[keep], c.beta[keep]))

    def shortest(self, times, allowed=None):
        """Return distances and predecessor edge IDs. Unreachable nodes have no parent."""
        t = vector(times, self.m, "link times")
        ids = np.arange(self.m)
        if allowed is not None:
            mask = np.asarray(allowed)
            if mask.dtype.kind != "b" or mask.shape != (self.m,):
                raise ValueError("allowed must be a boolean link mask")
            ids = ids[mask]
        # Sparse COO assembly would sum duplicate arcs. Retain the cheapest arc
        # only for this oracle, keeping every parallel link in the sensitivity.
        key = self.tail * self.n + self.head
        ids = ids[np.lexsort((t[ids], key[ids]))]
        if ids.size:
            ids = ids[np.r_[True, np.diff(key[ids]) != 0]]
        graph = csr_matrix((t[ids], (self.tail[ids], self.head[ids])), shape=(self.n, self.n))
        distance, parent = dijkstra(graph, directed=True, return_predecessors=True)
        origin, node = np.nonzero(parent >= 0)
        edge = np.full((self.n, self.n), -1, dtype=int)
        edge[origin, node] = ids[np.searchsorted(key[ids], parent[origin, node] * self.n + node)]
        return distance, edge

    def load(self, demand, parents):
        """Load a chosen shortest-path forest without building a routing Jacobian."""
        origins, dest = np.nonzero(demand)
        trips = demand[origins, dest]
        flow = np.zeros(self.m)
        for _ in range(self.n):
            if not trips.size:
                return flow
            edges = parents[origins, dest]
            if (edges < 0).any():
                raise ValueError("positive demand for an unreachable destination")
            flow += np.bincount(edges, weights=trips, minlength=self.m)
            dest = self.tail[edges]
            keep = dest != origins
            origins, dest, trips = origins[keep], dest[keep], trips[keep]
        raise ValueError("cycle in predecessor graph")
