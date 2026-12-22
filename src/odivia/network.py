"""Directed networks. Link IDs follow input order, including parallel links."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ._validation import demand_matrix as demand_matrix
from ._validation import is_index, vector


class LinkCost(Protocol):
    """Separable link costs in network edge order.

    broadcast creates edge-sized arrays. subset selects edges in input order.
    Scheduling also uses capacity as an entry rate. Joint models may opt into
    splitting interchangeable parallel links using parallel_key. The experimental
    JointResponse also requires capacity_derivative(flow).
    """

    free_time: np.ndarray
    capacity: np.ndarray

    def broadcast(self, m: int) -> "LinkCost": ...
    def subset(self, keep: np.ndarray) -> "LinkCost": ...
    def __call__(self, flow: np.ndarray) -> np.ndarray: ...
    def gradient(self, flow: np.ndarray) -> np.ndarray: ...
    def integral(self, flow: np.ndarray) -> np.ndarray: ...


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
        return BPR(
            *(
                np.broadcast_to(x, (m,))
                for x in (self.capacity, self.free_time, self.alpha, self.beta)
            )
        )

    def subset(self, keep):
        """Restrict the edge parameters to a subnetwork."""
        return BPR(self.capacity[keep], self.free_time[keep], self.alpha[keep], self.beta[keep])

    def parallel_key(self, edge):
        """Equal keys imply equal travel time at equal flow/capacity ratios."""
        return self.free_time[edge], self.alpha[edge], self.beta[edge]

    def capacity_derivative(self, flow):
        """Partial derivative of travel time at fixed link flow."""
        return -self.gradient(flow) * flow / self.capacity

    def __call__(self, flow):
        return self.free_time * (1 + self.alpha * (flow / self.capacity) ** self.beta)

    def gradient(self, flow):
        return (
            self.free_time
            * self.alpha
            * self.beta
            / self.capacity
            * (flow / self.capacity) ** (self.beta - 1)
        )

    def integral(self, flow):
        """One Beckmann primitive per edge, with value zero at zero flow."""
        return (
            self.free_time
            * flow
            * (1 + self.alpha * (flow / self.capacity) ** self.beta / (self.beta + 1))
        )


@dataclass(frozen=True, eq=False)
class Network:
    """All vertices may be zones. Input IDs are zero-based."""

    n: int
    tail: np.ndarray
    head: np.ndarray
    cost: LinkCost

    def __post_init__(self):
        if isinstance(self.n, bool) or not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("n must be a positive integer")
        for key in ("tail", "head"):
            endpoints = np.asarray(getattr(self, key))
            if endpoints.ndim != 1 or (endpoints.size and endpoints.dtype.kind not in "iu"):
                raise ValueError("node IDs must be integer vectors")
            if (endpoints < 0).any() or (endpoints >= self.n).any():
                raise ValueError("node ID out of range")
            endpoints = endpoints.astype(np.int64)
            endpoints.setflags(write=False)
            object.__setattr__(self, key, endpoints)
        if self.head.size != self.m or (self.tail == self.head).any():
            raise ValueError("need matching endpoints and no self-loops")
        cost = self.cost.broadcast(self.m)
        free_time = vector(cost.free_time, self.m, "free_time")
        capacity = vector(cost.capacity, self.m, "capacity")
        if (free_time <= 0).any() or (capacity <= 0).any():
            raise ValueError("capacity and free_time must be positive")
        object.__setattr__(self, "cost", cost)

    @property
    def m(self):
        return self.tail.size

    def without(self, edge):
        """Return a new network, preserving the relative order of remaining links."""
        if not is_index(edge, self.m):
            raise IndexError("invalid edge")
        keep = np.arange(self.m) != edge
        return Network(self.n, self.tail[keep], self.head[keep], self.cost.subset(keep))

    def shortest(self, times, allowed=None):
        """Return distances and predecessor edge IDs. Unreachable nodes have no parent."""
        costs = vector(times, self.m, "link times")
        edge_ids = np.arange(self.m)
        if allowed is not None:
            mask = np.asarray(allowed)
            if mask.dtype.kind != "b" or mask.shape != (self.m,):
                raise ValueError("allowed must be a boolean link mask")
            edge_ids = edge_ids[mask]
        # Sparse COO assembly would sum duplicate arcs. Retain the cheapest arc
        # only for this oracle, keeping every parallel link in the sensitivity.
        endpoint_keys = self.tail * self.n + self.head
        edge_ids = edge_ids[np.lexsort((costs[edge_ids], endpoint_keys[edge_ids]))]
        if edge_ids.size:
            edge_ids = edge_ids[np.r_[True, np.diff(endpoint_keys[edge_ids]) != 0]]
        graph = csr_matrix(
            (costs[edge_ids], (self.tail[edge_ids], self.head[edge_ids])), shape=(self.n, self.n)
        )
        distance, parent = dijkstra(graph, directed=True, return_predecessors=True)
        origin, node = np.nonzero(parent >= 0)
        predecessors = np.full((self.n, self.n), -1, dtype=int)
        predecessors[origin, node] = edge_ids[
            np.searchsorted(endpoint_keys[edge_ids], parent[origin, node] * self.n + node)
        ]
        return distance, predecessors

    def load(self, demand, parents):
        """Load trips using the predecessor edge IDs returned by shortest."""
        demand = demand_matrix(demand, self.n)
        parents = np.asarray(parents)
        if parents.shape != demand.shape or parents.dtype.kind not in "iu":
            raise ValueError("expected an integer predecessor matrix matching demand")
        origins, destinations = np.nonzero(demand)
        trips = demand[origins, destinations]
        flow = np.zeros(self.m)
        for _ in range(self.n):
            if not trips.size:
                return flow
            edges = parents[origins, destinations]
            if (edges < 0).any():
                raise ValueError("positive demand for an unreachable destination")
            if (edges >= self.m).any():
                raise ValueError("predecessor edge ID out of range")
            edges = edges.astype(np.intp, copy=False)
            if (self.head[edges] != destinations).any():
                raise ValueError("predecessor edge does not enter the expected node")
            flow += np.bincount(edges, weights=trips, minlength=self.m)
            destinations = self.tail[edges]
            keep = destinations != origins
            origins, destinations, trips = origins[keep], destinations[keep], trips[keep]
        raise ValueError("cycle in predecessor graph")
