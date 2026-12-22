"""Shortest-path support and linear operators for origin-based link flows."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp

DEFAULT_ACTIVE_ATOL = 1e-7  # Absolute distance error in travel-cost units.


def active_edges(network, times, atol=DEFAULT_ACTIVE_ATOL):
    """Return a boolean [origin, link] array for all shortest paths, including ties."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("the absolute shortest-path tolerance must be nonnegative")
    distance, _ = network.shortest(times)
    via_link = distance[:, network.tail] + times
    best = distance[:, network.head]
    return np.isfinite(best) & np.isclose(via_link, best, rtol=0, atol=atol)


@dataclass(frozen=True)
class OriginFlows:
    """One column per active (origin, link), in row-major order.

    S maps origin flows to physical link flows. C computes outflow minus
    inflow on all origin-node pairs, including the origin node itself.
    Each caller selects the conservation rows its formulation requires.
    """

    active: np.ndarray
    reachable: np.ndarray
    links: np.ndarray
    aggregation: sp.csc_matrix
    conservation: sp.csr_matrix

    @classmethod
    def from_times(cls, network, times, atol):
        active = active_edges(network, times, atol)
        origins, links = np.nonzero(active)
        n = network.n
        reachable = np.zeros((n, n), dtype=bool)
        reachable[origins, network.head[links]] = True
        np.fill_diagonal(reachable, False)

        columns = np.arange(links.size)
        ones = np.ones(links.size)
        aggregation = sp.csc_matrix((ones, (links, columns)), shape=(network.m, links.size))
        tails = origins * n + network.tail[links]
        heads = origins * n + network.head[links]
        conservation = sp.csr_matrix(
            (np.r_[ones, -ones], (np.r_[tails, heads], np.tile(columns, 2))),
            shape=(n * n, links.size),
        )
        return cls(active, reachable, links, aggregation, conservation)
