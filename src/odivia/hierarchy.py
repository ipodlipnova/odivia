"""Joint trip distribution, type choice, mode selection and Wardrop loading."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from .balance import Margins
from .choice import _balance_costs, logsum
from .network import vector


@dataclass(frozen=True)
class UserType:
    """Travel modes available to this type and a fixed additive cost.

    Access may be a scalar, an origin vector or an OD matrix. Infinite
    access forbids this type for a particular origin or OD pair.
    """
    modes: tuple[int, ...]
    access: float | np.ndarray = 0.0


@dataclass(frozen=True)
class Layer:
    productions: np.ndarray
    types: tuple[UserType, ...]
    gamma: float = 1.0


@dataclass(frozen=True)
class JointEquilibrium:
    trips: tuple[np.ndarray, ...]  # layer -> [type, origin, destination]
    mode_trips: np.ndarray        # [mode, origin, destination]
    mode_flows: np.ndarray        # [mode, edge]
    gap: float
    potentials: np.ndarray
    converged: bool

    @property
    def flow(self):
        return self.mode_flows.sum(0)

    @property
    def demand(self):
        return self.mode_trips.sum(0)


def solve_joint(network, layers, attractions, modes, *, tol=1e-8, max_iter=500):
    """Minimize the potential in Theorem 1.6 by partial linearization.

    modes[k,e] indicates whether vehicle k may use link e. A common edge
    means common congestion. Use parallel links for independent resources.
    tol is an absolute gap in potential units. Routes within a type use
    minimum cost, while types receive conditional logit shares.
    """
    n = network.n
    modes = np.asarray(modes)
    if (modes.ndim != 2 or modes.shape[1] != network.m or modes.dtype.kind != "b"
            or not len(modes) or not layers):
        raise ValueError("specify layers and a boolean mode-by-edge matrix")
    if not (0 < tol < np.inf) or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError("invalid joint solver parameters")
    l = np.stack([vector(a.productions, n, "productions") for a in layers])
    w = vector(attractions, n, "attractions")
    scale = np.array([a.gamma for a in layers], float)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("every layer needs a positive entropy scale")
    access = []
    for layer in layers:
        if not layer.types:
            raise ValueError("a layer needs at least one type")
        offsets = []
        for user in layer.types:
            if not user.modes or any(not isinstance(k, (int, np.integer)) or
                                     not 0 <= k < len(modes) for k in user.modes):
                raise ValueError("each type needs valid mode indices")
            c = np.asarray(user.access, float)
            if np.isnan(c).any() or np.isneginf(c).any():
                raise ValueError("invalid access costs")
            c = np.broadcast_to(c[:, None] if c.ndim == 1 else c, (n, n)).copy()
            np.fill_diagonal(c, np.inf)
            offsets.append(c)
        access.append(np.array(offsets))

    # Interchangeable parallel links have equal travel times at equal
    # volume/capacity ratios. Resolve this tie exactly in every oracle.
    groups = {}
    cost = network.cost
    for e in range(network.m):
        key = (network.tail[e], network.head[e], cost.free_time[e],
               cost.alpha[e], cost.beta[e], modes[:, e].tobytes())
        groups.setdefault(key, []).append(e)
    splits = [(ids, cost.capacity[ids] / cost.capacity[ids].sum())
              for ids in groups.values() if len(ids) > 1]

    def oracle(times, poly):
        # One shortest-path forest per vehicle mode. Vehicle choice inside
        # a type uses its cheapest available route across allowed networks.
        trees = [network.shortest(times, available) for available in modes]
        distances = np.stack([tree[0] for tree in trees])
        aggregate, shares, choices = [], [], []
        for r, layer in enumerate(layers):
            winners = []
            for user in layer.types:
                ids = np.asarray(user.modes)
                winners.append(ids[distances[ids].argmin(axis=0)])
            choices.append(np.stack(winners))
            best = np.take_along_axis(distances, choices[-1], axis=0)
            value, prob = logsum(np.moveaxis(best + access[r], 0, -1), alpha=1 / scale[r])
            aggregate.append(value)
            shares.append(np.moveaxis(prob, -1, 0))
        c = np.vstack(aggregate)
        if poly is None:
            poly = Margins(l.ravel(), w, np.isfinite(c))
        od = _balance_costs(c, poly, np.repeat(scale, n)).reshape(len(layers), n, n)
        x = tuple(p * a for p, a in zip(shares, od))
        for a, fixed, volume, winning in zip(x, access, od, choices):
            if ((a == 0) & (volume > 0) & np.isfinite(fixed)
                    & np.isfinite(np.take_along_axis(distances, winning, axis=0))).any():
                raise FloatingPointError("type weights underflowed; check entropy scales")
        md = np.zeros_like(distances)
        for k in range(len(modes)):
            for a, winning in zip(x, choices):
                md[k] += np.where(winning == k, a, 0).sum(0)
        mf = np.stack([network.load(a, tree[1]) for a, tree in zip(md, trees)])
        for ids, weights in splits:
            mf[:, ids] = mf[:, ids].sum(1, keepdims=True) * weights
        return (x, md, mf), poly

    linear = [np.where(np.isfinite(a), a, 0.0) for a in access]

    def choice_value(trips):
        return sum((c * x + g * (xlogy(x, x) - x)).sum()
                   for g, c, x in zip(scale, linear, trips))

    (trips, md, mf), poly = oracle(network.cost.free_time, None)
    history = []
    for k in range(max_iter + 1):
        flow = mf.sum(0)
        times = network.cost(flow)
        value = choice_value(trips)
        history.append(network.cost.integral(flow).sum() + value)
        (other, yd, yf), _ = oracle(times, poly)
        df = yf.sum(0) - flow
        gap = float(value - choice_value(other) - df @ times)
        if not np.isfinite(gap) or gap < -max(tol, 1e-10 * abs(history[-1])):
            raise ArithmeticError("invalid joint gap; check numerical scaling")
        if gap <= tol or k == max_iter:
            return JointEquilibrium(trips, md, mf, max(gap, 0.0), np.array(history), gap <= tol)
        dx = [y - x for x, y in zip(trips, other)]

        def slope(a):
            result = network.cost((1-a) * flow + a * yf.sum(0)) @ df
            for g, c, x, y, h in zip(scale, linear, trips, other, dx):
                result += (c * h + g * xlogy(h, (1-a) * x + a * y)).sum()
            return result

        step = 1.0 if slope(1) <= 0 else brentq(slope, 0, 1)
        trips = tuple((1-step)*x + step*y for x, y in zip(trips, other))
        md = (1-step)*md + step*yd
        mf = (1-step)*mf + step*yf
