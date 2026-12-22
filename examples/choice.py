"""Compare a nested mode choice with a flat logit and a local fare change."""
import numpy as np

from odivia import logsum, nested_logsum, share_jacobian

# Car, taxi, metro, tram. Costs include fares converted to minutes.
cost = np.array([22., 20., 25., 27.])
_, flat = logsum(cost, alpha=.12)
_, grouped = nested_logsum(cost, [0, 0, 1, 1], [.8, .6], alpha=.12)
shock = np.array([0., 0., 0., -.2])
estimate = flat + share_jacobian(flat, .12) @ shock
_, updated = logsum(cost + shock, alpha=.12)
print("Flat logit shares", flat)
print("Nested shares", grouped)
print("Tram share after a price cut, predicted and recomputed", estimate[-1], updated[-1])
np.testing.assert_allclose(estimate, updated, atol=5e-5)
