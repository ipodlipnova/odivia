"""Compare a nested mode choice with a flat logit and a local fare change."""

import numpy as np

from odivia import logsum, nested_logsum, share_jacobian

# Car, taxi, metro, tram. Costs include fares converted to minutes.
cost = np.array([22.0, 20.0, 25.0, 27.0])
sensitivity = 0.12  # Inverse minutes.
_, flat = logsum(cost, alpha=sensitivity)
_, grouped = nested_logsum(cost, [0, 0, 1, 1], [0.8, 0.6], alpha=sensitivity)
shock = np.array([0.0, 0.0, 0.0, -0.2])
estimate = flat + share_jacobian(flat, sensitivity) @ shock
_, updated = logsum(cost + shock, alpha=sensitivity)
print("Flat logit shares", flat)
print("Nested shares", grouped)
print("Tram share after a price cut, predicted and recomputed", estimate[-1], updated[-1])
np.testing.assert_allclose(estimate, updated, atol=5e-5)
