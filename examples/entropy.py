"""A two-by-two transport plan with independently verifiable dual bounds."""

import numpy as np
from scipy.sparse import csr_matrix

from odivia import distribute, solve_entropy


def main():
    a = csr_matrix([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
    x_star = np.array([0.3, 0.2, 0.1, 0.4])
    dual_star = np.array([0.05, -0.10, 0.10, -0.05])
    c = a.T @ dual_star - np.log(x_star)
    b = a @ x_star
    # At gamma=1 the KKT equations hold by construction. The anchor is zero.
    radius, gap_bound, epsilon = 0.16, 0.1, 1e-4
    assert np.linalg.norm(dual_star) <= radius
    optimum = 1 - b @ dual_star
    assert np.exp(-c).sum() - optimum <= gap_bound
    answer = solve_entropy(
        a,
        b,
        c,
        gamma=1.0,
        certificate=[1, 1, 0, 0],
        feasible=np.outer(b[:2], b[2:]).ravel(),
        blocks=[[0, 1], [2, 3]],
        radius=radius,
        gap_bound=gap_bound,
        epsilon=epsilon,
        delta=0.1,
        seed=42,
    )
    plan = answer.response.reshape(2, 2)
    print("Block updates", answer.steps, "maximum balance error", answer.residual)
    print("OD probabilities\n", plan)
    if not answer.schedule_complete or answer.sum_exp - optimum > epsilon:
        raise ArithmeticError("the schedule or accuracy check failed")
    np.testing.assert_allclose(plan, distribute(c.reshape(2, 2), b[:2], b[2:]), atol=1e-7)


if __name__ == "__main__":
    main()
