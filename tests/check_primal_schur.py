"""Offline algebra oracle; no change to the selected nonlinear formulation."""
import numpy as np

from vertex_lab.solver.coupled_contact import primal_schur


def main():
    rng = np.random.default_rng(812)
    for count in (0, 1, 12, 40):
        n = 18
        z = rng.normal(size=(n, n))
        bulk = z.T @ z + np.eye(n)
        jacobian = rng.normal(size=(count, n))
        weights = rng.uniform(0, 2, count)
        weights[::3] = 0
        diagonal = rng.uniform(.2, 3, count)
        rhs, target = rng.normal(size=n), rng.normal(size=count)
        uj = weights[:, None] * jacobian
        coupled = np.block([[bulk, -uj.T], [uj, np.diag(diagonal)]])
        expected = np.linalg.solve(coupled, np.r_[rhs, target])
        calls = []

        def exact(matrix, vector):
            calls.append((matrix, vector))
            return np.linalg.solve(matrix, vector)

        x, p = primal_schur(bulk, rhs, jacobian, weights, diagonal, target, exact)
        assert len(calls) == 1
        np.testing.assert_allclose(np.r_[x, p], expected, atol=2e-13, rtol=2e-12)
        matrix, vector = calls[0]
        # An arbitrary inexact iterate must retain precisely its primal residual.
        trial = x + rng.normal(size=n) * .01
        calls.clear()

        def inexact(matrix, vector):
            calls.append((matrix, vector))
            return trial

        x, p = primal_schur(bulk, rhs, jacobian, weights, diagonal, target, inexact)
        assert len(calls) == 1
        np.testing.assert_allclose(uj @ x + diagonal * p, target, atol=2e-13)
        np.testing.assert_allclose(bulk @ x - uj.T @ p - rhs,
                                   matrix @ x - vector, atol=2e-13, rtol=2e-12)
    print('PASS: one solve, full coupled oracle, empty/inactive rows, inexact residual identity')


if __name__ == '__main__':
    main()
