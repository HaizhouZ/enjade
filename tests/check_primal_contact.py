"""Current-state primal contact: full-system oracle and no bulk inverse."""
import numpy as np
import vertex_lab.solver.coupled_contact as contact


def main():
    def forbidden(*args, **kwargs):
        raise AssertionError('Bulk factorization/solve reached primal contact')

    contact.cho_factor = contact.cho_solve = forbidden
    rng = np.random.default_rng(221)
    dt = np.float32(.01)
    for count in (0, 1, 4):
        n = 12
        z = rng.normal(size=(n, n)).astype(np.float32)
        bulk = z.T @ z + np.eye(n, dtype=np.float32)
        J = rng.normal(size=(3*count, n)).astype(np.float32)
        gap = np.zeros((count, 3), np.float32)
        gap[:, 0] = np.linspace(-.002, .001, count)
        lam = np.zeros_like(gap)
        lam[:, 0] = np.arange(count, dtype=np.float32)
        mu = np.zeros(count, np.float32)
        rhs = rng.normal(size=n).astype(np.float32)*np.float32(.001)
        scale = np.maximum(np.einsum('ij,j,ij->i', J, 1/np.diag(bulk), J),
                           np.float32(1e-12)).reshape(-1, 3)
        w, c, h = contact.fb_at_state(gap, scale, lam, mu, dt)
        D = np.float32(1.01)*c.ravel()+np.float32(.01)*w.ravel()**2*scale.ravel()
        t = h.ravel()-w.ravel()*gap.ravel()+dt*dt*D*lam.ravel()
        A = w.ravel()[:, None]*J
        omega, diagonal, target = contact.primal_contact_coefficients(gap, scale, lam, mu, dt)
        np.testing.assert_array_equal(omega, w)
        np.testing.assert_allclose(diagonal, D, rtol=2e-7)
        np.testing.assert_allclose(target, t, rtol=2e-7)
        # Per-contact 3x3 contributions reproduce the full primal Schur terms.
        row_J = J.reshape(count, 3, n)
        curvature = (w.ravel()**2/D).reshape(count, 3)
        row_force = (w.ravel()*t/D).reshape(count, 3)
        local_matrix = bulk+np.einsum('mai,ma,maj->ij', row_J, curvature, row_J)
        local_rhs = rhs+np.einsum('mai,ma->i', row_J, row_force)
        # FP64 oracle is offline only; the tested solve and assembly are FP32.
        full = np.block([[bulk, -A.T], [A, np.diag(D)]]).astype(float)
        expected = np.linalg.solve(full, np.r_[rhs, t].astype(float))
        calls = []

        def solve(matrix, vector):
            assert matrix.dtype == vector.dtype == np.float32
            np.testing.assert_allclose(matrix, local_matrix, atol=2e-5, rtol=2e-6)
            np.testing.assert_allclose(vector, local_rhs, atol=2e-8, rtol=2e-6)
            calls.append(1)
            return np.linalg.solve(matrix, vector)

        dx, force, out, weights, error = contact.primal_contact(
            bulk, rhs, J, gap, lam, mu, dt, solve)
        assert len(calls) == 1
        assert dx.dtype == force.dtype == out.dtype == weights.dtype == np.float32
        np.testing.assert_allclose(dx, expected[:n], atol=3e-8, rtol=1e-4)
        projected = expected[n:].reshape(-1, 3).copy()
        contact.disk(projected, mu)
        np.testing.assert_allclose((dt*dt*out).ravel(), projected.ravel(), atol=3e-8, rtol=1e-4)
        # Clip is deliberately not followed by a global displacement recovery.
        np.testing.assert_allclose(bulk@dx-rhs-J.T@force.ravel(),
                                   A.T@(expected[n:]-projected.ravel()), atol=3e-8)
        expected_error = abs(A@expected[:n]+D*projected.ravel()-t).max(initial=0)
        np.testing.assert_allclose(error, expected_error, atol=3e-8)
        # Refactoring the reference preparation must preserve its coefficient law.
        W = np.diag(scale.ravel())
        old_weights = np.ones_like(lam)
        prepared = (gap.ravel()+dt*dt*(W@(old_weights*lam).ravel())).reshape(-1, 3)
        old = contact.fb_coefficients(W, gap.ravel(), lam, old_weights, mu, dt)
        new = contact.fb_at_state(prepared, scale, lam, mu, dt)
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)
    print('PASS: FP32, one solve, no bulk inverse, full coupled oracle, shared FB law')


if __name__ == '__main__':
    main()
