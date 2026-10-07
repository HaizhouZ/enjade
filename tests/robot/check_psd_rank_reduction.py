"""Check the rank reduction against a full spectral projection in FP64."""

from check_library_psd import exact
import numpy as np


def project(h, absolute=False):
    e, v = np.linalg.eigh(h)
    return (v * (abs(e) if absolute else np.maximum(e, 0))) @ v.T


def rank_projection(f, c, mu=2.0, lam=3.0, absolute=False):
    j = np.linalg.norm(np.cross(f[:, 0], f[:, 1]))
    n = np.cross(f[:, 0], f[:, 1]) / j
    pt = np.eye(3) - np.outer(n, n)
    p6 = np.kron(np.eye(2), pt)
    cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    k = np.block([[np.zeros((3, 3)), -cross], [cross, np.zeros((3, 3))]])
    gram = c.T @ c
    ln = mu + lam
    s = ln * (j - 1) - mu
    h0 = mu * np.kron(gram, pt) + s * np.linalg.det(c) * k
    mid = mu * np.trace(gram) / 2
    r = np.sqrt(
        mu**2 * ((gram[0, 0] - gram[1, 1]) ** 2 / 4 + gram[0, 1] ** 2)
        + (s * np.linalg.det(c)) ** 2
    )
    hi, lo = mid + r, mid - r
    fun = abs if absolute else lambda x: max(0, x)
    phi, plo = fun(hi), fun(lo)
    slope = (phi - plo) / max(2 * r, 1e-30)
    hp = (phi + plo) / 2 * p6 + slope * (h0 - mid * p6)
    gj = np.r_[np.cross(f[:, 1], n), np.cross(n, f[:, 0])]
    g = np.kron(c.T, np.eye(3)) @ gj
    gh = 0.5 * (g + (h0 @ g - mid * g) / max(r, 1e-30))
    gl = g - gh
    a, b = np.linalg.norm(gh), np.linalg.norm(gl)
    u = np.stack((gh / max(a, 1e-30), gl / max(b, 1e-30)), axis=1)
    small = np.array([[hi + ln * a * a, ln * a * b], [ln * a * b, lo + ln * b * b]])
    hp += u @ (project(small, absolute) - np.diag([phi, plo])) @ u.T
    metric = f.T @ f
    cof = np.array([[metric[1, 1], -metric[0, 1]], [-metric[0, 1], metric[0, 0]]])
    hn = c.T @ (mu * np.eye(2) + s / j * cof) @ c
    hp += np.kron(project(hn, absolute), np.outer(n, n))
    return hp


def main():
    rng = np.random.default_rng(628)
    maximum = 0
    for i in range(2000):
        f = rng.normal(size=(3, 2)) * 10 ** rng.uniform(-1, 1)
        c = rng.normal(size=(2, 2))
        if abs(np.linalg.det(c)) < 0.1:
            continue
        for absolute in [False, True]:
            h, _ = exact(f)
            b = np.kron(c, np.eye(3))
            expected = project(b.T @ h @ b, absolute)
            result = rank_projection(f, c, absolute=absolute)
            error = np.linalg.norm(result - expected) / max(np.linalg.norm(expected), 1)
            maximum = max(maximum, error)
            assert error < 1e-10, (i, error)
    print("rank reduction reference max relative error", maximum)


if __name__ == "__main__":
    main()
