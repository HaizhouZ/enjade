"""Float64 element reference, built by deformation-space pullback."""

import numpy as np


def element(data, q, old, dt, kind, e):
    key = ("tri_indices", "edge_indices", "tet_indices")[kind]
    ids = data[key][e]
    degree = len(ids)
    if np.any(ids < 0):
        return np.zeros(degree * 3), np.zeros((degree * 3, degree * 3))
    x, prev = q[ids].astype(float), old[ids].astype(float)
    if kind == 1:
        stiff, damp = data["edge_bending_properties"][e]
        if stiff <= 0:
            return np.zeros(12), np.zeros((12, 12))

        def geometry(x):
            a, b, c, d, edge = (
                x[2] - x[0],
                x[3] - x[0],
                x[3] - x[1],
                x[2] - x[1],
                x[3] - x[2],
            )
            n1, n2 = np.cross(a, b), np.cross(c, d)
            l1, l2, le = np.linalg.norm(n1), np.linalg.norm(n2), np.linalg.norm(edge)
            if min(l1, l2, le) < 1e-6:
                return 0.0, np.zeros(12), False
            n1, n2, eh = n1 / l1, n2 / l2, edge / le
            g = np.array(
                [
                    -le * n1 / l1,
                    -le * n2 / l2,
                    n1 * np.dot(eh, b) / l1 + n2 * np.dot(eh, c) / l2,
                    -n1 * np.dot(eh, a) / l1 - n2 * np.dot(eh, d) / l2,
                ]
            )
            return (
                np.arctan2(np.dot(np.cross(n1, n2), eh), np.dot(n1, n2)),
                g.ravel(),
                True,
            )

        theta, g, valid = geometry(x)
        theta0, _, valid0 = geometry(prev)
        if not valid:
            return np.zeros(12), np.zeros((12, 12))
        length = data["edge_rest_length"][e]
        fc = -stiff * length * (theta - data["edge_rest_angle"][e])
        hc = stiff * length
        if damp > 0 and valid0:
            delta = (theta - theta0 + np.pi) % (2 * np.pi) - np.pi
            fc -= damp * length * delta / dt
            hc += damp * length / dt
        return fc * g, hc * np.outer(g, g)
    dim = 2 if kind == 0 else 3
    pose = data["tri_poses" if kind == 0 else "tet_poses"][e].astype(float)
    mu, lam, damp = data["tri_materials" if kind == 0 else "tet_materials"][e][
        :3
    ].astype(float)
    if mu <= 0 and lam <= 0:
        return np.zeros(degree * 3), np.zeros((degree * 3, degree * 3))
    shape = np.vstack([-pose.sum(axis=0), pose])
    f = (x[1:] - x[0]).T @ pose
    fp = (prev[1:] - prev[0]).T @ pose
    ln = lam + mu
    alpha = 1 + mu / np.copysign(max(abs(ln), 1e-6), ln)
    if kind == 0:
        a, b = f.T
        aa, bb, ab = a @ a, b @ b, a @ b
        J = np.sqrt(max(aa * bb - ab * ab, 1e-20))
        g = np.r_[(a * bb - b * ab) / J, (b * aa - a * ab) / J]
        s = ln * (J - alpha)
        hj = np.empty((6, 6))
        hj[:3, :3] = (bb * np.eye(3) - np.outer(b, b) - np.outer(g[:3], g[:3])) / J
        hj[3:, 3:] = (aa * np.eye(3) - np.outer(a, a) - np.outer(g[3:], g[3:])) / J
        hj[:3, 3:] = (
            2 * np.outer(a, b)
            - np.outer(b, a)
            - ab * np.eye(3)
            - np.outer(g[:3], g[3:])
        ) / J
        hj[3:, :3] = hj[:3, 3:].T
        h = mu * np.eye(6) + ln * np.outer(g, g) + max(s, 0) * hj
        measure = float(data["tri_areas"][e])
    else:
        g = np.array(
            [
                np.cross(f[:, 1], f[:, 2]),
                np.cross(f[:, 2], f[:, 0]),
                np.cross(f[:, 0], f[:, 1]),
            ]
        ).ravel()
        J = f[:, 0] @ g[:3]
        s = ln * (J - alpha)
        h = mu * np.eye(9) + ln * np.outer(g, g)
        measure = 1 / (6 * np.linalg.det(pose))
    p = mu * f.T.ravel() + s * g
    if damp > 0:
        for i in range(dim):
            for j in range(i, dim):
                grad = np.zeros((dim, 3))
                grad[i] += f[:, j]
                grad[j] += f[:, i]
                grad = grad.ravel()
                weight = 1 if i == j else 2
                rate = (f[:, i] @ f[:, j] - fp[:, i] @ fp[:, j]) / dt
                p += damp * weight * rate * grad
                h += damp * weight / dt * np.outer(grad, grad)
    B = np.kron(shape.T, np.eye(3))
    return -measure * B.T @ p, measure * B.T @ h @ B
