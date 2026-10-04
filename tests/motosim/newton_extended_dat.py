"""Diagnostic DAT support for cloth triangles, convex boxes and a z=0 plane.

This host implementation preserves native Newton force/AL solves. It is not a
performance implementation or a general-purpose collision detector.
"""

import numpy as np
import newton
from scipy.spatial.transform import Rotation, Slerp


def corners(pose, points):
    return points @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]


def separate(triangles, pose, half):
    """Return box-to-triangle separating unit normals and interval bounds."""
    R = Rotation.from_quat(pose[3:]).as_matrix()
    edges = np.roll(triangles, -1, axis=1) - triangles
    normal = np.cross(edges[:, 0], edges[:, 1])[:, None]
    axes = np.concatenate(
        [
            np.broadcast_to(R.T, (len(triangles), 3, 3)),
            normal,
            np.cross(edges[:, :, None, :], R.T[None, None, :, :]).reshape(-1, 9, 3),
        ],
        axis=1,
    )
    lengths = np.linalg.norm(axes, axis=2)
    axes /= np.maximum(lengths[:, :, None], 1e-30)
    projections = np.einsum("tvc,tac->tav", triangles, axes)
    lo, hi = projections.min(2), projections.max(2)
    center = axes @ pose[:3]
    radius = np.abs(axes @ R) @ half
    forward, backward = lo - center - radius, center - radius - hi
    reverse = backward > forward
    gaps = np.maximum(forward, backward)
    gaps[lengths < 1e-12] = -np.inf
    index = gaps.argmax(1)
    rows = np.arange(len(index))
    n = axes[rows, index] * np.where(reverse[rows, index], -1, 1)[:, None]
    triangle_lo = (triangles * n[:, None]).sum(2).min(1)
    box_hi = n @ pose[:3] + np.abs(n @ R) @ half
    return n, box_hi, triangle_lo


def box_separation(p0, p1, h0, h1):
    r0, r1 = [Rotation.from_quat(p[3:]).as_matrix() for p in (p0, p1)]
    axes = np.concatenate(
        [r0.T, r1.T, np.cross(r0.T[:, None], r1.T[None]).reshape(-1, 3)]
    )
    length = np.linalg.norm(axes, axis=1)
    axes = axes[length > 1e-12] / length[length > 1e-12, None]
    axes *= np.where(axes @ (p1[:3] - p0[:3]) < 0, -1, 1)[:, None]
    hi = axes @ p0[:3] + np.abs(axes @ r0) @ h0
    lo = axes @ p1[:3] - np.abs(axes @ r1) @ h1
    i = np.argmax(lo - hi)
    return axes[i], hi[i], lo[i]


def fractions(budget, linear, quadratic):
    """Safe interval for linear*t + quadratic*t^2 <= budget, quadratic >= 0."""
    budget = np.maximum(budget, 0)
    out = np.ones_like(budget)
    active = linear + quadratic > budget
    flat = active & (quadratic < 1e-20)
    out[flat] = budget[flat] / linear[flat]
    curved = active & ~flat
    b, v, a = budget[curved], linear[curved], quadratic[curved]
    root = np.sqrt(v * v + 4 * a * b)
    result = np.empty_like(b)
    positive = v >= 0
    result[positive] = (
        2 * b[positive] / np.maximum(root[positive] + v[positive], 1e-300)
    )
    result[~positive] = (root[~positive] - v[~positive]) / (2 * a[~positive])
    out[curved] = result
    return np.clip(out, 0, 1)


class ExtendedDAT(newton.solvers.SolverVBD):
    """Native local solve with additional geometric candidate acceptance."""

    def configure_dat(self, source):
        self.dat_tri = source.data["tri_indices"]
        self.dat_points = [b.points.astype(float) for b in source.bodies]
        self.dat_half = [np.ptp(p, axis=0) * 0.5 for p in self.dat_points]
        self.dat_stats = dict(
            particle_calls=0,
            rigid_calls=0,
            particle_min_alpha=1.0,
            rigid_min_alpha=1.0,
            zero_particle_factors=0,
            min_start_gap_m=float("inf"),
        )
        self.dat_state = None

    def step(self, state_in, state_out, control, contacts, dt):
        self.dat_state = state_in
        return super().step(state_in, state_out, control, contacts, dt)

    def check_gap(self, gap):
        value = float(np.min(gap))
        self.dat_stats["min_start_gap_m"] = min(
            self.dat_stats["min_start_gap_m"], value
        )
        if value < -2e-8:
            raise RuntimeError(
                f"Extended DAT infeasible starting geometry: {value:.9g} m"
            )

    def _rigid_candidate_start(self, state):
        self.dat_old_pose = state.body_q.numpy().astype(float)

    def _rigid_candidate_accept(self, state):
        old = self.dat_old_pose
        target = state.body_q.numpy().astype(float)
        q = state.particle_q.numpy().astype(float)
        triangles = q[self.dat_tri]
        planes = []
        for i in range(len(old)):
            normals, box_hi, tri_lo = separate(triangles, old[i], self.dat_half[i])
            gap = tri_lo - box_hi
            self.check_gap(gap)
            # n*x <= box_hi + .9*gap; static cloth stays above tri_lo.
            planes.append([normals, box_hi + 0.9 * np.maximum(gap, 0)])
        n, hi, lo = box_separation(old[0], old[1], *self.dat_half)
        self.check_gap(np.array([lo - hi]))
        budget = 0.45 * max(lo - hi, 0)
        for i, normal, bound in [(0, n, hi + budget), (1, -n, -lo + budget)]:
            planes[i][0] = np.vstack([planes[i][0], normal, [0.0, 0.0, -1.0]])
            planes[i][1] = np.r_[planes[i][1], bound, 0.0]
        for i, (normals, bounds) in enumerate(planes):
            if np.array_equal(old[i], target[i]):
                continue
            r0, r1 = [Rotation.from_quat(p[3:]) for p in (old[i], target[i])]
            omega = (r1 * r0.inv()).as_rotvec()
            offsets = self.dat_points[i] @ r0.as_matrix().T
            vertices = offsets + old[i, :3]
            budget = bounds[:, None] - normals @ vertices.T
            self.check_gap(budget)
            velocity = target[i, :3] - old[i, :3] + np.cross(omega, offsets)
            linear = normals @ velocity.T
            # Taylor remainder of each corner's rotation curve, valid on [0,1].
            quadratic = np.broadcast_to(
                0.5 * np.dot(omega, omega) * np.linalg.norm(offsets, axis=1),
                budget.shape,
            )
            alpha = float(fractions(budget, linear, quadratic).min())
            self.dat_stats["rigid_min_alpha"] = min(
                self.dat_stats["rigid_min_alpha"], alpha
            )
            target[i, :3] = old[i, :3] + alpha * (target[i, :3] - old[i, :3])
            if alpha < 1:
                target[i, 3:] = Slerp(
                    [0.0, 1.0], Rotation.from_quat([old[i, 3:], target[i, 3:]])
                )([alpha]).as_quat()[0]
        state.body_q.assign(target.astype(np.float32))
        self.dat_stats["rigid_calls"] += 1

    def _penetration_free_truncation(self, particle_q_out=None):
        super()._penetration_free_truncation(particle_q_out)
        origin = self.pos_prev_collision_detection.numpy().astype(float)
        displacement = self.particle_displacements.numpy().astype(float)
        pose = self.dat_state.body_q.numpy().astype(float)
        triangles = origin[self.dat_tri]
        factors = np.ones(len(origin))
        for i in range(len(pose)):
            normal, hi, lo = separate(triangles, pose[i], self.dat_half[i])
            self.check_gap(lo - hi)
            bounds = hi + 0.1 * np.maximum(lo - hi, 0)
            budget = np.sum(triangles * normal[:, None], axis=2) - bounds[:, None]
            closing = -np.sum(displacement[self.dat_tri] * normal[:, None], axis=2)
            f = fractions(budget, closing, np.zeros_like(budget))
            np.minimum.at(factors, self.dat_tri.ravel(), f.ravel())
        self.check_gap(origin[:, 2])
        factors = np.minimum(
            factors, fractions(origin[:, 2], -displacement[:, 2], np.zeros(len(origin)))
        )
        accepted = (origin + factors[:, None] * displacement).astype(np.float32)
        self.particle_displacements.assign((accepted - origin).astype(np.float32))
        if particle_q_out is not None:
            particle_q_out.assign(accepted)
        self.dat_stats["particle_calls"] += 1
        self.dat_stats["particle_min_alpha"] = min(
            self.dat_stats["particle_min_alpha"], float(factors.min())
        )
        self.dat_stats["zero_particle_factors"] += int((factors == 0).sum())
