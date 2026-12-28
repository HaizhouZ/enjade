"""Discrete Cosserat rod with independent nodal frames (SI, host geometry and diagnostics).

A segment uses the geodesic midpoint frame for shear/extension and the
relative rotation logarithm for bending/twist. Left increments are world
vectors. See docs/math/cosserat.md for conventions and limitations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .momentum import balance_split, opening_modes, strand_opening


def _exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def _log(R):
    return Rotation.from_matrix(R).as_rotvec()


def _apply(A, b):
    return (A @ b[..., None])[..., 0]


def _T(A):
    return A.swapaxes(-1, -2)


def _frames(line, *, tolerance=1e-7):
    tangent = np.diff(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    axis = np.vstack([tangent[0], tangent[:-1] + tangent[1:], tangent[-1]])
    norm = np.linalg.norm(axis, axis=1)
    if (norm < tolerance).any():
        raise ValueError("Adjacent rod edges reverse direction")
    axis /= norm[:, None]
    t = axis[0]
    u = np.eye(3)[np.argmin(abs(t))]
    frames = []
    for z in axis:
        # Parallel transport by the minimal rotation carrying t to z.
        if 1 + t @ z < 1e-8:
            raise ValueError("Ambiguous section orientation")
        u = u - (u @ z) * (t + z) / (1 + t @ z)
        u -= z * (u @ z)
        u /= np.linalg.norm(u)
        frames.append(np.column_stack((u, np.cross(z, u), z)))
        t = z
    return np.array(frames)


def _strain(x, R, length):
    """Compute section strains for rest geometry, diagnostics and cutting."""
    left = R[:-1]
    phi = _log(_T(left) @ R[1:])
    if np.any(np.linalg.norm(phi, axis=1) >= np.pi - 1e-7):
        raise ValueError("Relative section rotation reached pi. Refine the rod.")
    half = _exp(0.5 * phi)
    mid_t = _T(left @ half)
    e = np.diff(x, axis=0)
    return np.column_stack((_apply(mid_t, e), phi)) / length[:, None]


def _vectors(value, shape):
    a = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite rod load or acceleration")
    return a


@dataclass(frozen=True, kw_only=True)
class CosseratMaterial:
    """Solid circular section. Optional plastic limits use m^-1 for rotations."""

    radius: float = 0.004
    young: float = 2e6
    shear: float = 7.5e5
    density: float = 750.0
    shear_factor: float = 0.9
    yield_strain: float | None = None
    yield_curvature: float | None = None
    yield_twist: float | None = None

    def __post_init__(self):
        for key, v in vars(self).items():
            if key.startswith("yield_") and v is None:
                continue
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{key} must be positive and finite")

    def create_rod(self, centerline, *, pinned=(), frames=None):
        return CosseratRod(centerline, material=self, pinned=pinned, frames=frames)


class CosseratRod:
    """One world. R[i] maps local section axes to world space, with axis 2 axial."""

    def __init__(self, centerline, *, material=None, pinned=(), frames=None):
        x = np.array(centerline, dtype=float, copy=True)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("Expected at least two finite 3D positions")
        self.length = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if np.any(self.length < 1e-10):
            raise ValueError("Repeated rod node")
        R = _frames(x) if frames is None else np.array(frames, dtype=float, copy=True)
        if (
            R.shape != (len(x), 3, 3)
            or not np.allclose(_T(R) @ R, np.eye(3), atol=1e-7)
            or not np.allclose(np.linalg.det(R), 1)
        ):
            raise ValueError("Expected a proper orthonormal frame per node")
        ids = np.asarray(pinned)
        if ids.ndim != 1 or (
            ids.size
            and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(x))
        ):
            raise ValueError("Invalid pinned sections")
        self.pinned = np.zeros(len(x), bool)
        self.pinned[ids.astype(int)] = True
        self.material = m = material or CosseratMaterial()
        A = np.pi * m.radius**2
        I = A * m.radius**2 / 4
        GA = m.shear_factor * m.shear * A
        self.stiffness = np.array(
            [GA, GA, m.young * A, m.young * I, m.young * I, 2 * m.shear * I]
        )
        self.mass = (
            0.5 * m.density * A * (np.r_[self.length, 0] + np.r_[0, self.length])
        )
        self.inertia = self.mass[:, None] * (I / A) * np.array([1.0, 1.0, 2.0])
        self._initial = x, R, _strain(x, R, self.length)
        self.reset()

    def reset(self):
        self.x, self.R, self.rest = (a.copy() for a in self._initial)
        self.v = np.zeros_like(self.x)
        self.omega = np.zeros_like(self.x)

    def strain(self):
        """Elastic shear x/y, extension, curvature x/y and twist density."""
        return _strain(self.x, self.R, self.length) - self.rest

    def energy(self):
        return 0.5 * np.sum(self.length[:, None] * self.stiffness * self.strain() ** 2)

    def _split(self, edge, fraction=0.5, *, gap=0.0):
        """Return two independently simulatable strands at the current state.

        The cut creates coincident sections before opening the optional gap.
        The gap displaces free nodes only. The section on either side retains
        the parent elastic strain. Preserve the mass center and both linear
        and angular momentum, including the spin of the section frames.
        """
        if (
            not isinstance(edge, (int, np.integer))
            or not 0 <= edge < len(self.length)
            or not 0 <= fraction <= 1
            or not np.isfinite(gap)
            or gap < 0
        ):
            raise ValueError("Invalid rod cut")
        split = edge + fraction
        if not 0 < split < len(self.length):
            raise ValueError("Cannot cut an endpoint")
        t = fraction

        def interpolate(a):
            return (1 - t) * a[edge] + t * a[edge + 1]

        rot = self.R[edge] @ _exp(t * _log(self.R[edge].T @ self.R[edge + 1]))
        tangent = rot[:, 2]
        elastic = self.strain()
        parts = []
        for side in (0, 1):
            ids = (
                np.arange(int(np.ceil(split)))
                if not side
                else np.arange(int(np.floor(split)) + 1, len(self.x))
            )

            def insert(a, b, side=side):
                return np.insert(a, len(a) if not side else 0, b, axis=0)

            R = insert(self.R[ids], rot)
            x = insert(self.x[ids], interpolate(self.x))
            pin = insert(
                self.pinned[ids],
                self.pinned[edge]
                if not t
                else self.pinned[edge + 1]
                if t == 1
                else False,
            )
            if not side:
                lengths = (
                    np.r_[self.length[:edge], self.length[edge] * t]
                    if t
                    else self.length[:edge]
                )
            else:
                lengths = (
                    np.r_[self.length[edge] * (1 - t), self.length[edge + 1 :]]
                    if t < 1
                    else self.length[edge + 1 :]
                )
            strand = CosseratRod(
                x, material=self.material, frames=R, pinned=np.flatnonzero(pin)
            )
            scale = (np.r_[lengths, 0] + np.r_[0, lengths]) / (
                np.r_[strand.length, 0] + np.r_[0, strand.length]
            )
            strand.length = lengths.copy()
            strand.mass *= scale
            strand.inertia *= scale[:, None]
            strand.v = insert(self.v[ids], interpolate(self.v))
            strand.omega = insert(self.omega[ids], interpolate(self.omega))
            parts.append(strand)
        a, b = parts
        if gap:
            if a.pinned[-1] or b.pinned[0]:
                raise ValueError("Cannot open a gap through a pinned section")
            modes = np.zeros((len(a.x) + len(b.x), 2))
            modes[: len(a.x), 0] = strand_opening(a.length, a.pinned, True)
            modes[len(a.x) :, 1] = strand_opening(b.length, b.pinned, False)
            delta = opening_modes(modes, np.r_[a.mass, b.mass], gap)
            a.x += delta[: len(a.x), None] * tangent
            b.x += delta[len(a.x) :, None] * tangent
        for part, history in (
            (a, elastic[: len(a.length)]),
            (b, elastic[-len(b.length) :]),
        ):
            if gap and part.pinned.any():
                edges = np.diff(part.x, axis=0)
                original = np.diff(part._initial[0], axis=0)
                if np.any((edges * original).sum(1) <= 0):
                    raise ValueError("Rod opening reverses a clamped segment")
            # Re-evaluate the measure after opening to preserve elastic strain
            # even on a segment incident to a stationary clamp.
            part.rest = _strain(part.x, part.R, part.length) - history
            part._initial = part.x.copy(), part.R.copy(), part.rest.copy()
        self._balance_cut(a, b)
        return a, b

    def _world_inertia(self):
        return (self.R * self.inertia[:, None, :]) @ _T(self.R)

    def _balance_cut(self, a, b):
        velocity = np.vstack((a.v, b.v))
        omega = np.vstack((a.omega, b.omega))
        balance_split(
            self.x, np.vstack((a.x, b.x)), np.r_[a.mass, b.mass], velocity,
            np.repeat([0, 1], [len(a.x), len(b.x)]),
            free=~np.r_[a.pinned, b.pinned],
            parent_state=(self.mass, self.v),
            sections=(
                np.einsum("nij,nj->i", self._world_inertia(), self.omega),
                np.concatenate((a._world_inertia(), b._world_inertia())),
                omega,
            ),
        )
        a.v[:], b.v[:] = np.split(velocity, [len(a.x)])
        a.omega[:], b.omega[:] = np.split(omega, [len(a.x)])

    def fracture(self, critical_strain, *, gap=0.0):
        """Extreme-fiber tensile failure, including bending at the outer radius."""
        if not np.isfinite(critical_strain) or critical_strain <= 0:
            raise ValueError("Expected a positive tensile failure strain")
        value, edge = self._peak_tension()
        return self._split(edge, gap=gap) if value > critical_strain else None

    def _peak_tension(self):
        strain = self.strain()
        tension = strain[:, 2] + self.material.radius * np.linalg.norm(strain[:, 3:5], axis=1)
        edge = int(tension.argmax())
        return tension[edge], edge
