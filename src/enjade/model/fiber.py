"""Fiber reinforced membranes, folded panels and a triangular section rod."""

from dataclasses import dataclass

import numpy as np

from enjade.common import runtime as gpu
from enjade.model.materials import ShellMaterial
from enjade.model.mesh import tensor


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-12)):
        raise ValueError("Degenerate direction or cross section")
    return x / length


@dataclass(frozen=True, kw_only=True)
class FiberMaterial(ShellMaterial):
    """Shell matrix plus orthogonal fibers. Extra moduli are in Pa."""

    longitudinal: float = 5e6
    transverse: float = 1e6

    def __post_init__(self):
        super().__post_init__()
        if not all(
            np.isfinite(k) and k >= 0 for k in (self.longitudinal, self.transverse)
        ):
            raise ValueError("Fiber moduli must be finite and nonnegative")

    def create_model(self, vertices, faces, *, direction, scores=(), **kwargs):
        """Project a 3-vector or one per rest triangle onto the sheet."""
        model = super().create_model(vertices, faces, **kwargs)
        data = model.data
        q = model.rest.numpy().astype(np.float64)
        tri = q[data.tri_indices.numpy()]
        direction = gpu.host_array(direction, np.float64)
        if direction.shape not in ((3,), (len(tri), 3)):
            raise ValueError("Expected one fiber direction or one per triangle")
        # Rotate the material frame without changing the reference metric.
        # Columns of Ds @ Dm^-1 are the native orthonormal rest basis.
        pose = data.tri_poses.numpy().astype(np.float64)
        basis = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1) @ pose
        axis = _unit(
            np.einsum("nji,nj->ni", basis, np.broadcast_to(direction, tri[:, 0].shape))
        )
        rotation = np.stack((axis, np.column_stack((-axis[:, 1], axis[:, 0]))), axis=2)
        data.tri_poses = tensor(pose @ rotation, gpu.float32)
        materials = data.tri_materials.numpy()
        materials[:, 3:] = (
            np.array([self.longitudinal, self.transverse]) * self.thickness
        )
        data.tri_materials = tensor(materials, gpu.float32)
        if len(scores):
            # User-specified score segments are keyed by their endpoint IDs.
            # Apply before preparing the solver so damping, reset and cuts
            # all see the same manufactured crease.
            edges = data.edge_indices.numpy()
            interior = {
                tuple(sorted(row[2:])): i for i, row in enumerate(edges) if row[1] >= 0
            }
            bend = data.edge_bending_properties.numpy()
            seen = set()
            for a, b, factor in scores:
                key = tuple(sorted((a, b)))
                if key not in interior or key in seen or not 0 <= factor <= 1:
                    raise ValueError(
                        "Score each interior edge once with a factor in [0,1]"
                    )
                bend[interior[key]] *= factor
                seen.add(key)
            data.edge_bending_properties = tensor(bend, gpu.float32)
        model.validate()
        return model

    def box(self, size, *, origin=(0, 0, 0), divisions=4, closed=False, **kwargs):
        """Build a folded carton with welded panel seams, open at +Z by default."""
        size = np.asarray(size, dtype=float)
        origin = np.asarray(origin, dtype=float)
        if (
            size.shape != (3,)
            or not np.all(np.isfinite(size) & (size > 0))
            or origin.shape != (3,)
        ):
            raise ValueError("Expected positive xyz size and xyz origin")
        if not isinstance(divisions, int) or divisions < 1:
            raise ValueError("Expected positive subdivisions")
        n = divisions
        # Opposite sides swap panel axes to preserve outward winding.
        i, j = np.indices((n, n)).reshape(2, -1, 1)
        u, v = i + [0, 1, 1, 0], j + [0, 0, 1, 1]
        panels, warp = [], []
        for normal in range(3):
            for side in (0, n):
                if normal == 2 and side and not closed:
                    continue
                a, b = (u, v) if side else (v, u)
                xyz = np.stack((np.full_like(u, side), a, b), axis=-1)
                panels.append(np.roll(xyz, normal, axis=-1))
                warp.append(0 if normal == 2 else 2)
        # Weld seams in first-appearance order so pins and score IDs stay stable.
        keys = np.concatenate(panels).reshape(-1, 3)
        _, first, index = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        order = first.argsort()
        vertices = origin + keys[first[order]] * (size / n)
        quads = order.argsort()[index.reshape(-1, 4)]
        triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        directions = np.repeat(np.eye(3)[warp], 2 * n * n, axis=0)
        return self.create_model(vertices, triangles, direction=directions, **kwargs)


@dataclass(frozen=True, kw_only=True)
class RodMaterial:
    """Compliant cross-section rod with axial fibers and a shear-bearing skin.

    A centerline sample owns three material points. Their centroid and two
    section edges define a discrete frame. Relative rotations stretch opposite
    fibers in bending and shear the side panels in twist.
    """

    radius: float = 0.004
    young: float = 2e6
    shear: float = 2e5
    density: float = 750.0

    def __post_init__(self):
        if not all(
            np.isfinite(k) and k > 0
            for k in (self.radius, self.young, self.shear, self.density)
        ):
            raise ValueError(
                "Rod radius, density and moduli must be finite and positive"
            )
        if self.young < 2 * self.shear:
            raise ValueError("The rod matrix requires young >= 2 * shear")

    def create_model(
        self,
        centerline,
        *,
        pinned=(),
        contact=None,
        planes=(),
        plasticity=None,
        name="rope",
    ):
        centers = gpu.host_array(centerline, np.float64)
        if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) < 2:
            raise ValueError("Expected at least two centerline samples")
        segments = np.diff(centers, axis=0)
        tangents = _unit(segments)
        from enjade.model.cosserat import _frames

        frames = _frames(centers, tolerance=np.nextafter(1e-12, np.inf))
        angles = (2 * np.pi / 3) * np.arange(3)
        # The shell sections start a quarter turn from the Cosserat frame.
        offsets = (np.cos(angles)[None, :, None] * frames[:, None, :, 1]
                   - np.sin(angles)[None, :, None] * frames[:, None, :, 0])
        q = (centers[:, None, :] + self.radius * offsets).reshape(-1, 3)
        faces, directions = [], []
        for i, tangent in enumerate(tangents):
            for k in range(3):
                a, b = 3 * i + k, 3 * i + (k + 1) % 3
                if (q[a + 3] - q[a]) @ tangent <= 0:
                    raise ValueError("Rod bend is too tight for this radius")
                faces.extend(((a, b, b + 3), (a, b + 3, a + 3)))
                directions.extend((tangent, tangent))
        end = len(q) - 3
        faces.extend(((0, 2, 1), (end, end + 1, end + 2)))
        directions.extend((q[1] - q[0], q[end + 1] - q[end]))
        indices = np.asarray(pinned)
        if indices.ndim != 1 or (
            indices.size
            and (
                indices.dtype.kind not in "iu"
                or indices.min() < 0
                or indices.max() >= len(centers)
            )
        ):
            raise ValueError("Pinned sections must be valid integer indices")
        pins = (3 * indices.astype(np.int32)[:, None] + np.arange(3)).ravel()
        area = np.pi * self.radius**2
        thickness = area / (3 * np.sqrt(3) * self.radius)
        material = FiberMaterial(
            young=2 * self.shear,
            poisson=0.0,
            density=self.density,
            thickness=thickness,
            longitudinal=self.young - 2 * self.shear,
            transverse=self.young,
            bending_modulus=self.shear * thickness**3 / 6,
        )
        model = material.create_model(
            q,
            faces,
            direction=directions,
            pinned_vertices=pins,
            contact=contact,
            planes=planes,
            name=name,
            plasticity=plasticity,
        )
        # Lump the line mass, independent of cap area and curvature.
        mass = np.zeros(len(centers))
        half = 0.5 * self.density * area * np.linalg.norm(segments, axis=1)
        mass[:-1] += half
        mass[1:] += half
        model.data.particle_mass = tensor(np.repeat(mass / 3, 3), gpu.float32)
        model.validate()
        return model

    @staticmethod
    def centerline(vertices):
        """Recover centerline positions from vertices in public order."""
        return gpu.host_array(vertices).reshape(-1, 3, 3).mean(axis=1)
