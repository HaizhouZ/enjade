"""Scene construction and per-world material ownership; no Newton/Warp dependency."""

import copy
import json
from dataclasses import asdict, dataclass, field

import numpy as np
from vertex_lab.common.runtime import Tensor

from vertex_lab.model.body_model import BodyModel


def array(x, width, dtype=np.float32):
    from vertex_lab.common import runtime as gpu
    from vertex_lab.model.preparation import tensor

    if isinstance(x, gpu.Tensor):
        return tensor(x, np.dtype(dtype).name).view(-1, width).clone()
    return np.asarray(x, dtype=dtype).reshape(-1, width).copy()


@dataclass
class ContactSettings:
    radius: float = 0.002
    margin: float = 0.01
    friction: float = 0.5
    damping: float = 0.0
    alpha: float = 0.95
    beta: float = 1e5
    gamma: float = 0.99
    stiffness: float = 1e3
    rest_exclusion: float = 0.0
    capacity: int = 0
    self_contact: bool = True
    # Negative values inherit the self-contact setting; native scene exports supply all four.
    plane_radius: float = -1.0
    plane_margin: float = -1.0
    plane_friction: float = -1.0
    plane_damping: float = -1.0
    plane_frozen: bool = False
    dat_epsilon: float = 1e-6
    dat_gamma: float = 0.9
    swept_prediction: bool = True
    reference_area: float = 0.0

    def validate(self):
        if not isinstance(self.capacity, (int, np.integer)):
            raise ValueError(
                "Contact capacity must be an integer; zero selects automatic sizing"
            )
        for key in ("plane_radius", "plane_margin", "plane_friction", "plane_damping"):
            if getattr(self, key) < 0 and getattr(self, key) != -1:
                raise ValueError(
                    "Plane coefficients must be nonnegative or -1 to inherit"
                )
        if not all(np.isfinite(value) for value in asdict(self).values()):
            raise ValueError("Contact settings must be finite")
        if self.dat_epsilon <= 0 or not 0 < self.dat_gamma <= 1:
            raise ValueError("Invalid DAT parameters")
        if not (
            0 <= self.radius <= self.margin
            and 0 <= self.alpha <= 1
            and 0 <= self.gamma <= 1
        ):
            raise ValueError("Require 0 <= radius <= margin and alpha/gamma in [0,1]")
        if (
            min(
                self.friction,
                self.damping,
                self.beta,
                self.rest_exclusion,
                self.reference_area,
            )
            < 0
            or self.stiffness <= 0
            or self.capacity < 0
        ):
            raise ValueError("Invalid contact coefficients/capacity")


@dataclass
class Model:
    rest: np.ndarray | Tensor
    data: dict[str, np.ndarray | Tensor]
    planes: np.ndarray | Tensor = field(
        default_factory=lambda: np.empty((0, 4), np.float32)
    )
    contact: ContactSettings = field(default_factory=ContactSettings)
    name: str = "world"
    length_unit: str = "m"
    bodies: list[BodyModel] = field(default_factory=list)
    joints: list = field(default_factory=list)

    @property
    def soft_vertex_count(self):
        return len(self.rest) - sum(len(b.points) for b in self.bodies)

    @property
    def surface_triangles(self):
        return self.data.get("surface_tri_indices", self.data["tri_indices"])

    @property
    def surface_edges(self):
        return self.data.get("surface_edge_indices", self.data["edge_indices"])

    @property
    def collision_triangles(self):
        from vertex_lab.model.preparation import collision_surfaces

        return collision_surfaces(self)[0]

    @property
    def collision_edges(self):
        from vertex_lab.model.preparation import collision_surfaces

        return collision_surfaces(self)[1]

    @property
    def analytic_collision(self):
        return any(b.primitives or b.convex_parts for b in self.bodies)

    @property
    def shape_proxies(self):
        from vertex_lab.model.primitive import geometry_routes

        return geometry_routes(self)[0]

    @property
    def collision_vertex_mask(self):
        """Topological exterior, intersected with explicit collision membership."""
        from vertex_lab.model.preparation import collision_mask

        return collision_mask(self)

    @property
    def contact_dofs(self):
        """Allocation scale includes rigid surface sampling, not only 6-DOF state."""
        from vertex_lab.model.preparation import contact_dofs

        return contact_dofs(self)

    @property
    def contact_capacity(self):
        return self.contact.capacity or (
            1 << (max(1024, 8 * self.contact_dofs) - 1).bit_length()
        )

    @property
    def search_capacity(self):
        return 1 << (max(32768, 32 * self.contact_dofs) - 1).bit_length()

    def with_bodies(self, bodies):
        """Append independent rigid surfaces; material topology stays unchanged."""
        if self.bodies:
            raise ValueError("Build the body list once from a model without bodies")
        result = self.clone()
        result.bodies = copy.deepcopy(list(bodies))
        if not result.bodies:
            return result
        offset = len(self.rest)
        from vertex_lab.common import runtime as gpu
        from vertex_lab.model.preparation import (
            body_points,
            concatenate,
            offset_indices,
            rigid_edges,
            tensor,
        )

        points = [tensor(self.rest, gpu.float32)]
        triangles = [self.data["tri_indices"]]
        edges = [self.data["edge_indices"]]
        owners = [gpu.full(offset, -1, dtype=gpu.int32)]
        for body_id, body in enumerate(result.bodies):
            if body.primitives or body.convex_parts:
                from vertex_lab.model.primitive import prepare_body_geometry

                prepare_body_geometry(body)
            body.validate()
            points.append(body_points(body))
            triangles.append(offset_indices(body.triangles, offset))
            edges.append(rigid_edges(body.triangles, offset))
            owners.append(gpu.full(len(body.points), body_id, dtype=gpu.int32))
            offset += len(body.points)
        result.rest = concatenate(points)
        result.data["surface_tri_indices"] = concatenate(triangles)
        result.data["surface_edge_indices"] = concatenate(edges)
        result.data["vertex_body"] = concatenate(owners)
        for key in ("particle_mass", "particle_flags"):
            result.data[key] = concatenate(
                [
                    tensor(result.data[key]),
                    gpu.zeros(
                        offset - len(self.rest), dtype=str(result.data[key].dtype)
                    ),
                ]
            )
        result.validate()
        return result

    def with_joints(self, joints):
        """Attach joints to the existing body list without changing geometry."""
        result = self.clone()
        result.joints = copy.deepcopy(list(joints))
        result.validate()
        return result

    @property
    def units_per_meter(self):
        if self.length_unit not in ("m", "cm"):
            raise ValueError("length_unit must be m or cm")
        return 100.0 if self.length_unit == "cm" else 1.0

    def to_length_unit(self, unit):
        """Return a physically equivalent model in kg, chosen length unit, seconds."""
        result = self.clone()
        result.length_unit = unit
        scale = result.units_per_meter / self.units_per_meter
        from vertex_lab.model.preparation import scale as scale_array, scale_planes

        result.rest = scale_array(result.rest, scale)
        result.planes = scale_planes(result.planes, scale)
        for body in result.bodies:
            body.rescale(scale)
        for joint in result.joints:
            joint.rescale(scale)
        for key, power in {
            "tri_poses": -1,
            "tet_poses": -1,
            "tri_areas": 2,
            "tet_materials": -1,
            "edge_rest_length": 1,
            "edge_bending_properties": 1,
        }.items():
            result.data[key] = scale_array(result.data[key], scale**power)
        for key in (
            "radius",
            "margin",
            "rest_exclusion",
            "dat_epsilon",
            "plane_radius",
            "plane_margin",
        ):
            value = getattr(result.contact, key)
            if value >= 0:
                setattr(result.contact, key, value * scale)
        result.contact.beta /= scale
        result.contact.reference_area *= scale**2
        result.validate()
        return result

    def clone(self):
        return copy.deepcopy(self)

    def validate(self):
        from vertex_lab.common import runtime as gpu
        from vertex_lab.model.preparation import validate_model

        if isinstance(self.rest, gpu.Tensor) or any(
            isinstance(v, gpu.Tensor) for v in self.data.values()
        ):
            validate_model(self)
            return
        _ = self.units_per_meter
        for joint in self.joints:
            joint.validate(self.bodies)
        self.contact.validate()
        n = len(self.rest)
        for key in ("particle_mass", "particle_flags"):
            if self.data[key].shape != (n,):
                raise ValueError(f"Invalid {key} shape")
        if n == 0 or not np.isfinite(self.rest).all():
            raise ValueError("Expected nonempty finite rest positions")
        for key, width in (("tri_indices", 3), ("tet_indices", 4), ("edge_indices", 4)):
            rows = self.data[key]
            if (
                rows.shape[1:] != (width,)
                or np.any(rows >= n)
                or np.any(rows < (-1 if key == "edge_indices" else 0))
            ):
                raise ValueError(f"Invalid {key}")
            for row in rows:
                valid = row[row >= 0]
                if len(np.unique(valid)) != len(valid):
                    raise ValueError(f"Repeated vertex in {key}")
        if "collision_vertex_mask" in self.data:
            mask = self.data["collision_vertex_mask"]
            if mask.shape != (n,) or not np.isin(mask, (0, 1)).all():
                raise ValueError("Invalid collision vertex mask")
        if "dat_group" in self.data:
            groups = self.data["dat_group"]
            if (
                groups.shape != (n,)
                or groups.dtype.kind not in "iu"
                or np.any(groups < 0)
                or np.any(groups >= n)
            ):
                raise ValueError("Invalid DAT group ownership")
            if not np.array_equal(groups[groups], groups):
                raise ValueError(
                    "DAT groups must point directly to representative vertices"
                )
        if np.any(self.data["particle_mass"] < 0):
            raise ValueError("Negative mass")
        if self.bodies:
            soft = self.soft_vertex_count
            expected = np.concatenate(
                [np.full(soft, -1, np.int32)]
                + [
                    np.full(len(b.points), i, np.int32)
                    for i, b in enumerate(self.bodies)
                ]
            )
            if not np.array_equal(self.data.get("vertex_body"), expected):
                raise ValueError(
                    "Body proxy vertices must follow the soft vertex prefix"
                )
            if any(
                np.any(self.data[k] >= soft)
                for k in ("tri_indices", "tet_indices", "edge_indices")
            ):
                raise ValueError(
                    "Rigid surface must not appear in elastic material topology"
                )
            if np.any(self.data["particle_mass"][soft:]) or np.any(
                self.data["particle_flags"][soft:]
            ):
                raise ValueError(
                    "Rigid proxies must not carry particle inertia or free DOFs"
                )
            for body in self.bodies:
                body.validate()
            expected_points = np.concatenate([b.world_points() for b in self.bodies])
            if not np.allclose(
                self.rest[soft:],
                expected_points,
                rtol=1e-6,
                atol=1e-7 * self.units_per_meter,
            ):
                raise ValueError("Body rest proxies disagree with initial poses")
            for rows in (self.surface_triangles, self.surface_edges[:, 2:]):
                if np.any(rows < 0) or np.any(rows >= n):
                    raise ValueError("Invalid body surface topology")
        for k, v in self.data.items():
            if not np.isfinite(v).all():
                raise ValueError(f"Nonfinite {k}")
        if len(self.planes) and not np.allclose(
            np.linalg.norm(self.planes[:, :3], axis=1), 1, atol=1e-6
        ):
            raise ValueError("Plane normals must be unit length")

    def save(self, path):
        np.savez_compressed(
            path,
            rest=self.rest.numpy() if hasattr(self.rest, "numpy") else self.rest,
            planes=self.planes.numpy()
            if hasattr(self.planes, "numpy")
            else self.planes,
            metadata=np.array(
                json.dumps(
                    dict(
                        name=self.name,
                        contact=asdict(self.contact),
                        length_unit=self.length_unit,
                        bodies=[body.to_dict() for body in self.bodies],
                        joints=[joint.to_dict() for joint in self.joints],
                    )
                )
            ),
            **{
                k: v.numpy() if hasattr(v, "numpy") else v for k, v in self.data.items()
            },
        )

    @classmethod
    def load(cls, path):
        from vertex_lab.model.joint_model import JointModel

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            model = cls(
                data["rest"].copy(),
                {
                    k: data[k].copy()
                    for k in data.files
                    if k not in ("rest", "planes", "metadata")
                },
                data["planes"].copy(),
                ContactSettings(**meta["contact"]),
                meta["name"],
                meta.get("length_unit", "m"),
                [BodyModel(**body) for body in meta.get("bodies", [])],
                [JointModel(**joint) for joint in meta.get("joints", [])],
            )
        model.validate()
        return model

    @classmethod
    def mesh(
        cls,
        positions,
        triangles=(),
        tets=(),
        mass=0.001,
        membrane=None,
        solid=(1e5, 0.3, 0.0),
        bending=None,
        pinned=(),
        planes=(),
        contact=None,
        name="world",
        bodies=(),
    ):
        q = array(positions, 3)
        tri, tet = array(triangles, 3, np.int32), array(tets, 4, np.int32)
        if len(tet) and not len(tri):
            from vertex_lab.model.preparation import tet_boundary

            tri = tet_boundary(tet)
        if membrane is None:
            membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
        if bending is None:
            bending = (0.0, 0.0) if len(tet) else (1e-4, 0.0)
        n = len(q)
        from vertex_lab.common import runtime as gpu
        from vertex_lab.model.preparation import broadcast, operation, tensor, pins

        q, tri, tet = (
            tensor(q, gpu.float32),
            tensor(tri, gpu.int32),
            tensor(tet, gpu.int32),
        )
        error = gpu.zeros(1, dtype=gpu.int32)
        for rows in (tri, tet):
            if len(rows):
                operation("validate_indices")(tensor(rows, gpu.int32), error, n, 0)
        if int(error.numpy()[0]):
            raise ValueError("Mesh index out of range or repeated vertex")
        from vertex_lab.model.preparation import mesh_geometry

        geometry = mesh_geometry(q, tri, tet)
        edge = geometry["edge_indices"]
        E, nu, kd = solid
        if E < 0 or not -1 < nu < 0.5 or kd < 0:
            raise ValueError("Invalid isotropic solid coefficients")
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        flags = pins(n, pinned)
        data = dict(
            particle_mass=mass
            if hasattr(mass, "device")
            else gpu.full(n, float(mass))
            if np.ndim(mass) == 0
            else tensor(mass, gpu.float32),
            particle_flags=flags,
            tri_indices=tri,
            tri_poses=geometry["tri_poses"],
            tri_areas=geometry["tri_areas"],
            tri_materials=broadcast([*membrane, 0, 0], len(tri)),
            tet_indices=tet,
            tet_poses=geometry["tet_poses"],
            tet_materials=broadcast([mu, lam, kd], len(tet)),
            edge_indices=edge,
            edge_rest_angle=geometry["edge_rest_angle"],
            edge_rest_length=geometry["edge_rest_length"],
            edge_bending_properties=broadcast(bending, len(edge)),
        )
        model = cls(q, data, array(planes, 4), contact or ContactSettings(), name)
        if bodies:
            model = model.with_bodies(bodies)
        model.validate()
        return model


def cloth(resolution=9, size=0.24, height=0.2, pinned=True, ground=True):
    from vertex_lab.model.preparation import grid

    if resolution < 2 or size <= 0:
        raise ValueError("Expected positive size and at least two nodes")
    q, faces = grid((-size / 2, -size / 2, height), resolution, size, alternating=False)
    return Model.mesh(
        q,
        faces,
        mass=0.02 / len(q),
        pinned=[0, resolution - 1] if pinned else [],
        planes=[(0, 0, 1, 0)] if ground else [],
        name="cloth",
    )


def tetrahedron(height=0.15):
    q = np.array(
        [[0, 0, height], [0.06, 0, height], [0, 0.06, height], [0, 0, height + 0.06]],
        np.float32,
    )
    return Model.mesh(
        q,
        [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
        [(0, 1, 2, 3)],
        mass=0.005,
        membrane=(0, 0, 0),
        bending=(0, 0),
        planes=[(0, 0, 1, 0)],
        name="tet",
    )
