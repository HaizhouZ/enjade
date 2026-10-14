"""Scene construction and per-world material ownership; no Newton/Warp dependency."""

from dataclasses import dataclass, field
import copy
import json
from dataclasses import asdict
import numpy as np
from vertex_lab.model.body_model import BodyModel


def array(x, width, dtype=np.float32):
    return np.asarray(x, dtype=dtype).reshape(-1, width).copy()


def colors_for(n, elements):
    neighbors = [set() for _ in range(n)]
    for rows in elements:
        for row in rows:
            ids = [int(v) for v in row if v >= 0]
            for v in ids:
                neighbors[v].update(u for u in ids if u != v)
    colors = np.full(n, -1, np.int32)
    for v in sorted(range(n), key=lambda v: (-len(neighbors[v]), v)):
        used = {colors[u] for u in neighbors[v]}
        c = 0
        while c in used:
            c += 1
        colors[v] = c
    return colors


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
    rest: np.ndarray
    data: dict
    planes: np.ndarray = field(default_factory=lambda: np.empty((0, 4), np.float32))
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
        triangles = self.surface_triangles
        if self.analytic_collision:
            owner = self.data["vertex_body"]
            native = [triangles[owner[triangles[:, 0]] < 0]]
            start = self.soft_vertex_count
            for body in self.bodies:
                native.append(body.collision_surface + start)
                start += len(body.points)
            # Shape leaves carry routing IDs, never triangle geometry. All
            # geometry consumers decode their shape tag before evaluating them.
            proxies = self.shape_proxies
            triangles = np.concatenate(
                (np.concatenate(native), np.repeat(proxies[:, None], 3, axis=1))
            )
        return triangles

    @property
    def collision_edges(self):
        edges = self.surface_edges
        if self.analytic_collision:
            owner = self.data["vertex_body"][edges[:, 2]]
            keep = owner < 0
            start = self.soft_vertex_count
            for body, b in enumerate(self.bodies):
                surface = b.collision_surface + start
                boundary = {
                    tuple(sorted((int(t[i]), int(t[(i + 1) % 3]))))
                    for t in surface
                    for i in range(3)
                }
                for e in np.flatnonzero(owner == body):
                    keep[e] = tuple(sorted(map(int, edges[e, 2:]))) in boundary
                start += len(b.points)
            edges = edges[keep]
        return edges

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
        mask = np.ones(len(self.rest), dtype=np.int32)
        mask[np.asarray(self.data["tet_indices"]).ravel()] = 0
        mask[self.soft_vertex_count :] = 0
        mask[np.asarray(self.collision_triangles).ravel()] = 1
        ends = np.asarray(self.collision_edges)[:, 2:].ravel()
        mask[ends[ends >= 0]] = 1
        if "collision_vertex_mask" in self.data:
            mask &= np.asarray(self.data["collision_vertex_mask"], dtype=np.int32)
        return mask

    @property
    def contact_dofs(self):
        """Allocation scale includes rigid surface sampling, not only 6-DOF state."""
        mask = self.collision_vertex_mask
        soft = int(mask[: self.soft_vertex_count].sum())
        proxies = int(mask[self.soft_vertex_count :].sum())
        return max(1, 3 * soft + max(6 * len(self.bodies), proxies))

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
        points = [self.rest]
        triangles = [self.data["tri_indices"]]
        edges = [self.data["edge_indices"]]
        owners = [np.full(offset, -1, np.int32)]
        for body_id, body in enumerate(result.bodies):
            if body.primitives or body.convex_parts:
                from vertex_lab.model.primitive import prepare_body_geometry

                prepare_body_geometry(body)
            body.validate()
            points.append(body.world_points())
            triangles.append(body.triangles + offset)
            pairs = np.sort(
                np.concatenate(
                    [
                        body.triangles[:, [0, 1]],
                        body.triangles[:, [1, 2]],
                        body.triangles[:, [2, 0]],
                    ]
                ),
                axis=1,
            )
            pairs = np.unique(pairs, axis=0) + offset
            edges.append(np.column_stack([np.full_like(pairs, -1), pairs]))
            owners.append(np.full(len(body.points), body_id, np.int32))
            offset += len(body.points)
        result.rest = np.concatenate(points)
        result.data["surface_tri_indices"] = np.concatenate(triangles)
        result.data["surface_edge_indices"] = np.concatenate(edges)
        result.data["vertex_body"] = np.concatenate(owners)
        for key in ("particle_mass", "particle_flags", "particle_colors"):
            result.data[key] = np.pad(result.data[key], (0, offset - len(self.rest)))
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
        result.rest *= scale
        result.planes[:, 3] *= scale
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
            result.data[key] *= scale**power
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
        _ = self.units_per_meter
        for joint in self.joints:
            joint.validate(self.bodies)
        self.contact.validate()
        n = len(self.rest)
        for key in ("particle_mass", "particle_flags", "particle_colors"):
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
                cs = self.data["particle_colors"][valid]
                # Native Newton permits equal colors at opposite bending vertices;
                # the color-local stage reads one completed Q before DAT/apply.
                if key != "edge_indices" and len(np.unique(cs)) != len(cs):
                    raise ValueError("Material neighbors share a color")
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
            rest=self.rest,
            planes=self.planes,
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
            **self.data,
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
            boundary = {}
            for ids in tet:
                for local in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
                    face = tuple(int(ids[i]) for i in local)
                    boundary.setdefault(tuple(sorted(face)), []).append(face)
            if any(len(faces) > 2 for faces in boundary.values()):
                raise ValueError("Nonmanifold tetrahedral boundary")
            tri = array(
                [faces[0] for faces in boundary.values() if len(faces) == 1],
                3,
                np.int32,
            )
        if membrane is None:
            membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
        if bending is None:
            bending = (0.0, 0.0) if len(tet) else (1e-4, 0.0)
        n = len(q)
        if any(np.any(x < 0) or np.any(x >= n) for x in (tri, tet)):
            raise ValueError("Mesh index out of range")
        poses, areas = [], []
        for a, b, c in tri:
            u, v = q[b].astype(float) - q[a], q[c].astype(float) - q[a]
            length, area2 = np.linalg.norm(u), np.linalg.norm(np.cross(u, v))
            if area2 < 1e-12:
                raise ValueError("Degenerate rest triangle")
            dm = np.array([[length, np.dot(u, v) / length], [0, area2 / length]])
            poses.append(np.linalg.inv(dm))
            areas.append(area2 * 0.5)
        tetpose = []
        for e in tet:
            dm = (q[e[1:]].astype(float) - q[e[0]]).T
            if np.linalg.det(dm) <= 1e-12:
                raise ValueError("Tetrahedra require positive nonzero rest volume")
            tetpose.append(np.linalg.inv(dm))
        edges = {}
        for a, b, c in tri:
            for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
                key = tuple(sorted((int(u), int(v))))
                if key not in edges:
                    edges[key] = [int(opposite), -1, int(u), int(v)]
                elif edges[key][1] == -1:
                    row = edges[key]
                    if (u, v) != (row[3], row[2]):
                        raise ValueError("Surface winding must be consistent")
                    row[1] = int(opposite)
                else:
                    raise ValueError("Nonmanifold surface edge")
        edge = array(list(edges.values()), 4, np.int32)
        angles, lengths = [], []
        for a, b, c, d in edge:
            ev = q[d].astype(float) - q[c]
            lengths.append(np.linalg.norm(ev))
            theta = 0.0
            if a >= 0 and b >= 0:
                n1 = np.cross(q[c] - q[a], q[d] - q[a]).astype(float)
                n2 = np.cross(q[d] - q[b], q[c] - q[b]).astype(float)
                n1 /= np.linalg.norm(n1)
                n2 /= np.linalg.norm(n2)
                theta = np.arctan2(
                    np.dot(np.cross(n1, n2), ev / lengths[-1]),
                    np.clip(np.dot(n1, n2), -1, 1),
                )
            angles.append(theta)
        E, nu, kd = solid
        if E < 0 or not -1 < nu < 0.5 or kd < 0:
            raise ValueError("Invalid isotropic solid coefficients")
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        flags = np.ones(n, np.int32)
        flags[np.asarray(pinned, dtype=np.int32)] = 0
        data = dict(
            particle_mass=np.broadcast_to(mass, (n,)).astype(np.float32).copy(),
            particle_flags=flags,
            tri_indices=tri,
            tri_poses=np.asarray(poses, np.float32).reshape(-1, 2, 2),
            tri_areas=np.asarray(areas, np.float32),
            tri_materials=np.tile([*membrane, 0, 0], (len(tri), 1)).astype(np.float32),
            tet_indices=tet,
            tet_poses=np.asarray(tetpose, np.float32).reshape(-1, 3, 3),
            tet_materials=np.tile([mu, lam, kd], (len(tet), 1)).astype(np.float32),
            edge_indices=edge,
            edge_rest_angle=np.asarray(angles, np.float32),
            edge_rest_length=np.asarray(lengths, np.float32),
            edge_bending_properties=np.tile(bending, (len(edge), 1)).astype(np.float32),
        )
        data["particle_colors"] = colors_for(n, [tri, tet, edge])
        model = cls(q, data, array(planes, 4), contact or ContactSettings(), name)
        if bodies:
            model = model.with_bodies(bodies)
        model.validate()
        return model


def cloth(resolution=9, size=0.24, height=0.2, pinned=True, ground=True):
    x = np.linspace(-size / 2, size / 2, resolution)
    q = np.array([[a, b, height] for b in x for a in x], np.float32)
    faces = []
    for j in range(resolution - 1):
        for i in range(resolution - 1):
            a = j * resolution + i
            faces += [
                (a, a + 1, a + resolution + 1),
                (a, a + resolution + 1, a + resolution),
            ]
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
