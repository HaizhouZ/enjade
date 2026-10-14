"""Analytic collision geometry in a body's center-of-mass frame.


The local axis of a capsule/cylinder is z. Capsule half_length describes the
line segment, excluding the spherical caps. No rendering tessellation is used
by support or bounds. CPU methods are preparation/reference operations only.
"""

from dataclasses import dataclass, field
import numpy as np


SHAPE_KINDS = {"sphere": 0, "box": 1, "capsule": 2, "cylinder": 3}


@dataclass
class Primitive:
    kind: str
    size: np.ndarray
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        self.size = np.asarray(self.size, np.float32).reshape(-1).copy()
        self.translation = np.asarray(self.translation, np.float32).reshape(3).copy()
        self.rotation = np.asarray(self.rotation, np.float32).reshape(3, 3).copy()
        self.validate()

    def validate(self):
        if self.kind not in SHAPE_KINDS:
            raise ValueError("Primitive kind must be sphere, box, capsule or cylinder")
        count = {"sphere": 1, "box": 3, "capsule": 2, "cylinder": 2}[self.kind]
        if self.size.shape != (count,) or not np.isfinite(self.size).all():
            raise ValueError("Invalid primitive dimensions")
        # A zero-length capsule is a sphere. A zero-height cylinder is not a solid.
        if np.any(self.size <= 0):
            if not (self.kind == "capsule" and self.size[0] > 0 and self.size[1] == 0):
                raise ValueError("Primitive dimensions must be positive")
        if (
            not np.isfinite(self.translation).all()
            or not np.isfinite(self.rotation).all()
        ):
            raise ValueError("Nonfinite primitive transform")
        r = self.rotation.astype(float)
        if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=2e-6) or not np.isclose(
            np.linalg.det(r), 1, rtol=0, atol=2e-6
        ):
            raise ValueError("Primitive transform must be a proper rigid rotation")

    @classmethod
    def sphere(cls, radius, **transform):
        return cls("sphere", [radius], **transform)

    @classmethod
    def box(cls, half_extents, **transform):
        return cls("box", half_extents, **transform)

    @classmethod
    def capsule(cls, radius, half_length, **transform):
        return cls("capsule", [radius, half_length], **transform)

    @classmethod
    def cylinder(cls, radius, half_length, **transform):
        return cls("cylinder", [radius, half_length], **transform)

    def support(self, direction):
        """Return a maximizing point, with deterministic ties, in body coordinates."""
        d = np.asarray(direction, dtype=float)
        if d.shape != (3,) or not np.isfinite(d).all():
            raise ValueError("Support direction must be a finite vector")
        r = self.rotation.astype(float)
        local = r.T @ d
        size = self.size.astype(float)
        if self.kind == "box":
            point = np.where(local >= 0, size, -size)
        elif self.kind == "cylinder":
            length = np.linalg.norm(local[:2])
            point = np.array([0.0, 0.0, size[1] if local[2] >= 0 else -size[1]])
            if length > 0:
                point[:2] = size[0] * local[:2] / length
        else:
            length = np.linalg.norm(local)
            point = (
                size[0] * local / length if length > 0 else np.array([size[0], 0, 0])
            )
            if self.kind == "capsule":
                point[2] += size[1] if local[2] >= 0 else -size[1]
        return self.translation.astype(float) + r @ point

    def bounds(self):
        axes = np.eye(3)
        return np.array([self.support(-d)[k] for k, d in enumerate(axes)]), np.array(
            [self.support(d)[k] for k, d in enumerate(axes)]
        )

    def radius_from_body_origin(self):
        """Conservative radius for the complete shape's rigid rotation path."""
        t = self.rotation.astype(float).T @ self.translation.astype(float)
        size = self.size.astype(float)
        if self.kind == "sphere":
            radius = np.linalg.norm(t) + size[0]
        elif self.kind == "box":
            radius = np.linalg.norm(abs(t) + size)
        elif self.kind == "capsule":
            radius = np.linalg.norm([t[0], t[1], abs(t[2]) + size[1]]) + size[0]
        else:
            radius = np.hypot(np.linalg.norm(t[:2]) + size[0], abs(t[2]) + size[1])
        # Stored transforms are FP32 near-rotations rather than exact SO(3).
        radius *= 1 + 8 * np.finfo(np.float32).eps
        return np.nextafter(np.float32(radius), np.float32(np.inf))

    def transformed(self, rotation, translation):
        """Compose a rigid transform. Nonuniform scale must never distort a sphere."""
        r = np.asarray(rotation, float).reshape(3, 3)
        t = np.asarray(translation, float).reshape(3)
        return Primitive(
            self.kind, self.size, t + r @ self.translation, r @ self.rotation
        )

    def rescale(self, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Length scale must be positive and finite")
        size = self.size.astype(float) * scale
        translation = self.translation.astype(float) * scale
        limit = np.finfo(np.float32).max
        if (
            not np.isfinite(size).all()
            or np.max(abs(size)) > limit
            or np.max(abs(translation)) > limit
        ):
            raise ValueError("Scaled primitive exceeds FP32 storage")
        candidate = Primitive(self.kind, size, translation, self.rotation)
        self.size, self.translation = candidate.size, candidate.translation

    def to_dict(self):
        return dict(
            kind=self.kind,
            size=self.size.tolist(),
            translation=self.translation.tolist(),
            rotation=self.rotation.tolist(),
        )


def pack_shapes(bodies):
    """Pack immutable geometry for support and distance evaluation.

    Integers: kind, body, vertex offset, vertex count. Floats: local translation,
    row-major rotation, padded dimensions. Kind 4 denotes a convex polyhedron.
    """
    integers, values, vertices = [], [], []
    offset = 0
    for body_id, body in enumerate(bodies):
        for shape in body.primitives:
            shape.validate()
            integers.append([SHAPE_KINDS[shape.kind], body_id, 0, 0])
            values.append(
                np.concatenate(
                    [
                        shape.translation,
                        shape.rotation.ravel(),
                        np.pad(shape.size, (0, 3 - len(shape.size))),
                    ]
                )
            )
        for part in body.convex_parts:
            part.validate()
            integers.append([4, body_id, offset, len(part.vertices)])
            values.append(np.concatenate([np.zeros(3), np.eye(3).ravel(), np.zeros(3)]))
            vertices.extend(part.vertices)
            offset += len(part.vertices)
    return (
        np.asarray(integers, np.int32).reshape(-1, 4),
        np.asarray(values, np.float32).reshape(-1, 15),
        np.asarray(vertices or [np.zeros(3)], np.float32).reshape(-1, 3),
    )


def pack_polygon_faces(bodies):
    """Box/hull faces used only by the existing plane-contact geometry."""

    ranges, faces, corners, points, normals = [], [], [], [], []
    for body in bodies:
        for shape in (*body.primitives, *body.convex_parts):
            if isinstance(shape, Primitive):
                shape.validate()
                if shape.kind != "box":
                    ranges.append([len(faces), 0])
                    continue
                v = np.array(
                    [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
                    float,
                )
                v = (v * shape.size) @ shape.rotation.T + shape.translation
                # Outward winding, independent of rendering tessellation.
                part = ConvexPolyhedron(
                    v,
                    (
                        [0, 1, 3, 2],
                        [4, 6, 7, 5],
                        [0, 4, 5, 1],
                        [2, 3, 7, 6],
                        [0, 2, 6, 4],
                        [1, 5, 7, 3],
                    ),
                )
            else:
                part = shape
            part.validate()
            start = len(points)
            points.extend(part.vertices)
            ranges.append([len(faces), len(part.faces)])
            for face in part.faces:
                faces.append([len(corners), len(face)])
                corners.extend(start + int(a) for a in face)
                polygon = part.vertices[face].astype(float)
                r = polygon - polygon.mean(axis=0)
                normal = np.cross(r, np.roll(r, -1, axis=0)).sum(axis=0)
                normals.append(normal / np.linalg.norm(normal))
    return (
        np.asarray(ranges, np.int32).reshape(-1, 2),
        np.asarray(faces or [[0, 0]], np.int32).reshape(-1, 2),
        np.asarray(corners or [0], np.int32),
        np.asarray(points or [[0, 0, 0]], np.float32).reshape(-1, 3),
        np.asarray(normals or [[0, 0, 0]], np.float32).reshape(-1, 3),
    )


def plane_samples(shape):
    """Number of stable plane contact sample identities owned by this shape."""
    return {"sphere": 1, "capsule": 2}.get(getattr(shape, "kind", "convex"), 4)


def prepare_body_geometry(body):
    # Extra IDs are geometric routing points owned by the same existing body.
    # They do not add mass, elements, solver unknowns or a collision manager.
    count = sum(plane_samples(s) for s in (*body.primitives, *body.convex_parts))
    available = len(body.points) - len(np.unique(body.collision_surface))
    if count > available:
        body.points = np.pad(body.points, ((0, count - available), (0, 0)))


def geometry_routes(model):
    proxies, plane = [], np.full((len(model.rest), 2), -1, np.int32)
    start, shape_id = model.soft_vertex_count, 0
    for body in model.bodies:
        shapes = (*body.primitives, *body.convex_parts)
        if shapes:
            plane[start : start + len(body.points)] = -2
            native = np.unique(body.collision_surface)
            plane[start + native] = -1
            routes = np.setdiff1d(np.arange(len(body.points)), native) + start
            cursor = 0
            for shape in shapes:
                proxies.append(routes[cursor])
                for sample in range(plane_samples(shape)):
                    plane[routes[cursor]] = shape_id, sample
                    cursor += 1
                shape_id += 1
        start += len(body.points)
    return np.asarray(proxies, np.int32), plane


def pack_geometry(model, integers, scalars):
    from vertex_lab.common.fields import Field
    from vertex_lab.common.fields import ShapeField as S

    meta = np.zeros(S.size, np.int32)
    iparts, fparts = [integers], [scalars]
    ni, nf = len(integers), len(scalars)
    geometry_offset = ni
    iparts.append(meta)
    ni += S.size

    def ints(field, value):
        nonlocal ni
        value = np.asarray(value, np.int32).ravel()
        meta[field] = ni
        iparts.append(value)
        ni += len(value)

    def floats(field, value):
        nonlocal nf
        value = np.asarray(value, np.float32).ravel()
        meta[field] = nf
        fparts.append(value)
        nf += len(value)

    shapes, data, vertices = pack_shapes(model.bodies)
    ranges, faces, corners, points, normals = pack_polygon_faces(model.bodies)
    proxies, plane = geometry_routes(model)
    meta[S.count], meta[S.vertices] = len(shapes), len(vertices)
    meta[S.triangles] = len(model.collision_triangles) - len(shapes)
    meta[S.face_count], meta[S.corner_count], meta[S.polygon_count] = (
        len(faces),
        len(corners),
        len(points),
    )
    ints(S.shapes, shapes)
    ints(S.proxies, proxies)
    ints(S.ranges, ranges)
    ints(S.faces, faces)
    ints(S.corners, corners)
    ints(S.plane_map, plane)
    floats(S.data, data)
    floats(S.points, vertices)
    floats(S.polygon_points, points)
    floats(S.normals, normals)
    radii = []
    for body in model.bodies:
        for shape in (*body.primitives, *body.convex_parts):
            if isinstance(shape, Primitive):
                radii.append(shape.radius_from_body_origin())
            else:
                radii.append(
                    np.nextafter(
                        np.float32(np.linalg.norm(shape.vertices, axis=1).max()),
                        np.float32(np.inf),
                    )
                )
    floats(S.radii, radii)
    floats(S.contacts, np.zeros((model.contact_capacity, 12), np.float32))
    tags = np.zeros((len(model.rest), 2), np.int32)
    triangles = model.collision_triangles[: meta[S.triangles]]
    tags[np.unique(triangles), 0] = -1
    for shape, proxy in enumerate(proxies):
        tags[proxy, 0] = shape + 1
        body = shapes[shape, 1]
        origin = model.bodies[body].translation
        extent = np.float32(radii[shape] + np.linalg.norm(model.rest[proxy] - origin))
        tags[proxy, 1] = np.nextafter(extent, np.float32(np.inf)).view(np.int32)
    tag_offset = ni
    iparts.append(tags.ravel())
    packed_i, packed_f = np.concatenate(iparts), np.concatenate(fparts)
    packed_i[Field.shape_geometry], packed_i[Field.vertex_shape] = (
        geometry_offset,
        tag_offset,
    )
    return packed_i, packed_f


@dataclass
class ConvexPolyhedron:
    vertices: np.ndarray
    faces: tuple

    def __post_init__(self):
        self.vertices = (
            np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3).copy()
        )
        self.faces = tuple(
            np.asarray(f, dtype=np.int32).reshape(-1).copy() for f in self.faces
        )
        self.validate()

    def validate(self):
        v = self.vertices.astype(np.float64)
        if len(v) < 4 or not np.isfinite(v).all() or len(self.faces) < 4:
            raise ValueError(
                "A convex solid needs finite vertices and at least four faces"
            )
        scale = np.ptp(v, axis=0).max()
        if scale <= 0 or np.linalg.matrix_rank((v - v.mean(0)) / scale) != 3:
            raise ValueError("Convex collision requires a three-dimensional solid")
        x = (v - v.mean(0)) / scale
        directed = {}
        used = set()
        for face in self.faces:
            if (
                len(face) < 3
                or len(np.unique(face)) != len(face)
                or np.any(face < 0)
                or np.any(face >= len(v))
            ):
                raise ValueError("Invalid convex polygon indices")
            p = x[face]
            relative = p - p.mean(0)
            normal = np.cross(relative, np.roll(relative, -1, axis=0)).sum(0)
            norm = np.linalg.norm(normal)
            if norm <= 1e-12:
                raise ValueError("Degenerate convex face")
            normal /= norm
            signed = (x - p[0]) @ normal
            if np.max(signed) > 2e-6 or np.max(abs(signed[face])) > 2e-6:
                raise ValueError(
                    "Faces must be outward, planar and bound a convex solid"
                )
            # Convex ordered boundary: reject folded/reordered polygon loops.
            for i in range(len(face)):
                a, b, c = p[i - 1], p[i], p[(i + 1) % len(face)]
                if np.dot(np.cross(b - a, c - b), normal) <= 1e-12:
                    raise ValueError(
                        "Polygon boundary must be strictly convex and ordered"
                    )
            for a, b in zip(face, np.roll(face, -1)):
                key = (int(a), int(b))
                directed[key] = directed.get(key, 0) + 1
            used.update(map(int, face))
        if used != set(range(len(v))) or any(
            count != 1 or directed.get((b, a)) != 1
            for (a, b), count in directed.items()
        ):
            raise ValueError(
                "Convex boundary must be a closed, consistently oriented manifold"
            )

    def support(self, direction):
        """Reference support; lowest vertex ID breaks ties deterministically."""
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("Support direction must be a finite 3-vector")
        return int(np.argmax(self.vertices.astype(np.float64) @ direction))

    def transformed(self, matrix, translation):
        matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        translation = np.asarray(translation, dtype=np.float64).reshape(3)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            raise ValueError("Convex transform must preserve orientation")
        return ConvexPolyhedron(self.vertices @ matrix.T + translation, self.faces)

    def rescale(self, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")
        scaled = self.vertices * scale
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled convex vertices overflow")
        self.vertices = scaled

    def to_dict(self):
        return dict(
            vertices=self.vertices.tolist(), faces=[f.tolist() for f in self.faces]
        )
