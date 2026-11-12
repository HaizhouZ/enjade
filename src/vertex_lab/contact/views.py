"""Compile-time contact arguments. Device calls retain their flat tensor ABI."""
from __future__ import annotations


from dataclasses import dataclass
from functools import partialmethod
from tvm.tirx import Buffer, PrimExpr

# ruff: noqa: E741
import tilelang.language as T

from vertex_lab.common.views import leading_slice, view

class ShapeStateData:
    pose: Buffer
    positions: Buffer
    motion: Buffer
    shapes: Buffer
    data: Buffer
    vertices: Buffer
    radii: Buffer
    triangles: Buffer

    def with_pose(self, pose):
        state = type(self)()
        state.__dict__.update(self.__dict__)
        state.pose = pose
        return state

    @classmethod
    def from_packed(
        cls,
        I,
        F,
        meta,
        pose,
        positions=None,
        motion=None,
        *,
        shapes=False,
        data=False,
        vertices=False,
        radii=False,
        triangles=False,
    ):
        """Create only the views used by this compile-time geometry path."""
        from vertex_lab.common.fields import Field, ShapeField as S

        state = cls()
        state.pose = pose
        if positions is not None:
            state.positions = positions
        if motion is not None:
            state.motion = motion
        if shapes:
            state.shapes = view(
                I,
                (I[meta + S.count], S.shape_stride),
                offset=I[meta + S.shapes],
                dtype="int32",
            )
        if data:
            state.data = view(
                F, (I[meta + S.count], S.data_stride), offset=I[meta + S.data]
            )
        if vertices:
            state.vertices = view(
                F, (I[meta + S.vertices], 3), offset=I[meta + S.points]
            )
        if radii:
            state.radii = view(F, (I[meta + S.count],), offset=I[meta + S.radii])
        if triangles:
            state.triangles = view(
                I,
                (I[meta + S.triangles], 3),
                offset=I[Field.surface_tri_indices],
                dtype="int32",
            )
        return state


@dataclass(frozen=True)
class MotionBoundsData:
    integers: Buffer
    displacement: Buffer
    world: PrimExpr | int
    curved: bool
    analytic: bool


def packet4(destination, source, store=False):
    if store:
        value = source.buffer.vload(source.indices, "float32x4")
        T.evaluate(T.stg128(destination, T.reinterpret(value, "uint32x4")))
    else:
        value = T.reinterpret(T.ldg128(source), "float32x4")
        statement = destination.buffer.vstore(destination.indices, value)
        T.buffer_store(statement.buffer, statement.value, statement.indices)


@dataclass(frozen=True)
class ContactGeometryData:
    ids: Buffer | None
    weights: Buffer
    normal: Buffer
    points: Buffer | None = None
    distance: Buffer | None = None
    status: Buffer | None = None
    key: Buffer | None = None


@dataclass(frozen=True, kw_only=True)
class ContactPairData(ContactGeometryData):
    kind: PrimExpr | int
    left: PrimExpr | int
    right: PrimExpr | int


@dataclass(frozen=True)
class DATPairData:
    kind: PrimExpr | int
    coefficients: Buffer
    gaps: Buffer
    owners: Buffer
    ids: Buffer | None = None
    normal: Buffer | None = None


class PrimitiveGeometryAlgo:
    _contact_geometry = False
    """Geometry state shared by contact refresh and DAT prediction."""

    def integer_view(self, world):
        source = (
            self.integration.integers
            if self._contact_geometry
            else self.candidates.I
        )
        return leading_slice(source, world)

    @partialmethod
    @T.macro
    def mesh_feature(self, world, face, ids, weights, start, count):
        from vertex_lab.common.fields import Field

        I = self.integer_view(world)
        meta = I[Field.contact_features]
        active = T.alloc_var("int32", init=0)
        vertex = T.alloc_var("int32", init=-1)
        missing = T.alloc_var("int32", init=0)
        for h in T.unroll(count):
            if weights[start + h] != 0:
                active += 1
                vertex = ids[start + h]
            else:
                missing = h
        feature = T.alloc_var("int32", init=vertex)
        if active == 2:
            if count == 3:
                feature = I[meta + 3 + 3 * face + missing]
            else:
                feature = I[meta] + face
        elif active == 3:
            feature = I[meta + 1] + face
        return feature

    @partialmethod
    @T.macro
    def classify(self, world, kind, left, right, ids, weights, key):
        from vertex_lab.common.fields import Field, ShapeField as S

        I = self.integer_view(world)
        meta = I[Field.contact_features]
        if kind == 0:
            key[0] = ids[0]
            key[1] = self.mesh_feature(world, right, ids, weights, 1, 3)
        elif kind == 1:
            key[0] = self.mesh_feature(world, left, ids, weights, 0, 2)
            key[1] = self.mesh_feature(world, right, ids, weights, 2, 2)
        else:
            key[0] = I[meta + 2] + left
            if right >= 0:
                key[1] = I[meta + 2] + right
            elif -1 - right < I[I[Field.shape_geometry] + S.triangles]:
                key[1] = self.mesh_feature(world, -1 - right, ids, weights, 1, 3)
            else:
                key[1] = ids[1]
                # Mesh: point precedes edge/face; equal-kind pairs use feature order.
                # Shape-mesh always keeps the shape first; shape-shape uses feature order.
        if (kind < 2 or key[1] >= I[meta + 2]) and key[0] > key[1]:
            saved = T.alloc_var("int32", init=key[0])
            key[0], key[1] = key[1], saved

    @partialmethod
    @T.macro
    def feature_ids(self, world, a, b, ids, analytic=False):
        from vertex_lab.common.fields import Field, ShapeField as S

        I = self.integer_view(world)
        meta = I[Field.contact_features]
        edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
        for h in T.unroll(4):
            ids[h] = -1
        if analytic and a >= shape:
            ids[0] = I[I[I[Field.shape_geometry] + S.proxies] + a - shape]
            if b >= shape:
                ids[1] = I[I[I[Field.shape_geometry] + S.proxies] + b - shape]
        elif a < edge:
            ids[0] = a
        else:
            u = I[I[Field.surface_edge_indices] + 4 * (a - edge) + 2]
            v = I[I[Field.surface_edge_indices] + 4 * (a - edge) + 3]
            ids[0], ids[1] = T.min(u, v), T.max(u, v)
        offset = T.if_then_else(a >= edge and a < face, 2, 1)
        if b < edge:
            ids[offset] = b
        elif b < face:
            u = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 2]
            v = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 3]
            ids[offset], ids[offset + 1] = T.min(u, v), T.max(u, v)
        elif b < shape:
            for h in T.unroll(3):
                ids[1 + h] = I[I[Field.surface_tri_indices] + 3 * (b - face) + h]

    @partialmethod
    @T.macro
    def reduce_key(self, world, key, ids, weights):
        from vertex_lab.common.fields import Field

        I = self.integer_view(world)
        meta = I[Field.contact_features]
        edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
        a, b = T.alloc_var("int32", init=key[0]), T.alloc_var("int32", init=key[1])
        if a >= edge and a < face:
            key[0] = self.mesh_feature(world, a - edge, ids, weights, 0, 2)
            key[1] = self.mesh_feature(world, b - edge, ids, weights, 2, 2)
        elif b >= face and b < shape:
            key[1] = self.mesh_feature(world, b - face, ids, weights, 1, 3)
        elif b >= edge and b < face:
            key[1] = self.mesh_feature(world, b - edge, ids, weights, 1, 2)
        if (a < shape or b >= shape) and key[0] > key[1]:
            saved = T.alloc_var("int32", init=key[0])
            key[0], key[1] = key[1], saved

    @partialmethod
    @T.macro
    def geometry_support(self, world, kind, left, right, support):
        from vertex_lab.common.fields import Field, ShapeField as S

        I = self.integer_view(world)
        meta = I[Field.contact_features]
        if kind == 0:
            support[0], support[1] = left, I[meta + 1] + right
        elif kind == 1:
            support[0], support[1] = (
                I[meta] + T.min(left, right),
                I[meta] + T.max(left, right),
            )
        else:
            support[0] = I[meta + 2] + left
            if right >= 0:
                support[0], support[1] = (
                    I[meta + 2] + T.min(left, right),
                    I[meta + 2] + T.max(left, right),
                )
            elif -1 - right < I[I[Field.shape_geometry] + S.triangles]:
                support[1] = I[meta + 1] + (-1 - right)
            else:
                support[1] = -1 - right - I[I[Field.shape_geometry] + S.triangles]

    @partialmethod
    @T.macro
    def primitive_distance(self, w, a, b, result_geometry, feature=None):
        from vertex_lab.common.fields import Field
        from vertex_lab.common.views import leading_slice, local_arrays
        from vertex_lab.contact.geometry import closest_triangle
        from vertex_lab.contact.geometry import pair_distance
        from vertex_lab.model.body_math import pose_matrix, inverse_frame

        ids, weights, normal = (
            result_geometry.ids,
            result_geometry.weights,
            result_geometry.normal,
        )
        points, distance, status = (
            result_geometry.points,
            result_geometry.distance,
            result_geometry.status,
        )
        key = result_geometry.key
        I = self.integer_view(w)
        integration = self.integration
        F = leading_slice(integration.scalars, w)
        Q = leading_slice(integration.positions, w)
        BodyPose = self.body.anchor
        meta = I[Field.shape_geometry]
        Pose = view(
            BodyPose,
            (1, BodyPose.shape[1], BodyPose.shape[2]),
            offset=w * BodyPose.shape[1] * BodyPose.shape[2],
            dtype="float32",
        )
        Positions = view(Q, (1, Q.shape[0], 3), dtype="float32")
        shape_state = ShapeStateData.from_packed(
            I, F, meta, Pose, Positions, shapes=True, data=True, triangles=True
        )
        Shapes, Triangles = shape_state.shapes, shape_state.triangles
        result = T.alloc_local((1, 1, 7), "float32")
        flags = T.alloc_local((1, 1, 2), "int32")
        normals = T.alloc_local((1, 1, 3), "float32")
        if key is not None and feature is None:
            self.geometry_support(w, 2, a, b, key)
        pair_distance(
            shape_state,
            result,
            flags,
            0,
            0,
            a,
            b,
            normals,
            feature,
            None if key is None else (self, w, key, ids, weights),
        )
        status[0] = flags[0, 0, 0]
        distance[0] = result[0, 0, 0]
        for k in T.unroll(3):
            normal[k] = normals[0, 0, k]
        for h in T.unroll(4):
            if key is None:
                weights[h] = 0
            for k in T.unroll(3):
                points[h, k] = 0
        if key is None:
            weights[0], weights[1] = 1, -1
        for side in T.unroll(2):
            shape = a if side == 0 else b
            if shape >= 0:
                body = Shapes[shape, 1]
                R, inverse = local_arrays(2, (3, 3))
                pose_matrix(Pose, 0, body, R)
                if Pose.shape[2] == 12:
                    valid = T.alloc_local((1,), "int32")
                    inverse_frame(R, inverse, valid)
                    if valid[0] == 0:
                        status[0] = 3
                else:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            inverse[i, j] = R[j, i]
                for k in T.unroll(3):
                    points[side, k] = 0
                    for j in T.unroll(3):
                        points[side, k] += inverse[k, j] * (
                            result[0, 0, 1 + 3 * side + j] - Pose[0, body, j]
                        )
        if key is None:
            if b < 0 and (
                (-1 - b < Triangles.shape[0]) if feature is None else (feature[3] >= 0)
            ):
                target, aa, bb, cc, closest, bary = local_arrays(6, (3,), "float32")
                for k in T.unroll(3):
                    origin = Q[
                        Triangles[-1 - b, 0] if feature is None else feature[1], k
                    ]
                    aa[k] = 0
                    bb[k] = (
                        Q[Triangles[-1 - b, 1] if feature is None else feature[2], k]
                        - origin
                    )
                    cc[k] = (
                        Q[Triangles[-1 - b, 2] if feature is None else feature[3], k]
                        - origin
                    )
                    target[k] = result[0, 0, 4 + k] - origin
                closest_triangle(aa, bb, cc, target, closest, bary=bary)
                for h in T.unroll(3):
                    weights[1 + h] = -bary[h]

            elif feature is not None and b < 0 and feature[2] >= 0:
                numerator = T.alloc_var("float32", init=0)
                denominator = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    edge = Q[feature[2], k] - Q[feature[1], k]
                    numerator += (result[0, 0, 4 + k] - Q[feature[1], k]) * edge
                    denominator += edge * edge
                t = T.min(1.0, T.max(0.0, numerator / T.max(denominator, 1e-30)))
                weights[1], weights[2] = -(1 - t), -t

    @partialmethod
    @T.macro
    def prepare_mesh(
        self, world, kind, left, right, ids, x, lo, hi, ownership, canonical=False
    ):
        from vertex_lab.contact.geometry import mesh_ids
        from vertex_lab.common.fields import Field
        from vertex_lab.common.views import leading_slice
        from vertex_lab.model.body_math import pair_ownership

        predict = 0 if canonical else self.predict
        integers = self.integer_view(world)
        integration = self.integration
        scalars = leading_slice(integration.scalars, world)
        positions = leading_slice(integration.positions, world)
        mesh_ids(integers, kind, left, right, ids)
        if canonical and kind == 1:
            for side in T.unroll(2):
                aa, bb = ids[2 * side], ids[2 * side + 1]
                saved = T.alloc_var("int32", init=T.min(aa, bb))
                ids[2 * side + 1] = T.max(aa, bb)
                ids[2 * side] = saved
        pair_ownership(integers, ids, ownership)
        valid = T.alloc_var("int32", init=1 - ownership[0])
        if kind == 0:
            for h in T.unroll(1, 4):
                if ids[0] == ids[h]:
                    valid = 0
        else:
            if left == right:
                valid = 0
            for a in T.unroll(2):
                for b in T.unroll(2):
                    if ids[a] == ids[b + 2]:
                        valid = 0
        for h in T.unroll(4):
            for k in T.unroll(3):
                x[h, k] = positions[ids[h], k]
                future = T.if_then_else(
                    predict != 0,
                    scalars[integers[Field.inertia] + ids[h] * 3 + k],
                    x[h, k],
                )
                lo[h, k] = T.min(x[h, k], future)
                hi[h, k] = T.max(x[h, k], future)
        return valid
