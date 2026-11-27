"""Compile-time contact arguments. Device calls retain their flat tensor ABI."""
from __future__ import annotations


from dataclasses import dataclass
from typing import TYPE_CHECKING
import cutlass
from cutlass import cute

# ruff: noqa: E741

from vertex_lab.common.views import leading_slice, view

if TYPE_CHECKING:
    pass

class ShapeStateData:
    pose: cute.Tensor
    positions: cute.Tensor
    motion: cute.Tensor
    shapes: cute.Tensor
    data: cute.Tensor
    vertices: cute.Tensor
    radii: cute.Tensor
    triangles: cute.Tensor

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
                dtype=cutlass.Int32,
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
                dtype=cutlass.Int32,
            )
        return state


@dataclass(frozen=True)
class MotionBoundsData:
    integers: cute.Tensor
    displacement: cute.Tensor
    world: cutlass.Int32 | int
    curved: bool
    analytic: bool


@cute.jit
def packet4(destination, source, store=False):
    destination_view = cute.make_tensor(destination, cute.make_layout(4))
    source_view = cute.make_tensor(source, cute.make_layout(4))
    for k in cutlass.range_constexpr(4):
        destination_view[k] = source_view[k]


@dataclass(frozen=True)
class ContactGeometryData:
    ids: cute.Tensor | None
    weights: cute.Tensor
    normal: cute.Tensor
    points: cute.Tensor | None = None
    distance: cute.Tensor | None = None
    status: cute.Tensor | None = None
    key: cute.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class ContactPairData(ContactGeometryData):
    kind: cutlass.Int32 | int
    left: cutlass.Int32 | int
    right: cutlass.Int32 | int


@dataclass(frozen=True)
class DATPairData:
    kind: cutlass.Int32 | int
    coefficients: cute.Tensor
    gaps: cute.Tensor
    owners: cute.Tensor
    ids: cute.Tensor | None = None
    normal: cute.Tensor | None = None


@cute.jit
def _mesh_feature(world, face, ids, weights, start, count, *, source_integers: cute.Tensor):
    from vertex_lab.common.fields import Field

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    active = cutlass.Int32(0)
    vertex = cutlass.Int32(-1)
    missing = cutlass.Int32(0)
    for h in cutlass.range_constexpr(count):
        if weights[start + h] != 0:
            active += 1
            vertex = ids[start + h]
        else:
            missing = h
    feature = cutlass.Int32(vertex)
    if active == 2:
        if count == 3:
            feature = I[meta + 3 + 3 * face + missing]
        else:
            feature = I[meta] + face
    elif active == 3:
        feature = I[meta + 1] + face
    return feature



@cute.jit
def _classify(world, kind, left, right, ids, weights, key, *, source_integers: cute.Tensor):
    from vertex_lab.common.fields import Field, ShapeField as S

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    if kind == 0:
        key[0] = ids[0]
        key[1] = _mesh_feature(world, right, ids, weights, 1, 3, source_integers=source_integers)
    elif kind == 1:
        key[0] = _mesh_feature(world, left, ids, weights, 0, 2, source_integers=source_integers)
        key[1] = _mesh_feature(world, right, ids, weights, 2, 2, source_integers=source_integers)
    else:
        key[0] = I[meta + 2] + left
        if right >= 0:
            key[1] = I[meta + 2] + right
        elif -1 - right < I[I[Field.shape_geometry] + S.triangles]:
            key[1] = _mesh_feature(world, -1 - right, ids, weights, 1, 3, source_integers=source_integers)
        else:
            key[1] = ids[1]
            # Mesh: point precedes edge/face; equal-kind pairs use feature order.
            # Shape-mesh always keeps the shape first; shape-shape uses feature order.
    if (kind < 2 or key[1] >= I[meta + 2]) and key[0] > key[1]:
        saved = cutlass.Int32(key[0])
        key[0], key[1] = key[1], saved



@cute.jit
def _feature_ids(world, a, b, ids, analytic=False, *, source_integers: cute.Tensor):
    from vertex_lab.common.fields import Field, ShapeField as S

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
    for h in cutlass.range_constexpr(4):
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
        ids[0], ids[1] = min(u, v), max(u, v)
    offset = (2 if a >= edge and a < face else 1)
    if b < edge:
        ids[offset] = b
    elif b < face:
        u = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 2]
        v = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 3]
        ids[offset], ids[offset + 1] = min(u, v), max(u, v)
    elif b < shape:
        for h in cutlass.range_constexpr(3):
            ids[1 + h] = I[I[Field.surface_tri_indices] + 3 * (b - face) + h]



@cute.jit
def _reduce_key(world, key, ids, weights, *, source_integers: cute.Tensor):
    from vertex_lab.common.fields import Field

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
    a, b = cutlass.Int32(key[0]), cutlass.Int32(key[1])
    if a >= edge and a < face:
        key[0] = _mesh_feature(world, a - edge, ids, weights, 0, 2, source_integers=source_integers)
        key[1] = _mesh_feature(world, b - edge, ids, weights, 2, 2, source_integers=source_integers)
    elif b >= face and b < shape:
        key[1] = _mesh_feature(world, b - face, ids, weights, 1, 3, source_integers=source_integers)
    elif b >= edge and b < face:
        key[1] = _mesh_feature(world, b - edge, ids, weights, 1, 2, source_integers=source_integers)
    if (a < shape or b >= shape) and key[0] > key[1]:
        saved = cutlass.Int32(key[0])
        key[0], key[1] = key[1], saved



@cute.jit
def _geometry_support(world, kind, left, right, support, *, source_integers: cute.Tensor):
    from vertex_lab.common.fields import Field, ShapeField as S

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    if kind == 0:
        support[0], support[1] = left, I[meta + 1] + right
    elif kind == 1:
        support[0], support[1] = (
            I[meta] + min(left, right),
            I[meta] + max(left, right),
        )
    else:
        support[0] = I[meta + 2] + left
        if right >= 0:
            support[0], support[1] = (
                I[meta + 2] + min(left, right),
                I[meta + 2] + max(left, right),
            )
        elif -1 - right < I[I[Field.shape_geometry] + S.triangles]:
            support[1] = I[meta + 1] + (-1 - right)
        else:
            support[1] = -1 - right - I[I[Field.shape_geometry] + S.triangles]



@cute.jit
def _primitive_distance(w, a, b, result_geometry, feature=None, *, source_integers: cute.Tensor, source_scalars: cute.Tensor, source_positions: cute.Tensor, source_pose: cute.Tensor):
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
    I = leading_slice(source_integers, w)
    F = leading_slice(source_scalars, w)
    Q = leading_slice(source_positions, w)
    BodyPose = source_pose
    meta = I[Field.shape_geometry]
    Pose = view(
        BodyPose,
        (1, cute.size(BodyPose, mode=[1]), cute.size(BodyPose, mode=[2])),
        offset=w * cute.size(BodyPose, mode=[1]) * cute.size(BodyPose, mode=[2]),
        dtype=cutlass.Float32,
    )
    Positions = view(Q, (1, cute.size(Q, mode=[0]), 3), dtype=cutlass.Float32)
    shape_state = ShapeStateData.from_packed(
        I, F, meta, Pose, Positions, shapes=True, data=True, triangles=True
    )
    Shapes, Triangles = shape_state.shapes, shape_state.triangles
    result = cute.make_rmem_tensor(cute.make_layout((1, 1, 7)), cutlass.Float32)
    flags = cute.make_rmem_tensor(cute.make_layout((1, 1, 2)), cutlass.Int32)
    normals = cute.make_rmem_tensor(cute.make_layout((1, 1, 3)), cutlass.Float32)
    if cutlass.const_expr(key is not None and feature is None):
        _geometry_support(w, 2, a, b, key, source_integers=source_integers)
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
        None if key is None else (source_integers, w, key, ids, weights),
    )
    status[0] = flags[0, 0, 0]
    distance[0] = result[0, 0, 0]
    for k in cutlass.range_constexpr(3):
        normal[k] = normals[0, 0, k]
    for h in cutlass.range_constexpr(4):
        if cutlass.const_expr(key is None):
            weights[h] = 0.0
        for k in cutlass.range_constexpr(3):
            points[h, k] = 0.0
    if cutlass.const_expr(key is None):
        weights[0], weights[1] = 1.0, -1.0
    for side in cutlass.range_constexpr(2):
        shape = a if side == 0 else b
        if shape >= 0:
            body = Shapes[shape, 1]
            R, inverse = local_arrays(2, (3, 3))
            pose_matrix(Pose, 0, body, R)
            if cute.size(Pose, mode=[2]) == 12:
                valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                inverse_frame(R, inverse, valid)
                if valid[0] == 0:
                    status[0] = 3
            else:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        inverse[i, j] = R[j, i]
            for k in cutlass.range_constexpr(3):
                points[side, k] = 0.0
                for j in cutlass.range_constexpr(3):
                    points[side, k] += inverse[k, j] * (
                        result[0, 0, 1 + 3 * side + j] - Pose[0, body, j]
                    )
    if cutlass.const_expr(key is None):
        if b < 0 and (
            (-1 - b < cute.size(Triangles, mode=[0])) if feature is None else (feature[3] >= 0)
        ):
            target, aa, bb, cc, closest, bary = local_arrays(6, (3,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                origin = Q[
                    Triangles[-1 - b, 0] if feature is None else feature[1], k
                ]
                aa[k] = 0.0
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
            for h in cutlass.range_constexpr(3):
                weights[1 + h] = -bary[h]

        elif cutlass.const_expr(feature is not None):

            assert feature is not None
            if b < 0 and feature[2] >= 0:
                numerator = cutlass.Float32(0)
                denominator = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    edge = Q[feature[2], k] - Q[feature[1], k]
                    numerator += (result[0, 0, 4 + k] - Q[feature[1], k]) * edge
                    denominator += edge * edge
                t = min(1.0, max(0.0, numerator / max(denominator, 1e-30)))
                weights[1], weights[2] = -(1 - t), -t



@cute.jit
def _prepare_mesh(world, kind, left, right, ids, x, lo, hi, ownership, canonical=False, predict=0, *, source_integers: cute.Tensor, source_scalars: cute.Tensor, source_positions: cute.Tensor):
    from vertex_lab.contact.geometry import mesh_ids
    from vertex_lab.common.fields import Field
    from vertex_lab.common.views import leading_slice
    from vertex_lab.model.body_math import pair_ownership

    predict = 0 if canonical else predict
    integers = leading_slice(source_integers, world)
    scalars = leading_slice(source_scalars, world)
    positions = leading_slice(source_positions, world)
    mesh_ids(integers, kind, left, right, ids)
    if canonical and kind == 1:
        for side in cutlass.range_constexpr(2):
            aa, bb = ids[2 * side], ids[2 * side + 1]
            saved = cutlass.Int32(min(aa, bb))
            ids[2 * side + 1] = max(aa, bb)
            ids[2 * side] = saved
    pair_ownership(integers, ids, ownership)
    valid = cutlass.Int32(1 - ownership[0])
    if kind == 0:
        for h in cutlass.range_constexpr(1, 4):
            if ids[0] == ids[h]:
                valid = 0
    else:
        if left == right:
            valid = 0
        for a in cutlass.range_constexpr(2):
            for b in cutlass.range_constexpr(2):
                if ids[a] == ids[b + 2]:
                    valid = 0
    for h in cutlass.range_constexpr(4):
        for k in cutlass.range_constexpr(3):
            x[h, k] = positions[ids[h], k]
            future = (scalars[integers[Field.inertia] + ids[h] * 3 + k] if predict != 0 else x[h, k])
            lo[h, k] = min(x[h, k], future)
            hi[h, k] = max(x[h, k], future)
    return valid
