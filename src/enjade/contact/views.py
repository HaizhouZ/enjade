"""Compile-time contact arguments. Device calls retain their flat tensor ABI."""
from __future__ import annotations


from dataclasses import dataclass, replace
import cutlass
from cutlass import cute
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op

# ruff: noqa: E741

from enjade.common.fields import Field, ShapeField as S
from enjade.common.views import leading_slice, view


# Layouts are keyed by the kernel field name, independent of argument order.
_FIELDS = {
    (1, "i"): """
        body_mode candidates_ActiveCount data_query_sizes history_free_count mpm_grid_ids mpm_layout
        plane_data_counts plane_vertices
    """,
    (2, "f"): """
        area_weight assembly_data_bulk_diagonal body_factor caps compliance data_cache_motion
        data_saved_settings data_search_motion factors integration_factors integration_scalars
        integration_settings iteration_Caps iteration_Next iteration_Previous mpm_weights
        pages_search_motion scalars search_data_search_motion
    """,
    (2, "i"): """
        Counts Cursor Dirty Entries Kind Leaf LevelRanges Levels Offsets Parents
        assembly_data_contact_ends assembly_data_contact_sources assembly_data_diagnostic
        candidates_Active candidates_I cursor data_Counts data_DependencyMask data_control
        data_node_dirty data_vertex_dirty degrees header heads history_births history_control
        history_free history_numeric_counts history_corner_masks history_previous
        history_response_heads history_rows history_seen integers integration_integers
        integration_status mpm_mapped pages_Changed pages_Counts pages_DependencyMask pages_Free
        pages_Heads pages_Lengths pages_Sizes pages_State pages_control pages_node_dirty
        pages_vertex_dirty search_data_control search_data_Sizes search_pages_Sizes status
    """,
    (3, "f"): """
        data_point_motion pages_point_motion Bounds Values body_anchor body_curve body_motion body_points body_prior body_trial bounds
        candidates_Coefficients candidates_Geometry data_anchor data_coverage data_rest
        data_search_delta delta displacement geometry history_data history_response_geometry
        history_state history_weights predictor inputs integration_anchor integration_displacement
        integration_positions integration_trial plane_compliance plane_data_compliance plane_data_table
        plane_depth plane_table table tangent_compliance trial trial_pose
    """,
    (3, "i"): """
        Owners QueryPlan Tree data_Queue data_Raw data_guard_partial data_query_rows history_ids
        history_keys links pages_Canonical pages_Mask pages_Pages pages_Queue pages_Raw
        plane_active plane_data_active search_data_Queue search_pages_Queue
    """,
    (4, "f"): """
        Dop body_basis plane_data_state plane_data_tangent_compliance plane_recovered plane_state
        plane_tangent
    """,
    (4, "i"): "Wide",
}
_LAYOUTS = {name: layout for layout, fields in _FIELDS.items() for name in fields.split()}


def contact_layout(name):
    return _LAYOUTS[name.removeprefix("arg_")]


def search_layout(name):
    # BVH node boxes have an extra side dimension compared with DAT row bounds.
    return (4, "f") if name == "arg_Bounds" else contact_layout(name)


@dsl_user_op
def block_any(predicate, *, loc=None, ip=None):
    """CUDA __syncthreads_or, including its block barrier."""
    return cutlass.Boolean(nvvm.barrier_cta_red(
        cutlass.Boolean(predicate).ir_value(loc=loc, ip=ip),
        cutlass.Int32(0).ir_value(loc=loc, ip=ip),
        nvvm.BarrierReduxKind.OR, aligned=True, loc=loc, ip=ip))


def shared_arrays(mem, count, dtype, layout):
    """Allocate distinct shared buffers with one layout at trace time."""
    return tuple(mem.allocate_tensor(dtype, layout) for _ in range(count))


@cute.jit
def world_block(data, world):
    """Select one world while preserving the leading batch dimension."""
    n, width = cute.size(data, mode=[1]), cute.size(data, mode=[2])
    return view(data, (1, n, width), offset=world * n * width, dtype=cutlass.Float32)


@cute.jit
def element_ptr(tensor, *coords):
    """Address a tensor element for a device atomic."""
    offset = sum(i * cute.get(tensor.stride, mode=[k]) for k, i in enumerate(coords))
    return tensor.iterator + offset


@dataclass
class ShapeStateData:
    pose: cute.Tensor | None = None
    shapes: cute.Tensor | None = None
    data: cute.Tensor | None = None
    positions: cute.Tensor | None = None
    triangles: cute.Tensor | None = None
    motion: cute.Tensor | None = None
    vertices: cute.Tensor | None = None
    radii: cute.Tensor | None = None

    packed: tuple | None = None

    def with_pose(self, pose):
        return replace(self, pose=pose)

    @classmethod
    def from_packed(cls, I, F, pose, *, positions=None, motion=None, extended=True):
        """Pair distances need triangle connectivity, swept bounds need support vertices."""
        meta = I[Field.shape_geometry]
        count = I[meta + S.count]
        shapes = view(I, (count, S.shape_stride), offset=I[meta + S.shapes], dtype=cutlass.Int32)
        data = view(F, (count, S.data_stride), offset=I[meta + S.data])
        vertices = view(F, (I[meta + S.vertices], 3), offset=I[meta + S.points])
        if motion is not None:
            radii = view(F, (count,), offset=I[meta + S.radii])
            return cls(pose, shapes, data, motion=motion, vertices=vertices, radii=radii)
        triangles = view(I, (I[meta + S.triangles], 3), offset=I[Field.surface_tri_indices], dtype=cutlass.Int32)
        return cls(pose, shapes, data, positions=positions, triangles=triangles, vertices=vertices, packed=(I, F) if extended else None)


@dataclass(frozen=True)
class MotionBoundsData:
    integers: cute.Tensor
    displacement: cute.Tensor
    world: cutlass.Int32 | int
    curved: bool
    analytic: bool


@cute.jit
def copy_packet(destination, source):
    destination_view = cute.make_tensor(destination, cute.make_layout(8))
    source_view = cute.make_tensor(source, cute.make_layout(8))
    for k in cutlass.range_constexpr(8):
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
    geometry: cute.Tensor | None = None


@cute.jit
def _mesh_feature(world, face, ids, weights, start, count, *, source_integers: cute.Tensor):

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
def _feature_ids(world, a, b, ids, analytic=False, *, source_integers: cute.Tensor):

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

    I = leading_slice(source_integers, world)
    meta = I[Field.contact_features]
    if kind == 0:
        support[0], support[1] = left, I[meta + 1] + right
    elif kind == 1:
        support[0], support[1] = (I[meta] + min(left, right), I[meta] + max(left, right))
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
def canonical_distance(state, result, flags, row, a, b, normals, canonical):
    from enjade.contact.geometry import pair_distance

    # Recompute the witness on each reduced carrier so hash insertion order
    # cannot select the normal or material point. Dimension only decreases.
    key, ids = canonical[2], canonical[3]
    refine = cutlass.Boolean(True)
    while refine:
        carrier = cutlass.Int32(key[1])
        pair_distance(state, result, flags, row, 0, a, b, normals, ids, canonical)
        refine = b < 0 and flags[row, 0, 0] == 1 and key[1] < carrier


@cute.jit
def _primitive_distance(w, a, b, result_geometry, feature=None, *, mesh_support=True, extended=True, source_integers: cute.Tensor, source_scalars: cute.Tensor, source_positions: cute.Tensor, source_pose: cute.Tensor):
    from enjade.common.views import leading_slice, local_arrays
    from enjade.contact.geometry import mesh_weights, pair_distance
    from enjade.model.body_math import pose_matrix, inverse_frame

    ids, weights, normal = (result_geometry.ids, result_geometry.weights, result_geometry.normal)
    points, distance, status = (
        result_geometry.points,
        result_geometry.distance,
        result_geometry.status,
    )
    key = result_geometry.key
    I = leading_slice(source_integers, w)
    F = leading_slice(source_scalars, w)
    Q = leading_slice(source_positions, w)
    Pose = world_block(source_pose, w)
    Positions = view(Q, (1, cute.size(Q, mode=[0]), 3), dtype=cutlass.Float32)
    shape_state = ShapeStateData.from_packed(I, F, Pose, positions=Positions, extended=extended)
    Shapes, Triangles = shape_state.shapes, shape_state.triangles
    result = cute.make_rmem_tensor(cute.make_layout((1, 1, 7)), cutlass.Float32)
    flags = cute.make_rmem_tensor(cute.make_layout((1, 1, 2)), cutlass.Int32)
    normals = cute.make_rmem_tensor(cute.make_layout((1, 1, 3)), cutlass.Float32)
    if cutlass.const_expr(key is not None and feature is None):
        _geometry_support(w, 2, a, b, key, source_integers=source_integers)
    if cutlass.const_expr(key is not None and mesh_support):
        canonical_distance(shape_state, result, flags, 0, a, b, normals,
                           (source_integers, w, key, ids, weights))
    else:
        pair_distance(shape_state, result, flags, 0, 0, a, b, normals, feature,
                      None if key is None else (source_integers, w, key, ids, weights),
                      mesh_support)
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
                valid, = local_arrays(1, (1,), cutlass.Int32)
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
        if b < 0:
            witness, = local_arrays(1)
            for k in cutlass.range_constexpr(3):
                witness[k] = result[0, 0, 4 + k]
            if cutlass.const_expr(feature is not None):
                mesh_weights(Positions, 0, feature, weights, witness)
            elif -1 - b < cute.size(Triangles, mode=[0]):
                face, = local_arrays(1, (4,), cutlass.Int32)
                for h in cutlass.range_constexpr(3):
                    face[h + 1] = Triangles[-1 - b, h]
                mesh_weights(Positions, 0, face, weights, witness)


@cute.jit
def mesh_eligible(integers, kind, ids, ownership):
    from enjade.model.body_math import pair_ownership
    pair_ownership(integers, ids, ownership)
    a, b, c, d = ids[0], ids[1], ids[2], ids[3]
    valid = ownership[0] == 0 and a != c and a != d
    mask = integers[Field.collision_vertex_mask]
    if mask != 0:
        for k in cutlass.range_constexpr(4):
            valid = valid and integers[mask + ids[k]] != 0
    # All vertices of one rigid section share an endpoint. Do not
    # constrain a cap against itself or an edge attached to that cap.
    width = integers[Field.section_width]
    if width > 0:
        start, end = integers[Field.section_start], integers[Field.section_end]
        if a >= start and a < end and c >= start and c < end:
            ra, rc = (a - start) // width, (c - start) // width
            rb, rd = (b - start) // width, (d - start) // width
            if kind == 0:
                valid = valid and not (ra == rb and ra == rc and ra == rd)
            else:
                valid = valid and not ((ra == rb and (ra == rc or ra == rd))
                                       or (rc == rd and (rc == ra or rc == rb)))
    # A retired soft feature has a single repeated vertex. Rigid analytic
    # proxies also use repeated IDs and still need their shape query.
    if kind == 0:
        valid = valid and a != b and (c != d or c >= integers[Field.soft_vertex_count])
    else:
        valid = valid and a != b and c != d and b != c and b != d
    return valid


@cute.jit
def _prepare_mesh(I, F, positions, kind, left, right, ids, x, radius, predict=None):
    """Check a static contact box or the predicted DAT sweep before narrow phase."""
    from enjade.contact.geometry import mesh_ids
    from enjade.common.views import local_arrays

    mesh_ids(I, kind, left, right, ids)
    if cutlass.const_expr(predict is None):
        if kind == 1:
            for side in cutlass.range_constexpr(2):
                a, b = ids[2 * side], ids[2 * side + 1]
                ids[2 * side], ids[2 * side + 1] = min(a, b), max(a, b)
    ownership, = local_arrays(1, (2,), cutlass.Int32)
    valid = mesh_eligible(I, kind, ids, ownership)
    lo, hi = local_arrays(2, (4,))
    for k in cutlass.range_constexpr(3):
        for h in cutlass.range_constexpr(4):
            v = ids[h]
            current = positions[v, k]
            x[h, k] = current
            future = current
            if cutlass.const_expr(predict is not None):
                if predict != 0:
                    future = F[I[Field.inertia] + v * 3 + k]
            lo[h], hi[h] = min(current, future), max(current, future)
        amin, amax = lo[0], hi[0]
        bmin, bmax = min(lo[2], lo[3]), max(hi[2], hi[3])
        if kind == 0:
            bmin, bmax = min(lo[1], bmin), max(hi[1], bmax)
        else:
            amin, amax = min(amin, lo[1]), max(amax, hi[1])
        # Keep the original rounding at both thresholds.
        if cutlass.const_expr(predict is None):
            if amin > bmax + radius or amax < bmin - radius:
                valid = False
        else:
            if max(amin - bmax, bmin - amax) > radius:
                valid = False
    return valid, ownership[1]


@cute.jit
def grid_stride():
    width = cute.arch.block_dim()[0]
    return cute.arch.block_idx()[0] * width + cute.arch.thread_idx()[0], width * cute.arch.grid_dim()[0]


@cute.jit
def column(bases: cute.Tensor, i, k):
    return bases[2 * i + k // 7] + k % 7
