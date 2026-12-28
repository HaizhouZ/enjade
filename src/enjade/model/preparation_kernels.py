"""Model-owned initialization; the physical solver kernels are unchanged."""

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
import cuda.bindings.driver as cuda

from enjade.aot.declarations import kernel_exports, variants
from enjade.common.device import key_lower_bound
from enjade.common.math import determinant, nextafter
from enjade.common.views import local_arrays
from enjade.model.body_math import quaternion_matrix


@cute.kernel
def _components(TriIndices: cute.Tensor, Parent: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        triangle = _block * 128 + _lane
        if triangle < cute.size(TriIndices, mode=[0]):
            for corner in cutlass.range(1, cute.size(TriIndices, mode=[1])):
                a = cutlass.Int32(TriIndices[triangle, 0])
                b = cutlass.Int32(TriIndices[triangle, corner]
                )
                done = cutlass.Boolean(False)
                while not done:
                    while cutlass.Int32(Parent[a]) != a:
                        a = cutlass.Int32(Parent[a])
                    while cutlass.Int32(Parent[b]) != b:
                        b = cutlass.Int32(Parent[b])
                    if a == b:
                        done = True
                    else:
                        high, low = max(a, b), min(a, b)
                        old = cutlass.Int32(cute.arch.atomic_min(Parent.iterator + high * cute.get(Parent.stride, mode=[0]), low))
                        if old == high:
                            done = True
                        else:
                            a, b = old, cutlass.Int32(low)


@cute.kernel
def _contact_area_initial(TriAreas: cute.Tensor, Offsets: cute.Tensor, Entries: cute.Tensor, Owners: cute.Tensor, Meta: cute.Tensor, Result: cute.Tensor, Labels: cute.Tensor, Error: cute.Tensor, soft: cutlass.Int32, reference: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        vertex = _block * 128 + _lane
        if vertex < cute.size(Result, mode=[0]):
            if vertex < soft:
                value = cutlass.Float32(0)
                entry = cutlass.Int32(Offsets[vertex])
                while entry < cutlass.Int32(Offsets[vertex + 1]):
                    value += cutlass.Float32(TriAreas[cutlass.Int32(Entries[entry]) // 3]) / 3
                    entry += 1
                if value <= 0:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
                Result[vertex] = cutlass.Float32(value / reference)
            else:
                Result[vertex] = cutlass.Float32(1)
                Labels[vertex] = Meta[0] + cutlass.Int32(Owners[vertex])


@cute.kernel
def _plate_bending_kernel(TriIndices: cute.Tensor, TriAreas: cute.Tensor, EdgeIndices: cute.Tensor, EdgeRestLength: cute.Tensor, EdgeBendingProperties: cute.Tensor, Offsets: cute.Tensor, Entries: cute.Tensor, modulus: cutlass.Float32, damping: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        edge = _block * 128 + _lane
        if edge < cute.size(EdgeIndices, mode=[0]):
            if cutlass.Int32(EdgeIndices[edge, 1]) >= 0:
                u, v = cutlass.Int32(EdgeIndices[edge, 2]), cutlass.Int32(EdgeIndices[edge, 3])
                area = cutlass.Float32(0)
                entry = cutlass.Int32(Offsets[u])
                while entry < cutlass.Int32(Offsets[u + 1]):
                    triangle = cutlass.Int32(Entries[entry]) // 3
                    contains = cutlass.Boolean(False)
                    for i in cutlass.range_constexpr(3):
                        contains = (
                            contains or TriIndices[triangle, i] == v
                        )
                    if contains:
                        area += cutlass.Float32(TriAreas[triangle])
                    entry += 1
                EdgeBendingProperties[edge, 0] = cutlass.Float32(
                    modulus * cutlass.Float32(EdgeRestLength[edge]) / area
                )
            EdgeBendingProperties[edge, 1] = cutlass.Float32(
                EdgeBendingProperties[edge, 0] * cutlass.Float32(damping)
            )



@variants(())
@cute.jit
def components(
    triindices: cute.Tensor,
    parent: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(triindices, mode=[0]) > 0:
        _components(triindices, parent).launch(
            grid=[cute.ceil_div(cute.size(triindices, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def contact_area_initial(
    triareas: cute.Tensor,
    offsets: cute.Tensor,
    entries: cute.Tensor,
    owners: cute.Tensor,
    meta: cute.Tensor,
    result: cute.Tensor,
    labels: cute.Tensor,
    error: cute.Tensor,
    soft: cutlass.Int32,
    reference: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(result, mode=[0]) > 0:
        _contact_area_initial(triareas, offsets, entries, owners, meta, result, labels, error, soft, reference).launch(
            grid=[cute.ceil_div(cute.size(result, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def plate_bending_kernel(
    triindices: cute.Tensor,
    triareas: cute.Tensor,
    edgeindices: cute.Tensor,
    edgerestlength: cute.Tensor,
    edgebendingproperties: cute.Tensor,
    offsets: cute.Tensor,
    entries: cute.Tensor,
    modulus: cutlass.Float32,
    damping: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(edgeindices, mode=[0]) > 0:
        _plate_bending_kernel(triindices, triareas, edgeindices, edgerestlength, edgebendingproperties, offsets, entries, modulus, damping).launch(
            grid=[cute.ceil_div(cute.size(edgeindices, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@cute.kernel
def _scale(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    factor: cutlass.Float32,
):

    _block = cute.arch.block_idx()[0]
    _lane = cute.arch.thread_idx()[0]
    index = _block * 128 + _lane
    if index < cute.size(A, mode=[0]):
        A[index] = A[index] * A.element_type(factor)


@cute.kernel
def _incidence_keys(
    Rows: cute.Tensor,
    Keys: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Rows, mode=[0]):
        Keys[index, 0] = cutlass.Uint32(Rows[index])


@cute.kernel
def _incidence_offsets(
    Rows: cute.Tensor,
    Offsets: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Rows, mode=[0]):
        vertex = cutlass.Int32(Rows[index])
        if vertex >= 0:
            cute.arch.atomic_add(Offsets.iterator + (vertex + 1) * cute.get(Offsets.stride, mode=[0]), cutlass.Int32(1))


@cute.kernel
def _tag_components(parent, flags):
    vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if vertex < cute.size(parent, mode=[0]):
        root = cutlass.Int32(vertex)
        while parent[root] != root:
            root = parent[root]
        # Runtime only. Leave the free and prescribed flags unchanged.
        flags[vertex] = (flags[vertex] & 3) | ((root + 1) << 2)


@variants(())
@cute.jit
def tag_components(parent: cute.Tensor, flags: cute.Tensor, stream: cuda.CUstream):
    _tag_components(parent, flags).launch(
        grid=[cute.ceil_div(cute.size(parent, mode=[0]), 128), 1, 1],
        block=[128, 1, 1], stream=stream,
    )


@cute.kernel
def _component_keys(
    Parent: cute.Tensor,
    Keys: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Parent, mode=[0]):
        root = cutlass.Int32(index)
        while cutlass.Int32(Parent[root]) != root:
            root = cutlass.Int32(Parent[root])
        Keys[index, 0] = cutlass.Uint32(root)


@cute.kernel
def _topology_keys(
    Edges: cute.Tensor,
    Keys: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Edges, mode=[0]):
        u, v = cutlass.Int32(Edges[index, 2]), cutlass.Int32(Edges[index, 3])
        Keys[index, 0], Keys[index, 1] = (
            cutlass.Uint32(min(u, v)),
            cutlass.Uint32(max(u, v)),
        )


@variants(("float32",))
@cute.jit
def scale(dtype: cutlass.Constexpr, data: cute.Tensor, factor: cutlass.Float32, stream: cuda.CUstream):
    if cute.size(data, mode=[0]) > 0:
        _scale(dtype, data, factor).launch(grid=[cute.ceil_div(cute.size(data, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def incidence_keys(rows: cute.Tensor, keys: cute.Tensor, stream: cuda.CUstream):
    if cute.size(rows, mode=[0]) > 0:
        _incidence_keys(rows, keys).launch(grid=[cute.ceil_div(cute.size(rows, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def incidence_offsets(rows: cute.Tensor, offsets: cute.Tensor, stream: cuda.CUstream):
    if cute.size(rows, mode=[0]) > 0:
        _incidence_offsets(rows, offsets).launch(grid=[cute.ceil_div(cute.size(rows, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def component_keys(parent: cute.Tensor, keys: cute.Tensor, stream: cuda.CUstream):
    if cute.size(parent, mode=[0]) > 0:
        _component_keys(parent, keys).launch(grid=[cute.ceil_div(cute.size(parent, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def topology_keys(edges: cute.Tensor, keys: cute.Tensor, stream: cuda.CUstream):
    if cute.size(edges, mode=[0]) > 0:
        _topology_keys(edges, keys).launch(grid=[cute.ceil_div(cute.size(edges, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _topology_features(
    Triangles: cute.Tensor,
    Keys: cute.Tensor,
    Order: cute.Tensor,
    Features: cute.Tensor,
    Error: cute.Tensor,
    vertex_count: cutlass.Int32,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index == 0:
            Features[0], Features[1], Features[2] = (
                vertex_count,
                vertex_count + cute.size(Order, mode=[0]),
                vertex_count + cute.size(Order, mode=[0]) + cute.size(Triangles, mode=[0]),
            )
        if index < cute.size(Order, mode=[0]) and index > 0:
            prev, curr = cutlass.Int32(Order[index - 1]), cutlass.Int32(Order[index])
            if Keys[prev, 0] == Keys[curr, 0] and Keys[prev, 1] == Keys[curr, 1]:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
        if index < cute.size(Triangles, mode=[0]):
            proxy = (
                cutlass.Int32(Triangles[index, 0]) == cutlass.Int32(Triangles[index, 1])
                and cutlass.Int32(Triangles[index, 0]) == cutlass.Int32(Triangles[index, 2])
            )
            for h in cutlass.range_constexpr(3):
                u, v = (
                    cutlass.Int32(Triangles[index, (h + 1) % 3]),
                    cutlass.Int32(Triangles[index, (h + 2) % 3]),
                )
                low, high = cutlass.Uint32(min(u, v)), cutlass.Uint32(max(u, v))
                begin = key_lower_bound(Keys, Order, low, high)
                result = cutlass.Int32(-1)
                if not proxy:
                    if begin < cute.size(Order, mode=[0]):
                        row = cutlass.Int32(Order[begin])
                        if Keys[row, 0] == low and Keys[row, 1] == high:
                            result = vertex_count + row
                    if result < 0:
                        cute.arch.atomic_or(Error.iterator, cutlass.Int32(2))
                Features[3 + 3 * index + h] = result


@cute.kernel
def _membership_initialize_geometry(
    Mask: cute.Tensor,
    soft: cutlass.Int32,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Mask, mode=[0]):
        Mask[index] = cutlass.Int32(index < soft)


@cute.kernel
def _membership_tetrahedra(
    Tet: cute.Tensor,
    Mask: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Tet, mode=[0]):
        for h in cutlass.range_constexpr(4):
            Mask[cutlass.Int32(Tet[index, h])] = 0


@cute.kernel
def _membership_geometry_surface(
    Tri: cute.Tensor,
    Edge: cute.Tensor,
    Mask: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Tri, mode=[0]):
        for h in cutlass.range_constexpr(3):
            Mask[cutlass.Int32(Tri[index, h])] = 1
    if index < cute.size(Edge, mode=[0]):
        for h in cutlass.range_constexpr(2):
            vertex = cutlass.Int32(Edge[index, h + 2])
            if vertex >= 0:
                Mask[vertex] = 1


@cute.kernel
def _membership_explicit(
    Explicit: cute.Tensor,
    Mask: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Mask, mode=[0]):
        Mask[index] = cutlass.Int32(Mask[index]) & cutlass.Int32(Explicit[index])


@cute.kernel
def _contact_flags(plane, mask, flags):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(mask, mode=[0]):
        # -2 is a spare point with no plane sample. Keep all mesh members.
        flags[i] = cutlass.Int32(plane[i, 0] != -2 or mask[i] != 0)


@variants(())
@cute.jit
def contact_flags(plane: cute.Tensor, mask: cute.Tensor, flags: cute.Tensor, stream: cuda.CUstream):
    _contact_flags(plane, mask, flags).launch(
        grid=(cute.ceil_div(cute.size(mask, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _contact_sites(prefix, vertices, slots, ranges, soft):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(prefix, mode=[0]):
        count = prefix[i]
        before = cutlass.Int32(0)
        if i > 0:
            before = prefix[i - 1]
        if count != before:
            vertices[count - 1] = i
            if i >= soft:
                slots[count - 1 - soft] = i - soft
    if i < cute.size(ranges, mode=[0]):
        end = cutlass.Int32(ranges[i])
        if end > 0:
            ranges[i] = prefix[soft + end - 1] - soft


@variants(())
@cute.jit
def contact_sites(prefix: cute.Tensor, vertices: cute.Tensor, slots: cute.Tensor, ranges: cute.Tensor,
                  soft: cutlass.Int32, stream: cuda.CUstream):
    n = max(cute.size(prefix, mode=[0]), cute.size(ranges, mode=[0]))
    _contact_sites(prefix, vertices, slots, ranges, soft).launch(
        grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _pack_vertices(
    Mask: cute.Tensor,
    Prefix: cute.Tensor,
    Vertices: cute.Tensor,
    Meta: cute.Tensor,
    slot: cutlass.Int32,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Mask, mode=[0]):
        # Keep the active prefix in query order. Fill the unused tail from
        # the back so the guard can visit every vertex exactly once.
        active = cutlass.Int32(Prefix[index])
        if cutlass.Int32(Mask[index]) != 0:
            Vertices[active - 1] = index
        else:
            Vertices[cute.size(Mask, mode=[0]) - 1 - index + active] = index
        if index == cute.size(Mask, mode=[0]) - 1:
            Meta[slot] = cutlass.Int32(Prefix[index])


@cute.kernel
def _mesh_edge_second(
    Reps: cute.Tensor,
    Inverse: cute.Tensor,
    Second: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Inverse, mode=[0]):
        group = cutlass.Int32(Inverse[index])
        if index != cutlass.Int32(Reps[group]):
            cute.arch.atomic_max(Second.iterator + group * cute.get(Second.stride, mode=[0]), index)
            cute.arch.atomic_add(Second.iterator + group * cute.get(Second.stride, mode=[0]) + cute.get(Second.stride, mode=[1]), 1)


@cute.kernel
def _mesh_edge_publish(
    Tri: cute.Tensor,
    Reps: cute.Tensor,
    Order: cute.Tensor,
    Second: cute.Tensor,
    Result: cute.Tensor,
    Error: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Order, mode=[0]):
            group = cutlass.Int32(Order[index])
            first = cutlass.Int32(Reps[group])
            t, h = first // 3, first % 3
            u, v = cutlass.Int32(Tri[t, h]), cutlass.Int32(Tri[t, (h + 1) % 3])
            Result[index, 0] = cutlass.Int32(Tri[t, (h + 2) % 3])
            Result[index, 1] = -1
            Result[index, 2], Result[index, 3] = u, v
            if cutlass.Int32(Second[group, 1]) > 1:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
            if cutlass.Int32(Second[group, 1]) == 1:
                other = cutlass.Int32(Second[group, 0])
                t2, h2 = other // 3, other % 3
                if cutlass.Int32(Tri[t2, h2]) != v or cutlass.Int32(Tri[t2, (h2 + 1) % 3]) != u:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(2))
                Result[index, 1] = cutlass.Int32(Tri[t2, (h2 + 2) % 3])


@cute.kernel
def _validate(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    Error: cute.Tensor,
    lower: cutlass.Float32,
    upper: cutlass.Float32,
    binary: cutlass.Int32,
):

    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(A, mode=[0]):
        value = cutlass.Float32(A[index])
        if (not cute.math.isfinite(value) or value < lower or value > upper
                or (binary != 0 and value != 0 and value != 1)):
            cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _validate_integer(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    Error: cute.Tensor,
    lower: cutlass.Int64,
    upper: cutlass.Int64,
    binary: cutlass.Int32,
):

    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(A, mode=[0]):
        value = cutlass.Int64(A[index])
        if (value < lower or value > upper
                or (binary != 0 and value != 0 and value != 1)):
            cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))




@cute.kernel
def _validate_indices(
    Rows: cute.Tensor,
    Error: cute.Tensor,
    vertices: cutlass.Int32,
    lower: cutlass.Int32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Rows, mode=[0]):
            missing = cutlass.Boolean(False)
            for i in range(cute.size(Rows, mode=[1])):
                value = cutlass.Int32(Rows[index, i])
                missing = missing or value < 0
                if value < lower or value >= vertices:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
                if value >= 0:
                    for j in range(i):
                        if Rows[index, j] == value:
                            cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
            if lower < 0 and cute.size(Error, mode=[0]) > 1 and missing:
                cute.arch.atomic_add(Error.iterator + cute.crd2idx(1, Error.layout), cutlass.Int32(1))


@cute.kernel
def _body_points(
    Points: cute.Tensor,
    Pose: cute.Tensor,
    Result: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Points, mode=[0]):
            q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            r = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            for i in cutlass.range_constexpr(4):
                q[i] = cutlass.Float32(Pose[3 + i])
            quaternion_matrix(q, r)
            for i in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for j in cutlass.range_constexpr(3):
                    value += cutlass.Float32(Points[index, j]) * r[i, j]
                Result[index, i] = cutlass.Float32(value + cutlass.Float32(Pose[i]))


@cute.kernel
def _offset_indices(
    Rows: cute.Tensor,
    Indices: cute.Tensor,
    offset: cutlass.Int32,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Rows, mode=[0]):
            for i in range(cute.size(Rows, mode=[1])):
                value = cutlass.Int32(Rows[index, i])
                Indices[index, i] = value if value < 0 else value + offset


@cute.kernel
def _rigid_edges(
    Keys: cute.Tensor,
    Reps: cute.Tensor,
    Edges: cute.Tensor,
    offset: cutlass.Int32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Edges, mode=[0]):
            Edges[index, 0], Edges[index, 1] = -1, -1
            Edges[index, 2] = cutlass.Int32(Keys[cutlass.Int32(Reps[index]), 0]) + offset
            Edges[index, 3] = cutlass.Int32(Keys[cutlass.Int32(Reps[index]), 1]) + offset


@cute.kernel
def _solid_mass(
    Q: cute.Tensor,
    Tet: cute.Tensor,
    Offsets: cute.Tensor,
    Entries: cute.Tensor,
    Mass: cute.Tensor,
    density: cutlass.Float32,
):
    vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if vertex < cute.size(Mass, mode=[0]):
        # Each incident tet contributes rho * det(Dm) / (6 * 4).
        value = cutlass.Float64(0)
        edges = cute.make_rmem_tensor((3, 3), cutlass.Float64)
        entry = cutlass.Int32(Offsets[vertex])
        while entry < cutlass.Int32(Offsets[vertex + 1]):
            cell = cutlass.Int32(Entries[entry]) // 4
            for i in cutlass.range_constexpr(3):
                origin = cutlass.Float64(Q[Tet[cell, 0], i])
                for j in cutlass.range_constexpr(3):
                    edges[i, j] = cutlass.Float64(Q[Tet[cell, j + 1], i]) - origin
            value += determinant(edges)
            entry += 1
        Mass[vertex] = cutlass.Float32(value * cutlass.Float64(density) / 24.0)


@cute.kernel
def _shell_mass(
    Q: cute.Tensor,
    Tri: cute.Tensor,
    Offsets: cute.Tensor,
    Entries: cute.Tensor,
    Mass: cute.Tensor,
    density: cutlass.Float32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        vertex = _block * 128 + _lane
        if vertex < cute.size(Mass, mode=[0]):
            value = cutlass.Float32(0)
            # np.add.at originally visits corners before triangles.
            for corner in range(3):
                entry = cutlass.Int32(Offsets[vertex])
                while entry < cutlass.Int32(Offsets[vertex + 1]):
                    encoded = cutlass.Int32(Entries[entry])
                    if encoded % 3 == corner:
                        triangle = encoded // 3
                        u, v = local_arrays(2, (3,), cutlass.Float32)
                        square = cutlass.Float32(0)
                        for i in cutlass.range_constexpr(3):
                            u[i] = cutlass.Float32(Q[cutlass.Int32(Tri[triangle, 1]), i]) - cutlass.Float32(Q[cutlass.Int32(Tri[triangle, 0]), i])
                            v[i] = cutlass.Float32(Q[cutlass.Int32(Tri[triangle, 2]), i]) - cutlass.Float32(Q[cutlass.Int32(Tri[triangle, 0]), i])
                        for i in cutlass.range_constexpr(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            cross = u[j] * v[k] - u[k] * v[j]
                            square += cross * cross
                        value += cute.math.sqrt(square) / 2 * density / 3
                    entry += 1
            Mass[vertex] = cutlass.Float32(value)


@cute.kernel
def _equal(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    B: cute.Tensor,
    Error: cute.Tensor,
):


    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(A, mode=[0]):
            if A[index] != B[index]:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _collision_filter(
    Ids: cute.Tensor,
    Filter: cute.Tensor,
):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(Ids, mode=[0]):
        parent, child = cutlass.Int32(Ids[index, 0]), cutlass.Int32(Ids[index, 1])
        if parent >= 0 and Ids[index, 2] == 0:
            Filter[parent, child], Filter[child, parent] = 1, 1


@cute.kernel
def _contact_counts(
    Prefix: cute.Tensor, Counts: cute.Tensor, soft: cutlass.Int32
):
    if cute.arch.thread_idx()[0] == 0:
        Counts[0] = cutlass.Int32(Prefix[max(soft - 1, 0)]) if soft > 0 else 0
        Counts[1] = Prefix[cute.size(Prefix, mode=[0]) - 1] - cutlass.Int32(Counts[0])
        Counts[2], Counts[3] = 0, 0


@cute.kernel
def _soft_faces(
    Tri: cute.Tensor,
    Flags: cute.Tensor,
    soft: cutlass.Int32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Tri, mode=[0]):
            Flags[index] = cutlass.Int32(cutlass.Int32(Tri[index, 0]) < soft)


@cute.kernel
def _proxy_faces(
    Proxies: cute.Tensor,
    Tri: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Proxies, mode=[0]):
            for i in cutlass.range_constexpr(3):
                Tri[index, i] = cutlass.Int32(Proxies[index])


@variants(())
@cute.jit
def pack_vertices(mask: cute.Tensor, prefix: cute.Tensor, vertices: cute.Tensor, meta: cute.Tensor, slot: cutlass.Int32, stream: cuda.CUstream):
    if cute.size(mask, mode=[0]) > 0:
        _pack_vertices(mask, prefix, vertices, meta, slot).launch(grid=[cute.ceil_div(cute.size(mask, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def body_points(points: cute.Tensor, pose: cute.Tensor, result: cute.Tensor, stream: cuda.CUstream):
    if cute.size(points, mode=[0]) > 0:
        _body_points(points, pose, result).launch(grid=[cute.ceil_div(cute.size(points, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def offset_indices(rows: cute.Tensor, indices: cute.Tensor, offset: cutlass.Int32, stream: cuda.CUstream):
    if cute.size(rows, mode=[0]) > 0:
        _offset_indices(rows, indices, offset).launch(grid=[cute.ceil_div(cute.size(rows, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def collision_filter(ids: cute.Tensor, filter: cute.Tensor, stream: cuda.CUstream):
    if cute.size(ids, mode=[0]) > 0:
        _collision_filter(ids, filter).launch(grid=[cute.ceil_div(cute.size(ids, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def topology_features(
    Triangles: cute.Tensor,
    Keys: cute.Tensor,
    Order: cute.Tensor,
    Features: cute.Tensor,
    Error: cute.Tensor,
    vertex_count: cutlass.Int32,
    stream: cuda.CUstream,
):
    count = max(1, max(cute.size(Triangles, mode=[0]), cute.size(Order, mode=[0])))
    if count > 0:
        _topology_features(Triangles, Keys, Order, Features, Error, vertex_count).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def mesh_edge_second(
    Reps: cute.Tensor,
    Inverse: cute.Tensor,
    Second: cute.Tensor,
    stream: cuda.CUstream,
):
    count = cute.size(Inverse, mode=[0])
    if count > 0:
        _mesh_edge_second(Reps, Inverse, Second).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def mesh_edge_publish(
    Tri: cute.Tensor,
    Reps: cute.Tensor,
    Order: cute.Tensor,
    Second: cute.Tensor,
    Result: cute.Tensor,
    Error: cute.Tensor,
    stream: cuda.CUstream,
):
    count = cute.size(Order, mode=[0])
    if count > 0:
        _mesh_edge_publish(Tri, Reps, Order, Second, Result, Error).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(("float32",))
@cute.jit
def validate(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    Error: cute.Tensor,
    lower: cutlass.Float32,
    upper: cutlass.Float32,
    binary: cutlass.Int32,
    stream: cuda.CUstream,
):
    count = cute.size(A, mode=[0])
    if count > 0:
        _validate(dtype, A, Error, lower, upper, binary).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(("int32",), ("int64",))
@cute.jit
def validate_integer(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    Error: cute.Tensor,
    lower: cutlass.Int64,
    upper: cutlass.Int64,
    binary: cutlass.Int32,
    stream: cuda.CUstream,
):
    count = cute.size(A, mode=[0])
    if count > 0:
        _validate_integer(dtype, A, Error, lower, upper, binary).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def validate_indices(
    Rows: cute.Tensor,
    Error: cute.Tensor,
    vertices: cutlass.Int32,
    lower: cutlass.Int32,
    stream: cuda.CUstream,
):
    count = cute.size(Rows, mode=[0])
    if count > 0:
        _validate_indices(Rows, Error, vertices, lower).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def rigid_edges(
    Keys: cute.Tensor,
    Reps: cute.Tensor,
    Edges: cute.Tensor,
    offset: cutlass.Int32,
    stream: cuda.CUstream,
):
    count = cute.size(Edges, mode=[0])
    if count > 0:
        _rigid_edges(Keys, Reps, Edges, offset).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def solid_mass(
    Q: cute.Tensor,
    Tet: cute.Tensor,
    Offsets: cute.Tensor,
    Entries: cute.Tensor,
    Mass: cute.Tensor,
    density: cutlass.Float32,
    stream: cuda.CUstream,
):
    count = cute.size(Mass, mode=[0])
    if count > 0:
        _solid_mass(Q, Tet, Offsets, Entries, Mass, density).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def shell_mass(
    Q: cute.Tensor,
    Tri: cute.Tensor,
    Offsets: cute.Tensor,
    Entries: cute.Tensor,
    Mass: cute.Tensor,
    density: cutlass.Float32,
    stream: cuda.CUstream,
):
    count = cute.size(Mass, mode=[0])
    if count > 0:
        _shell_mass(Q, Tri, Offsets, Entries, Mass, density).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(("float32",), ("int32",))
@cute.jit
def equal(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    B: cute.Tensor,
    Error: cute.Tensor,
    stream: cuda.CUstream,
):
    count = cute.size(A, mode=[0])
    if count > 0:
        _equal(dtype, A, B, Error).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def membership_initialize_geometry(mask: cute.Tensor, soft: cutlass.Int32, stream: cuda.CUstream):
    if cute.size(mask, mode=[0]) > 0:
        _membership_initialize_geometry(mask, soft).launch(grid=[cute.ceil_div(cute.size(mask, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def membership_tetrahedra(tet: cute.Tensor, mask: cute.Tensor, stream: cuda.CUstream):
    if cute.size(tet, mode=[0]) > 0:
        _membership_tetrahedra(tet, mask).launch(grid=[cute.ceil_div(cute.size(tet, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def membership_geometry_surface(tri: cute.Tensor, edge: cute.Tensor, mask: cute.Tensor, stream: cuda.CUstream):
    count = max(cute.size(tri, mode=[0]), cute.size(edge, mode=[0]))
    if count > 0:
        _membership_geometry_surface(tri, edge, mask).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def membership_explicit(explicit: cute.Tensor, mask: cute.Tensor, stream: cuda.CUstream):
    if cute.size(explicit, mode=[0]) > 0:
        _membership_explicit(explicit, mask).launch(grid=[cute.ceil_div(cute.size(explicit, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def contact_counts(prefix: cute.Tensor, counts: cute.Tensor, soft: cutlass.Int32, stream: cuda.CUstream):
    _contact_counts(prefix, counts, soft).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def soft_faces(tri: cute.Tensor, flags: cute.Tensor, soft: cutlass.Int32, stream: cuda.CUstream):
    if cute.size(tri, mode=[0]) > 0:
        _soft_faces(tri, flags, soft).launch(grid=[cute.ceil_div(cute.size(tri, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def proxy_faces(proxies: cute.Tensor, tri: cute.Tensor, stream: cuda.CUstream):
    if cute.size(proxies, mode=[0]) > 0:
        _proxy_faces(proxies, tri).launch(grid=[cute.ceil_div(cute.size(proxies, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _collision_edges(
    Edges: cute.Tensor,
    Keys: cute.Tensor,
    Order: cute.Tensor,
    Flags: cute.Tensor,
    soft: cutlass.Int32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Edges, mode=[0]):
            u, v = cutlass.Int32(Edges[index, 2]), cutlass.Int32(Edges[index, 3])
            low, high = cutlass.Uint32(min(u, v)), cutlass.Uint32(max(u, v))
            begin = key_lower_bound(Keys, Order, low, high)
            found = cutlass.Boolean(u < soft)
            if begin < cute.size(Keys, mode=[0]):
                row = cutlass.Int32(Order[begin])
                found = found or (Keys[row, 0] == low and Keys[row, 1] == high)
            Flags[index] = cutlass.Int32(found)


@cute.kernel
def _shape_routes_mark(
    Tri: cute.Tensor,
    Mask: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Tri, mode=[0]):
            for i in cutlass.range_constexpr(3):
                Mask[cutlass.Int32(Tri[index, i])] = 0


@cute.kernel
def _shape_routes_publish(
    Mask: cute.Tensor,
    Prefix: cute.Tensor,
    Samples: cute.Tensor,
    Plane: cute.Tensor,
    Proxies: cute.Tensor,
    offset: cutlass.Int32,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Mask, mode=[0]):
            Plane[index, 0], Plane[index, 1] = -1, -1
            if cutlass.Int32(Mask[index]) != 0:
                Plane[index, 0], Plane[index, 1] = -2, -2
                route = cutlass.Int32(Prefix[index]) - 1
                if route < cute.size(Samples, mode=[0]):
                    Plane[index, 0], Plane[index, 1] = (
                        Samples[route, 0],
                        Samples[route, 1],
                    )
                    Proxies[route] = offset + index


@cute.kernel
def _polygon_points(
    Raw: cute.Tensor,
    Owners: cute.Tensor,
    Data: cute.Tensor,
    Result: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Owners, mode=[0]):
            shape = cutlass.Int32(Owners[index])
            for i in cutlass.range_constexpr(3):
                value = cutlass.Float32(Raw[index, i])
                if shape >= 0:
                    value = 0
                    for j in cutlass.range_constexpr(3):
                        value += (
                            cutlass.Float32(Raw[index, j])
                            * cutlass.Float32(Data[shape, 12 + j])
                            * cutlass.Float32(Data[shape, 3 + 3 * i + j])
                        )
                    value += cutlass.Float32(Data[shape, i])
                Result[index, i] = cutlass.Float32(value)


@cute.kernel
def _polygon_normals(
    Points: cute.Tensor,
    Faces: cute.Tensor,
    Corners: cute.Tensor,
    Normals: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Faces, mode=[0]):
            start, count = cutlass.Int32(Faces[index, 0]), cutlass.Int32(Faces[index, 1])
            center, normal = local_arrays(2, (3,), cutlass.Float32)
            for i in cutlass.range_constexpr(3):
                center[i], normal[i] = cutlass.Float32(0), cutlass.Float32(0)
                h = cutlass.Int32(0)
                while h < count:
                    center[i] += cutlass.Float32(Points[Corners[start + h], i])
                    h += 1
                center[i] /= cutlass.Float32(max(count, 1))
            h = cutlass.Int32(0)
            while h < count:
                a, b = cutlass.Int32(Corners[start + h]), cutlass.Int32(Corners[start + (h + 1) % count])
                for i in cutlass.range_constexpr(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    normal[i] += (cutlass.Float32(Points[a, j]) - center[j]) * (
                        cutlass.Float32(Points[b, k]) - center[k]
                    ) - (cutlass.Float32(Points[a, k]) - center[k]) * (
                        cutlass.Float32(Points[b, j]) - center[j]
                    )
                h += 1
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                square += normal[i] * normal[i]
            for i in cutlass.range_constexpr(3):
                Normals[index, i] = (cutlass.Float32(normal[i] / cute.math.sqrt(square))
                                     if count > 0 else cutlass.Float32(0))


@cute.kernel
def _shape_radii(
    Shapes: cute.Tensor,
    Data: cute.Tensor,
    Vertices: cute.Tensor,
    Radii: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Shapes, mode=[0]):
            kind = cutlass.Int32(Shapes[index, 0])
            t = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for i in cutlass.range_constexpr(3):
                t[i] = cutlass.Float32(0)
                for j in cutlass.range_constexpr(3):
                    t[i] += cutlass.Float32(Data[index, 3 + 3 * j + i]) * cutlass.Float32(
                        Data[index, j]
                    )
            radius = cutlass.Float32(0)
            size0, size1 = (
                cutlass.Float32(Data[index, 12]),
                cutlass.Float32(Data[index, 13]),
            )
            if kind == 0:
                radius = cute.math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + size0
            elif kind == 1:
                for i in cutlass.range_constexpr(3):
                    value = abs(t[i]) + cutlass.Float32(Data[index, 12 + i])
                    radius += value * value
                radius = cute.math.sqrt(radius)
            elif kind == 2:
                z = abs(t[2]) + size1
                radius = cute.math.sqrt(t[0] * t[0] + t[1] * t[1] + z * z) + size0
            elif kind == 3:
                radial = cute.math.sqrt(t[0] * t[0] + t[1] * t[1]) + size0
                z = abs(t[2]) + size1
                radius = cute.math.sqrt(radial * radial + z * z)
            else:
                vertex = cutlass.Int32(0)
                while vertex < cutlass.Int32(Shapes[index, 3]):
                    square = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        value = cutlass.Float32(Vertices[cutlass.Int32(Shapes[index, 2]) + vertex, i])
                        square += value * value
                    radius = max(radius, cutlass.Float32(cute.math.sqrt(square)))
                    vertex += 1
            if kind < 4:
                radius *= cutlass.Float32(1.00000095367431640625)
            Radii[index] = nextafter(cutlass.Float32(radius), cutlass.Float32(float("inf")))


@cute.kernel
def _shape_tags_native(
    Tri: cute.Tensor,
    Tags: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Tri, mode=[0]):
            for h in cutlass.range_constexpr(3):
                Tags[cutlass.Int32(Tri[index, h]), 0] = -1


@cute.kernel
def _shape_tags_proxy(
    Shapes: cute.Tensor,
    Proxies: cute.Tensor,
    Radii: cute.Tensor,
    Origins: cute.Tensor,
    Rest: cute.Tensor,
    Tags: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Shapes, mode=[0]):
            proxy, body = cutlass.Int32(Proxies[index]), cutlass.Int32(Shapes[index, 1])
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                value = cutlass.Float32(Rest[proxy, i]) - cutlass.Float32(Origins[body, i])
                square += value * value
            extent = nextafter(
                Radii[index] + cute.math.sqrt(square), cutlass.Float32(float("inf"))
            )
            Tags[proxy, 0] = index + 1
            Tags[proxy, 1] = cutlass.Float32(extent).bitcast(cutlass.Int32)


@cute.kernel
def _sum(
    dtype: cutlass.Constexpr,
    A: cute.Tensor,
    Result: cute.Tensor,
):

    block = cute.arch.block_idx()[0]
    values = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((128,), order=(0,)))
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        values[lane] = cutlass.Float32(A[index]) if index < cute.size(A, mode=[0]) else cutlass.Float32(0)
    cute.arch.sync_threads()
    for step in cutlass.range_constexpr(7):
        stride = 64 >> step
        lane = cute.arch.thread_idx()[0]
        if lane < stride:
            values[lane] += values[lane + stride]
        cute.arch.sync_threads()
    if cute.arch.thread_idx()[0] == 0:
        Result[block] = values[0]


@cute.kernel
def _translate(
    Q: cute.Tensor,
    Translation: cute.Tensor,
    Result: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Q, mode=[0]):
            for i in cutlass.range_constexpr(3):
                Result[index, i] = cutlass.Float32(Q[index, i]) + cutlass.Float32(Translation[i])


@cute.kernel
def _tet_boundary_faces(
    Tet: cute.Tensor,
    Faces: cute.Tensor,
    Keys: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < 4 * cute.size(Tet, mode=[0]):
            f, t = index % 4, index // 4
            u = 1 if f == 3 else 0
            v = 2 if f == 0 else (1 if f == 1 else (3 if f == 2 else 2))
            w = 1 if f == 0 else (2 if f == 2 else 3)
            x, y, z = cutlass.Int32(Tet[t, u]), cutlass.Int32(Tet[t, v]), cutlass.Int32(Tet[t, w])
            Faces[index, 0], Faces[index, 1], Faces[index, 2] = x, y, z
            low, high = min(x, min(y, z)), max(x, max(y, z))
            Keys[index, 0], Keys[index, 1], Keys[index, 2] = (
                cutlass.Uint32(low),
                cutlass.Uint32(x + y + z - low - high),
                cutlass.Uint32(high),
            )


@cute.kernel
def _tet_boundary_count(
    Inverse: cute.Tensor,
    Counts: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Inverse, mode=[0]):
            cute.arch.atomic_add(Counts.iterator + cute.crd2idx(cutlass.Int32(Inverse[index]), Counts.layout), cutlass.Int32(1))


@cute.kernel
def _tet_boundary_keep(
    Reps: cute.Tensor,
    Inverse: cute.Tensor,
    Counts: cute.Tensor,
    Keep: cute.Tensor,
    Error: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Inverse, mode=[0]):
            group = cutlass.Int32(Inverse[index])
            Keep[index] = cutlass.Int32(cutlass.Int32(Counts[group]) == 1 and cutlass.Int32(Reps[group]) == index)
            if cutlass.Int32(Counts[group]) > 2:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _broadcast(
    dtype: cutlass.Constexpr,
    Values: cute.Tensor,
    Result: cute.Tensor,
):


    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    width = cute.size(Result, mode=[1])
    if index < cute.size(Result, mode=[0]) * width:
        Result[index // width, index % width] = Values[index % width]


@cute.kernel
def _pins(
    Pins: cute.Tensor,
    Flags: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Pins, mode=[0]):
            Flags[cutlass.Int32(Pins[index])] = 0


@cute.kernel
def _normalize_planes(
    Raw: cute.Tensor,
    Planes: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Raw, mode=[0]):
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                square += cutlass.Float32(Raw[index, i]) * cutlass.Float32(Raw[index, i])
            for i in cutlass.range_constexpr(4):
                Planes[index, i] = cutlass.Float32(cutlass.Float32(Raw[index, i]) / cute.math.sqrt(square))


@cute.kernel
def _scale_planes(
    Planes: cute.Tensor,
    factor: cutlass.Float32,
):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        if index < cute.size(Planes, mode=[0]):
            Planes[index, 3] *= factor


@cute.kernel
def _validate_ownership(
    Owners: cute.Tensor,
    Ranges: cute.Tensor,
    Mass: cute.Tensor,
    Flags: cute.Tensor,
    Rest: cute.Tensor,
    Expected: cute.Tensor,
    Groups: cute.Tensor,
    Error: cute.Tensor,
    soft: cutlass.Int32,
    check_groups: cutlass.Int32,
    tolerance: cutlass.Float32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Owners, mode=[0]):
            if check_groups != 0:
                group = cutlass.Int32(Groups[index])
                if group < 0 or group >= cute.size(Owners, mode=[0]):
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
                elif cutlass.Int32(Groups[group]) != group:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
            if index < soft:
                if cutlass.Int32(Owners[index]) != -1:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
            else:
                owner = cutlass.Int32(0)
                searching = cutlass.Boolean(True)
                while owner < (cute.size(Ranges, mode=[0]) - 1) and searching:
                    if index >= cutlass.Int32(Ranges[owner + 1]):
                        owner += 1
                    else:
                        searching = False
                if cutlass.Int32(Owners[index]) != owner or Mass[index] != 0 or Flags[index] != 0:
                    cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))
                for i in cutlass.range_constexpr(3):
                    if abs(
                        cutlass.Float32(Rest[index, i]) - cutlass.Float32(Expected[index, i])
                    ) > tolerance + cutlass.Float32(1e-6) * abs(cutlass.Float32(Expected[index, i])):
                        cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _validate_planes(
    Planes: cute.Tensor,
    Error: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Planes, mode=[0]):
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                square += cutlass.Float32(Planes[index, i]) * cutlass.Float32(Planes[index, i])
            if not abs(cute.math.sqrt(square) - cutlass.Float32(1)) <= cutlass.Float32(1.1e-5):
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _scale_columns(
    Values: cute.Tensor,
    columns: cutlass.Int32,
    factor: cutlass.Float32,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Values, mode=[0]):
            for i in range(columns):
                Values[index, i] *= factor


@cute.kernel
def _validate_matrices(
    Values: cute.Tensor,
    Error: cute.Tensor,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Values, mode=[0]):
            det = cutlass.Float32(0)
            if cute.size(Values, mode=[1]) == 2:
                det = (
                    cutlass.Float32(Values[index, 0, 0]) * cutlass.Float32(Values[index, 1, 1])
                    - cutlass.Float32(Values[index, 0, 1]) * cutlass.Float32(Values[index, 1, 0])
                )
            else:
                for i in cutlass.range_constexpr(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    det += cutlass.Float32(Values[index, 0, i]) * (
                        cutlass.Float32(Values[index, 1, j]) * cutlass.Float32(Values[index, 2, k])
                        - cutlass.Float32(Values[index, 1, k]) * cutlass.Float32(Values[index, 2, j])
                    )
            if not det > 0:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(1))


@cute.kernel
def _grid(
    Q: cute.Tensor,
    Tri: cute.Tensor,
    resolution: cutlass.Int32,
    size: cutlass.Float32,
    x: cutlass.Float32,
    y: cutlass.Float32,
    z: cutlass.Float32,
    alternating: cutlass.Boolean,
):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(Q, mode=[0]):
            step = size / cutlass.Float32(resolution - 1)
            for axis in cutlass.range_constexpr(2):
                i = index % resolution if axis == 0 else index // resolution
                origin = x if axis == 0 else y
                position = cutlass.Float32(cute.math.add(origin, cute.math.mul(cutlass.Float32(i), step)),
                )
                if not alternating:
                    if i == resolution - 1:
                        position = size / 2
                Q[index, axis] = position
            Q[index, 2] = z
        if index < cute.size(Tri, mode=[0]):
            cell, side = index // 2, index % 2
            i, j = cell % (resolution - 1), cell // (resolution - 1)
            a = j * resolution + i
            b, d, c = a + 1, a + resolution, a + resolution + 1
            if alternating and ((i + j) & 1) != 0:
                Tri[index, 0] = a if side == 0 else b
                Tri[index, 1] = b if side == 0 else c
                Tri[index, 2] = d
            else:
                Tri[index, 0] = a
                Tri[index, 1] = b if side == 0 else c
                Tri[index, 2] = c if side == 0 else d


@variants(())
@cute.jit
def collision_edges(
    edges: cute.Tensor,
    keys: cute.Tensor,
    order: cute.Tensor,
    flags: cute.Tensor,
    soft: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(edges, mode=[0]) > 0:
        _collision_edges(edges, keys, order, flags, soft).launch(
            grid=[cute.ceil_div(cute.size(edges, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def shape_routes_mark(
    tri: cute.Tensor,
    mask: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(tri, mode=[0]) > 0:
        _shape_routes_mark(tri, mask).launch(
            grid=[cute.ceil_div(cute.size(tri, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def shape_routes_publish(
    mask: cute.Tensor,
    prefix: cute.Tensor,
    samples: cute.Tensor,
    plane: cute.Tensor,
    proxies: cute.Tensor,
    offset: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(mask, mode=[0]) > 0:
        _shape_routes_publish(mask, prefix, samples, plane, proxies, offset).launch(
            grid=[cute.ceil_div(cute.size(mask, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def polygon_points(
    raw: cute.Tensor,
    owners: cute.Tensor,
    data: cute.Tensor,
    result: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(raw, mode=[0]) > 0:
        _polygon_points(raw, owners, data, result).launch(
            grid=[cute.ceil_div(cute.size(raw, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def polygon_normals(
    points: cute.Tensor,
    faces: cute.Tensor,
    corners: cute.Tensor,
    normals: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(points, mode=[0]) > 0:
        _polygon_normals(points, faces, corners, normals).launch(
            grid=[cute.ceil_div(cute.size(points, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def shape_radii(
    shapes: cute.Tensor,
    data: cute.Tensor,
    vertices: cute.Tensor,
    radii: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(shapes, mode=[0]) > 0:
        _shape_radii(shapes, data, vertices, radii).launch(
            grid=[cute.ceil_div(cute.size(shapes, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def shape_tags_native(
    tri: cute.Tensor,
    tags: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(tri, mode=[0]) > 0:
        _shape_tags_native(tri, tags).launch(
            grid=[cute.ceil_div(cute.size(tri, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def shape_tags_proxy(
    shapes: cute.Tensor,
    proxies: cute.Tensor,
    radii: cute.Tensor,
    origins: cute.Tensor,
    rest: cute.Tensor,
    tags: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(shapes, mode=[0]) > 0:
        _shape_tags_proxy(shapes, proxies, radii, origins, rest, tags).launch(
            grid=[cute.ceil_div(cute.size(shapes, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(("float32",))
@cute.jit
def sum(
    dtype: cutlass.Constexpr,
    a: cute.Tensor,
    result: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(a, mode=[0]) > 0:
        _sum(dtype, a, result).launch(
            grid=[cute.ceil_div(cute.size(a, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def translate(
    q: cute.Tensor,
    translation: cute.Tensor,
    result: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(q, mode=[0]) > 0:
        _translate(q, translation, result).launch(
            grid=[cute.ceil_div(cute.size(q, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def tet_boundary_faces(
    tet: cute.Tensor,
    faces: cute.Tensor,
    keys: cute.Tensor,
    stream: cuda.CUstream,
):
    if 4 * cute.size(tet, mode=[0]) > 0:
        _tet_boundary_faces(tet, faces, keys).launch(
            grid=[cute.ceil_div(4 * cute.size(tet, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def tet_boundary_count(
    inverse: cute.Tensor,
    counts: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(inverse, mode=[0]) > 0:
        _tet_boundary_count(inverse, counts).launch(
            grid=[cute.ceil_div(cute.size(inverse, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def tet_boundary_keep(
    reps: cute.Tensor,
    inverse: cute.Tensor,
    counts: cute.Tensor,
    keep: cute.Tensor,
    error: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(inverse, mode=[0]) > 0:
        _tet_boundary_keep(reps, inverse, counts, keep, error).launch(
            grid=[cute.ceil_div(cute.size(inverse, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(("float32",), ("int32",))
@cute.jit
def broadcast(
    dtype: cutlass.Constexpr,
    values: cute.Tensor,
    result: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(result, mode=[0]) * cute.size(result, mode=[1]) > 0:
        _broadcast(dtype, values, result).launch(
            grid=[cute.ceil_div(cute.size(result, mode=[0]) * cute.size(result, mode=[1]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def pins(
    pins: cute.Tensor,
    flags: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(pins, mode=[0]) > 0:
        _pins(pins, flags).launch(
            grid=[cute.ceil_div(cute.size(pins, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def normalize_planes(
    raw: cute.Tensor,
    planes: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(raw, mode=[0]) > 0:
        _normalize_planes(raw, planes).launch(
            grid=[cute.ceil_div(cute.size(raw, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def scale_planes(
    planes: cute.Tensor,
    factor: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(planes, mode=[0]) > 0:
        _scale_planes(planes, factor).launch(
            grid=[cute.ceil_div(cute.size(planes, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def validate_ownership(
    owners: cute.Tensor,
    ranges: cute.Tensor,
    mass: cute.Tensor,
    flags: cute.Tensor,
    rest: cute.Tensor,
    expected: cute.Tensor,
    groups: cute.Tensor,
    error: cute.Tensor,
    soft: cutlass.Int32,
    check_groups: cutlass.Int32,
    tolerance: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(owners, mode=[0]) > 0:
        _validate_ownership(owners, ranges, mass, flags, rest, expected, groups, error, soft, check_groups, tolerance).launch(
            grid=[cute.ceil_div(cute.size(owners, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def validate_planes(
    planes: cute.Tensor,
    error: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(planes, mode=[0]) > 0:
        _validate_planes(planes, error).launch(
            grid=[cute.ceil_div(cute.size(planes, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def scale_columns(
    values: cute.Tensor,
    columns: cutlass.Int32,
    factor: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(values, mode=[0]) > 0:
        _scale_columns(values, columns, factor).launch(
            grid=[cute.ceil_div(cute.size(values, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def validate_matrices(
    values: cute.Tensor,
    error: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(values, mode=[0]) > 0:
        _validate_matrices(values, error).launch(
            grid=[cute.ceil_div(cute.size(values, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


@variants(())
@cute.jit
def grid(
    q: cute.Tensor,
    tri: cute.Tensor,
    resolution: cutlass.Int32,
    size: cutlass.Float32,
    x: cutlass.Float32,
    y: cutlass.Float32,
    z: cutlass.Float32,
    alternating: cutlass.Boolean,
    stream: cuda.CUstream,
):
    if max(cute.size(q, mode=[0]), cute.size(tri, mode=[0])) > 0:
        _grid(q, tri, resolution, size, x, y, z, alternating).launch(
            grid=[cute.ceil_div(max(cute.size(q, mode=[0]), cute.size(tri, mode=[0])), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )


# One entry per operation; choices remain on the function's variants declaration.
_AOT_ENTRIES = (
    (components, (("int32", 2), ("int32", 1))),
    (tag_components, (("int32", 1), ("int32", 1))),
    (contact_area_initial, (("float32", 1), ("int32", 1), ("int32", 1), ("int32", 1), ("int32", 1), ("float32", 1), ("int32", 1), ("int32", 1), cutlass.Int32, cutlass.Float32)),
    (plate_bending_kernel, (("int32", 2), ("float32", 1), ("int32", 2), ("float32", 1), ("float32", 2), ("int32", 1), ("int32", 1), cutlass.Float32, cutlass.Float32)),
    (scale, (("float32", 1), cutlass.Float32)),
    (incidence_keys, (("int32", 1), ("uint32", 2))),
    (incidence_offsets, (("int32", 1), ("int32", 1))),
    (component_keys, (("int32", 1), ("uint32", 2))),
    (topology_keys, (("int32", 2), ("uint32", 2))),
    (pack_vertices, (("int32", 1), ("int32", 1), ("int32", 1), ("int32", 1), cutlass.Int32)),
    (body_points, (("float32", 2), ("float32", 1), ("float32", 2))),
    (offset_indices, (("int32", 2), ("int32", 2), cutlass.Int32)),
    (collision_filter, (("int32", 2), ("int32", 2))),
    (topology_features, (("int32", 2), ("uint32", 2), ("int32", 1), ("int32", 1), ("int32", 1), cutlass.Int32)),
    (mesh_edge_second, (("int32", 1), ("int32", 1), ("int32", 2))),
    (mesh_edge_publish, (("int32", 2), ("int32", 1), ("int32", 1), ("int32", 2), ("int32", 2), ("int32", 1))),
    (validate, (("variant", 1), ("int32", 1), cutlass.Float32, cutlass.Float32, cutlass.Int32)),
    (validate_integer, (("variant", 1), ("int32", 1), cutlass.Int64, cutlass.Int64, cutlass.Int32)),
    (validate_indices, (("int32", 2), ("int32", 1), cutlass.Int32, cutlass.Int32)),
    (rigid_edges, (("uint32", 2), ("int32", 1), ("int32", 2), cutlass.Int32)),
    (solid_mass, (("float32", 2), ("int32", 2), ("int32", 1), ("int32", 1), ("float32", 1), cutlass.Float32)),
    (shell_mass, (("float32", 2), ("int32", 2), ("int32", 1), ("int32", 1), ("float32", 1), cutlass.Float32)),
    (equal, (("variant", 1), ("variant", 1), ("int32", 1))),
    (contact_flags, (("int32", 2), ("int32", 1), ("int32", 1))),
    (contact_sites, (("int32", 1), ("int32", 1), ("int32", 1), ("int32", 1), cutlass.Int32)),
    (membership_initialize_geometry, (("int32", 1), cutlass.Int32)),
    (membership_tetrahedra, (("int32", 2), ("int32", 1))),
    (membership_geometry_surface, (("int32", 2), ("int32", 2), ("int32", 1))),
    (membership_explicit, (("int32", 1), ("int32", 1))),
    (contact_counts, (("int32", 1), ("int32", 1), cutlass.Int32)),
    (soft_faces, (("int32", 2), ("int32", 1), cutlass.Int32)),
    (proxy_faces, (("int32", 1), ("int32", 2))),
    (collision_edges, (("int32", 2), ("uint32", 2), ("int32", 1), ("int32", 1), cutlass.Int32)),
    (shape_routes_mark, (("int32", 2), ("int32", 1))),
    (shape_routes_publish, (("int32", 1), ("int32", 1), ("int32", 2), ("int32", 2), ("int32", 1), cutlass.Int32)),
    (polygon_points, (("float32", 2), ("int32", 1), ("float32", 2), ("float32", 2))),
    (polygon_normals, (("float32", 2), ("int32", 2), ("int32", 1), ("float32", 2))),
    (shape_radii, (("int32", 2), ("float32", 2), ("float32", 2), ("float32", 1))),
    (shape_tags_native, (("int32", 2), ("int32", 2))),
    (shape_tags_proxy, (("int32", 2), ("int32", 1), ("float32", 1), ("float32", 2), ("float32", 2), ("int32", 2))),
    (sum, (("float32", 1), ("float32", 1))),
    (translate, (("float32", 2), ("float32", 1), ("float32", 2))),
    (tet_boundary_faces, (("int32", 2), ("int32", 2), ("uint32", 2))),
    (tet_boundary_count, (("int32", 1), ("int32", 1))),
    (tet_boundary_keep, (("int32", 1), ("int32", 1), ("int32", 1), ("int32", 1), ("int32", 1))),
    (broadcast, (("variant", 1), ("variant", 2))),
    (pins, (("int32", 1), ("int32", 1))),
    (normalize_planes, (("float32", 2), ("float32", 2))),
    (scale_planes, (("float32", 2), cutlass.Float32)),
    (validate_ownership, (("int32", 1), ("int32", 1), ("float32", 1), ("int32", 1), ("float32", 2), ("float32", 2), ("int32", 1), ("int32", 1), cutlass.Int32, cutlass.Int32, cutlass.Float32)),
    (validate_planes, (("float32", 2), ("int32", 1))),
    (scale_columns, (("float32", 2), cutlass.Int32, cutlass.Float32)),
    (validate_matrices, (("float32", 3), ("int32", 1))),
    (grid, (("float32", 2), ("int32", 2), cutlass.Int32, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Boolean)),
)


def aot_exports():
    return kernel_exports("model_preparation", *(function for function, _ in _AOT_ENTRIES))


def aot_arguments(function, choices):
    from cutlass.runtime import make_fake_stream

    dtypes = {"int32": cutlass.Int32, "int64": cutlass.Int64,
              "uint32": cutlass.Uint32, "float32": cutlass.Float32}
    descriptors_by_function = dict(_AOT_ENTRIES)
    arguments = []
    for descriptor in descriptors_by_function[function]:
        if isinstance(descriptor, tuple):
            dtype, rank = descriptor
            dtype = choices[0] if dtype == "variant" else dtype
            shape = tuple(cute.sym_int32() for _ in range(rank))
            stride = tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,)
            arguments.append(cute.runtime.make_fake_tensor(dtypes[dtype], shape, stride))
        elif isinstance(descriptor, str):
            dtype = choices[0] if descriptor == "variant" else descriptor
            arguments.append(cute.runtime.make_ptr(dtypes[dtype], 0, cute.AddressSpace.gmem))
        else:
            arguments.append(descriptor(0))
    return (*choices, *arguments, make_fake_stream())
