"""Native mesh and surface preparation kernels."""
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from cutlass.runtime import make_fake_stream
from vertex_lab.aot.declarations import variants
from vertex_lab.common.math import cofactor
from vertex_lab.common.views import local_arrays


@cute.kernel
def _surface_keys(triangles: cute.Tensor, keys: cute.Tensor):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < 3 * cute.size(triangles, mode=[0]):
        triangle, corner = index // 3, index % 3
        a = cutlass.Int32(triangles[triangle, corner])
        b = cutlass.Int32(triangles[triangle, (corner + 1) % 3])
        keys[index, 0] = cutlass.Uint32(min(a, b))
        keys[index, 1] = cutlass.Uint32(max(a, b))



@variants(())
@cute.jit
def surface_keys(
    triangles: cute.Tensor,
    keys: cute.Tensor,
    stream: cuda.CUstream,
):
    count = 3 * cute.size(triangles, mode=[0])
    if count > 0:
        _surface_keys(triangles, keys).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _surface_inspect(positions: cute.Tensor, metadata: cute.Tensor, representatives: cute.Tensor, keys: cute.Tensor, spacing: cutlass.Float32):
    metadata_ptr = metadata.iterator
    metadata_stride = cutlass.Int64(cute.get(metadata.stride, mode=[0]))
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(positions, mode=[0]):
        for k in cutlass.range_constexpr(3):
            value = cutlass.Float32(positions[index, k])
            if (
                not cute.math.isfinite(value)
                or value < 0.5 * spacing
                or value > (cutlass.Int32(metadata[3]) - 1.5) * spacing
            ):
                cute.arch.atomic_or(metadata_ptr + 2 * metadata_stride, cutlass.Int32(4))
    if index < cutlass.Int32(metadata[0]):
        representative = cutlass.Int32(representatives[index])
        a, b = (
            cutlass.Int32(cutlass.Uint32(keys[representative, 0])),
            cutlass.Int32(cutlass.Uint32(keys[representative, 1])),
        )
        if (
            a < 0
            or b < 0
            or a >= cute.size(positions, mode=[0])
            or b >= cute.size(positions, mode=[0])
            or a == b
        ):
            cute.arch.atomic_or(metadata_ptr + 2 * metadata_stride, cutlass.Int32(2))
        else:
            distance = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                difference = cutlass.Float32(positions[a, k]) - cutlass.Float32(positions[b, k])
                distance += difference * difference
            if cute.math.isfinite(distance):
                if distance > spacing * spacing * (1 + 2e-6):
                    cute.arch.atomic_or(metadata_ptr + metadata_stride, cutlass.Int32(1))
            else:
                cute.arch.atomic_or(metadata_ptr + 2 * metadata_stride, cutlass.Int32(4))



@variants(())
@cute.jit
def surface_inspect(
    positions: cute.Tensor,
    metadata: cute.Tensor,
    representatives: cute.Tensor,
    keys: cute.Tensor,
    spacing: cutlass.Float32,
    stream: cuda.CUstream,
):
    count = max(cute.size(positions, mode=[0]), cute.size(representatives, mode=[0]))
    if count > 0:
        _surface_inspect(positions, metadata, representatives, keys, spacing).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _surface_split(output_positions: cute.Tensor, positions: cute.Tensor, representatives: cute.Tensor, keys: cute.Tensor, output_triangles: cute.Tensor, triangles: cute.Tensor, inverse: cute.Tensor):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(output_positions, mode=[0]):
        if index < cute.size(positions, mode=[0]):
            for k in cutlass.range_constexpr(3):
                output_positions[index, k] = cutlass.Float32(positions[index, k])
        else:
            representative = representatives[
                index - cute.size(positions, mode=[0])
            ]
            a, b = (
                cutlass.Int32(cutlass.Uint32(keys[representative, 0])),
                cutlass.Int32(cutlass.Uint32(keys[representative, 1])),
            )
            for k in cutlass.range_constexpr(3):
                output_positions[index, k] = 0.5 * (
                    cutlass.Float32(positions[a, k]) + cutlass.Float32(positions[b, k])
                )
    if index < cute.size(output_triangles, mode=[0]):
        triangle, part = index // 4, index % 4
        a, b, c = (
            cutlass.Int32(triangles[triangle, 0]),
            cutlass.Int32(triangles[triangle, 1]),
            cutlass.Int32(triangles[triangle, 2]),
        )
        ab = cute.size(positions, mode=[0]) + cutlass.Int32(inverse[3 * triangle])
        bc = cute.size(positions, mode=[0]) + cutlass.Int32(inverse[3 * triangle + 1])
        ca = cute.size(positions, mode=[0]) + cutlass.Int32(inverse[3 * triangle + 2])
        output_triangles[index, 0] = a if part == 0 else (ca if part == 2 else ab)
        output_triangles[index, 1] = ab if part == 0 else (b if part == 1 else bc)
        output_triangles[index, 2] = ca if part == 0 else (bc if part == 1 else (c if part == 2 else ca))


@variants(())
@cute.jit
def surface_split(
    output_positions: cute.Tensor,
    positions: cute.Tensor,
    representatives: cute.Tensor,
    keys: cute.Tensor,
    output_triangles: cute.Tensor,
    triangles: cute.Tensor,
    inverse: cute.Tensor,
    stream: cuda.CUstream,
):
    count = max(cute.size(output_positions, mode=[0]), cute.size(output_triangles, mode=[0]))
    if count > 0:
        _surface_split(output_positions, positions, representatives, keys, output_triangles, triangles, inverse).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _mesh_reference(Q: cute.Tensor, Error: cute.Tensor, tri_indices: cute.Tensor, tri_poses: cute.Tensor, tri_areas: cute.Tensor, edge_indices: cute.Tensor, edge_rest_length: cute.Tensor, edge_rest_angle: cute.Tensor, tet_indices: cute.Tensor, tet_poses: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = _block * 128 + _lane
        if index < cute.size(tri_indices, mode=[0]):
            u, v, cross = local_arrays(3, (3,), cutlass.Float32)
            square = cutlass.Float32(0)
            product = cutlass.Float32(0)
            cross_square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                u[i] = cutlass.Float32(Q[cutlass.Int32(tri_indices[index, 1]), i]) - cutlass.Float32(
                    Q[cutlass.Int32(tri_indices[index, 0]), i]
                )
                v[i] = cutlass.Float32(Q[cutlass.Int32(tri_indices[index, 2]), i]) - cutlass.Float32(
                    Q[cutlass.Int32(tri_indices[index, 0]), i]
                )
                square += u[i] * u[i]
                product += u[i] * v[i]
            for i in cutlass.range_constexpr(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                cross[i] = u[j] * v[k] - u[k] * v[j]
                cross_square += cross[i] * cross[i]
            length, area2 = cute.math.sqrt(square), cute.math.sqrt(cross_square)
            if area2 < 1e-12:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(4))
            tri_poses[index, 0, 0] = cutlass.Float32(cutlass.Float32(1) / length)
            tri_poses[index, 0, 1] = cutlass.Float32(-product / (length * area2))
            tri_poses[index, 1, 0] = cutlass.Float32(0)
            tri_poses[index, 1, 1] = cutlass.Float32(length / area2)
            tri_areas[index] = cutlass.Float32(area2 * cutlass.Float32(0.5))
        if index < cute.size(edge_indices, mode=[0]):
            ev, n1, n2 = local_arrays(3, (3,), cutlass.Float32)
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                ev[i] = cutlass.Float32(
                    Q[cutlass.Int32(edge_indices[index, 3]), i]
                ) - cutlass.Float32(Q[cutlass.Int32(edge_indices[index, 2]), i])
                square += ev[i] * ev[i]
            length = cute.math.sqrt(square)
            edge_rest_length[index] = cutlass.Float32(length)
            edge_rest_angle[index] = cutlass.Float32(0)
            if (
                cutlass.Int32(edge_indices[index, 0]) >= 0
                and cutlass.Int32(edge_indices[index, 1]) >= 0
            ):
                vectors = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    for vector in cutlass.range_constexpr(4):
                        # The two oriented hinge triangles use (2,0),
                        # (3,0), (3,1), (2,1) in that order.
                        head = 3 if vector == 1 or vector == 2 else 2
                        vectors[vector, i] = (
                            cutlass.Float32(Q[cutlass.Int32(edge_indices[index, head]), i])
                            - cutlass.Float32(Q[cutlass.Int32(edge_indices[index, vector // 2]), i])
                        )
                square1 = cutlass.Float32(0)
                square2 = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    n1[i] = cutlass.Float32(
                        cutlass.Float32(
                            cutlass.Float32(vectors[0, j] * vectors[1, k])
                            - cutlass.Float32(vectors[0, k] * vectors[1, j])
                        )
                    )
                    n2[i] = cutlass.Float32(
                        cutlass.Float32(
                            cutlass.Float32(vectors[2, j] * vectors[3, k])
                            - cutlass.Float32(vectors[2, k] * vectors[3, j])
                        )
                    )
                    square1 += n1[i] * n1[i]
                    square2 += n2[i] * n2[i]
                for i in cutlass.range_constexpr(3):
                    n1[i] /= cute.math.sqrt(square1)
                    n2[i] /= cute.math.sqrt(square2)
                sine = cutlass.Float32(0)
                cosine = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    sine += (n1[j] * n2[k] - n1[k] * n2[j]) * (ev[i] / length)
                    cosine += n1[i] * n2[i]
                edge_rest_angle[index] = cutlass.Float32(
                    cute.math.atan2(
                        sine, min(cutlass.Float32(1), max(cutlass.Float32(-1), cosine))
                    )
                )
        if index < cute.size(tet_indices, mode=[0]):
            dm, cof = local_arrays(2, (3, 3), cutlass.Float32)
            for _index in cutlass.range_constexpr(9):
                i, j = _index // 3, _index % 3
                dm[i, j] = cutlass.Float32(
                    Q[cutlass.Int32(tet_indices[index, j + 1]), i]
                ) - cutlass.Float32(Q[cutlass.Int32(tet_indices[index, 0]), i])
            for _index in cutlass.range_constexpr(9):
                i, j = _index // 3, _index % 3
                cof[i, j] = cofactor(dm, i, j)
            det = (
                dm[0, 0] * cof[0, 0]
                + dm[0, 1] * cof[0, 1]
                + dm[0, 2] * cof[0, 2]
            )
            if det <= 1e-12:
                cute.arch.atomic_or(Error.iterator, cutlass.Int32(8))
            for _index in cutlass.range_constexpr(9):
                i, j = _index // 3, _index % 3
                tet_poses[index, i, j] = cutlass.Float32(cof[j, i] / det)


@variants(())
@cute.jit
def mesh_reference(
    Q: cute.Tensor,
    Error: cute.Tensor,
    tri_indices: cute.Tensor,
    tri_poses: cute.Tensor,
    tri_areas: cute.Tensor,
    edge_indices: cute.Tensor,
    edge_rest_length: cute.Tensor,
    edge_rest_angle: cute.Tensor,
    tet_indices: cute.Tensor,
    tet_poses: cute.Tensor,
    stream: cuda.CUstream,
):
    count = max(cute.size(tri_indices, mode=[0]), max(cute.size(edge_indices, mode=[0]), cute.size(tet_indices, mode=[0])))
    if count > 0:
        _mesh_reference(Q, Error, tri_indices, tri_poses, tri_areas, edge_indices, edge_rest_length, edge_rest_angle, tet_indices, tet_poses).launch(grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _mark_tet_vertices(tets: cute.Tensor, membership: cute.Tensor):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(tets, mode=[0]) * 4:
        vertex = cutlass.Int32(tets[index // 4, index % 4])
        if 0 <= vertex and vertex < cute.size(membership, mode=[0]):
            cute.arch.atomic_or(membership.iterator + vertex, cutlass.Int32(1))


@cute.kernel
def _validate_shell(triangles: cute.Tensor, tets: cute.Tensor, membership: cute.Tensor,
                    thickness: cute.Tensor, error: cute.Tensor, require_positive: cutlass.Int32,
                    compute_max: cutlass.Int32):
    tid = cute.arch.thread_idx()[0]
    index = cute.arch.block_idx()[0] * 128 + tid
    if compute_max != 0:
        maximum = cutlass.Float64(0)
        if index < cute.size(thickness, mode=[0]):
            value = cutlass.Float64(thickness[index])
            if value > 0:
                maximum = value
        for level in cutlass.range_constexpr(5):
            maximum = max(maximum, cute.arch.shuffle_sync_down(maximum, 16 >> level))
        if tid % 32 == 0:
            bits = maximum.bitcast(cutlass.Uint64)
            maximum_ptr = cute.recast_ptr(error.iterator + cutlass.Int32(4), dtype=cutlass.Uint64)
            cute.arch.atomic_max(maximum_ptr, bits)
    if index < cute.size(triangles, mode=[0]) * 3:
        vertex = cutlass.Int32(triangles[index // 3, index % 3])
        shell = cutlass.Boolean(False)
        if 0 <= vertex and vertex < cute.size(thickness, mode=[0]):
            if cute.size(tets, mode=[0]) == 0:
                shell = True
            else:
                shell = cutlass.Int32(membership[vertex]) == 0
            if shell and require_positive != 0:
                shell = cutlass.Float64(thickness[vertex]) <= 0
        if shell:
            cute.arch.atomic_or(error.iterator + cutlass.Int32(2), cutlass.Int32(1))


@variants(("float32",), ("float64",), ("int32",), ("int64",))
@cute.jit
def validate_shell(dtype: cutlass.Constexpr, triangles: cute.Tensor, tets: cute.Tensor,
                   membership: cute.Tensor, thickness: cute.Tensor, error: cute.Tensor,
                   require_positive: cutlass.Int32, compute_max: cutlass.Int32, stream: cuda.CUstream):
    if cute.size(tets, mode=[0]) > 0 and cute.size(triangles, mode=[0]) > 0:
        _mark_tet_vertices(tets, membership).launch(
            grid=[cute.ceil_div(cute.size(tets, mode=[0]) * 4, 128), 1, 1],
            block=[128, 1, 1], stream=stream)
    work = max(cute.size(triangles, mode=[0]) * 3, cute.size(thickness, mode=[0]) if compute_max != 0 else 0)
    if work > 0:
        _validate_shell(triangles, tets, membership, thickness, error, require_positive, compute_max).launch(
            grid=[cute.ceil_div(work, 128), 1, 1],
            block=[128, 1, 1], stream=stream)


# Native ABI descriptions are shared by inventory and compilation.
_AOT_ENTRIES = (
    (validate_shell, (('int32', 2), ('int32', 2), ('int32', 1), ('choice', 1), ('int32', 1), cutlass.Int32, cutlass.Int32)),
    (surface_keys, (('int32', 2), ('uint32', 2))),
    (surface_inspect, (('float32', 2), ('int32', 1), ('int32', 1), ('uint32', 2), cutlass.Float32)),
    (surface_split, (('float32', 2), ('float32', 2), ('int32', 1), ('uint32', 2), ('int32', 2), ('int32', 2), ('int32', 1))),
    (mesh_reference, (('float32', 2), ('int32', 1), ('int32', 2), ('float32', 3), ('float32', 1), ('int32', 2), ('float32', 1), ('float32', 1), ('int32', 2), ('float32', 3))),
 )


def aot_exports():
    for function, _ in _AOT_ENTRIES:
        for choices in function.aot_choices:
            suffix = "_" + "_".join(map(str, choices)) if choices else ""
            yield function, choices, "model_mesh_preparation_" + function.__name__ + suffix


def aot_arguments(function, choices):
    dtypes = {"int32": cutlass.Int32, "uint32": cutlass.Uint32, "int64": cutlass.Int64, "float32": cutlass.Float32, "float64": cutlass.Float64}
    descriptors_by_function = dict(_AOT_ENTRIES)
    arguments = []
    for descriptor in descriptors_by_function[function]:
        if isinstance(descriptor, tuple):
            dtype, rank = descriptor
            if dtype == "choice":
                dtype = choices[0]
            shape = tuple(cute.sym_int32() for _ in range(rank))
            stride = tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,)
            arguments.append(cute.runtime.make_fake_tensor(dtypes[dtype], shape, stride))
        else:
            arguments.append(descriptor(0))
    return (*choices, *arguments, make_fake_stream())
