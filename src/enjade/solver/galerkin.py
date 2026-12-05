"""CuTe kernels for cloth topology and the current Galerkin operator."""

import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from enjade.aot.declarations import variants
from enjade.common.math import packed_read


@cute.kernel
def _free_vertices(triangles, flags, offsets):
    face = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if face < cute.size(triangles, mode=[0]):
        for corner in cutlass.range_constexpr(3):
            vertex = triangles[face, corner]
            if vertex >= 0 and vertex < cute.size(flags, mode=[0]):
                if flags[vertex] & 1:
                    cute.arch.atomic_max(
                        offsets.iterator + vertex + 1, cutlass.Int32(1)
                    )


@variants(())
@cute.jit
def free_vertices(
    triangles: cute.Tensor,
    flags: cute.Tensor,
    offsets: cute.Tensor,
    stream: cuda.CUstream,
):
    _free_vertices(triangles, flags, offsets).launch(
        grid=[cute.ceil_div(cute.size(triangles, mode=[0]), 128), 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


@cute.kernel
def _laplacian(edges, offsets, matrix):
    edge = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if edge < cute.size(edges, mode=[0]):
        a, b = edges[edge, 2], edges[edge, 3]
        n = cute.size(offsets, mode=[0]) - 1
        if a >= 0 and a < n and b >= 0 and b < n:
            ia, ib = offsets[a], offsets[b]
            free_a, free_b = offsets[a + 1] != ia, offsets[b + 1] != ib
            if free_a:
                cute.arch.atomic_add(matrix.iterator + matrix.layout((ia, ia)), 1.0)
            if free_b:
                cute.arch.atomic_add(matrix.iterator + matrix.layout((ib, ib)), 1.0)
            if free_a and free_b:
                matrix[ia, ib], matrix[ib, ia] = -1.0, -1.0


@variants(())
@cute.jit
def laplacian(
    edges: cute.Tensor, offsets: cute.Tensor, matrix: cute.Tensor, stream: cuda.CUstream
):
    _laplacian(edges, offsets, matrix).launch(
        grid=[cute.ceil_div(cute.size(edges, mode=[0]), 128), 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


@cute.kernel
def _expand(vectors, offsets, basis):
    vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    mode = cute.arch.block_idx()[1]
    if vertex < cute.size(basis, mode=[1]):
        index = offsets[vertex]
        value = vectors[mode, index] if offsets[vertex + 1] != index else 0.0
        basis[mode, vertex] = value


@variants(())
@cute.jit
def expand(
    vectors: cute.Tensor,
    offsets: cute.Tensor,
    basis: cute.Tensor,
    stream: cuda.CUstream,
):
    _expand(vectors, offsets, basis).launch(
        grid=[
            cute.ceil_div(cute.size(basis, mode=[1]), 128),
            cute.size(basis, mode=[0]),
            1,
        ],
        block=[128, 1, 1],
        stream=stream,
    )


@cute.kernel
def _image(rows, metadata, coefficients, inverse, unit_start, diagnostic, basis, image):
    node = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0] % 32
    # Reuse each packed 3x3 block across four modes, preserving the row sum order.
    first = (cute.arch.block_idx()[1] * 4 + cute.arch.thread_idx()[0] // 32) * 4
    soft = cute.size(basis, mode=[1])
    modes = cute.size(basis, mode=[0])
    if node < cute.size(image, mode=[2]) and first < modes:
        block = cute.make_rmem_tensor(cute.make_layout((4, 3, 3)), cutlass.Float32)
        block.fill(0.0)
        if diagnostic[0, 0] == 0:
            for address in cutlass.range(rows[4 * node], rows[4 * node + 1]):
                col, ref = metadata[address, 0], metadata[address, 1]
                if col < soft:
                    values = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
                    for t in cutlass.range_constexpr(4):
                        values[t] = basis[min(first + t, modes - 1), col]
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            coeff = packed_read(coefficients, ref, i, j)
                            for t in cutlass.range_constexpr(4):
                                block[t, i, j] += values[t] * coeff
            for i in cutlass.range_constexpr(3):
                row = 3 * node + i
                for j in cutlass.range_constexpr(3):
                    for t in cutlass.range_constexpr(4):
                        if node < soft:
                            block[t, i, j] += inverse[row, 3 + j] * basis[min(first + t, modes - 1), node]
                        if inverse[row, row - unit_start[row]] <= 0:
                            block[t, i, j] = 0.0
        for t in cutlass.range_constexpr(4):
            if first + t < modes:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        image[i, j * modes + first + t, node] = block[t, i, j]


@variants(())
@cute.jit
def action(
    rows: cute.Tensor,
    metadata: cute.Tensor,
    coefficients: cute.Tensor,
    inverse: cute.Tensor,
    unit_start: cute.Tensor,
    diagnostic: cute.Tensor,
    basis: cute.Tensor,
    image: cute.Tensor,
    stream: cuda.CUstream,
):
    _image(
        rows, metadata, coefficients, inverse, unit_start, diagnostic, basis, image
    ).launch(
        grid=[
            cute.ceil_div(cute.size(image, mode=[2]), 32),
            cute.ceil_div(cute.size(basis, mode=[0]), 16),
            1,
        ],
        block=[128, 1, 1],
        stream=stream,
    )


@cute.kernel
def _pd(elements, rest, triangles, error):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(elements, mode=[0]):
        if row < triangles:
            mu = elements[row, 11].bitcast(cutlass.Float32)
            lam = elements[row, 12].bitcast(cutlass.Float32)
            if mu > 0:
                elements[row, 14] = (
                    2 * mu * (4 * mu + 3 * lam) / (2 * mu + lam)
                ).bitcast(cutlass.Uint32)
                elements[row, 15] = (lam / mu).bitcast(cutlass.Uint32)
                elements[row, 6] = elements[row, 6] | 4
            elif lam > 0:
                cute.arch.atomic_max(error.iterator, cutlass.Int32(1))
        else:
            weights = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
            weights.fill(0.0)
            a, b = elements[row, 2], elements[row, 3]
            for side in cutlass.range_constexpr(2):
                v = elements[row, side]
                dot0, dot1, area2 = (
                    cutlass.Float32(0),
                    cutlass.Float32(0),
                    cutlass.Float32(0),
                )
                for i in cutlass.range_constexpr(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    edge = rest[b, i] - rest[a, i]
                    dot0 += edge * (rest[v, i] - rest[a, i])
                    dot1 -= edge * (rest[v, i] - rest[b, i])
                    cross = (rest[b, j] - rest[a, j]) * (rest[v, k] - rest[a, k]) - (
                        rest[b, k] - rest[a, k]
                    ) * (rest[v, j] - rest[a, j])
                    area2 += cross * cross
                if area2 <= 0:
                    cute.arch.atomic_max(error.iterator, cutlass.Int32(2))
                area = cute.math.sqrt(area2)
                weights[2] += dot1 / area
                weights[3] += dot0 / area
                weights[side] = -(dot0 / area + dot1 / area)
            length = elements[row, 7].bitcast(cutlass.Float32)
            for i in cutlass.range_constexpr(2):
                elements[row, 11 + i] = (
                    elements[row, 11 + i].bitcast(cutlass.Float32) / length
                ).bitcast(cutlass.Uint32)
            norm2 = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                curvature = cutlass.Float32(0)
                for c in cutlass.range_constexpr(4):
                    curvature += weights[c] * (rest[elements[row, c], i] - rest[a, i])
                elements[row, 13 + i] = curvature.bitcast(cutlass.Uint32)
                norm2 += curvature * curvature
            for c in cutlass.range_constexpr(4):
                elements[row, 7 + c] = weights[c].bitcast(cutlass.Uint32)
            elements[row, 16] = cute.math.sqrt(norm2).bitcast(cutlass.Uint32)
            elements[row, 6] = elements[row, 6] | 4


@variants(())
@cute.jit
def pd_elements(
    elements: cute.Tensor,
    rest: cute.Tensor,
    triangles: cutlass.Int32,
    error: cute.Tensor,
    stream: cuda.CUstream,
):
    _pd(elements, rest, triangles, error).launch(
        grid=[cute.ceil_div(cute.size(elements, mode=[0]), 128), 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


@cute.kernel
def _publish(original, rhs, solution, soft_result, correction, info, diagnostic, inverse, soft):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(rhs, mode=[0]):
        rhs[row] = original[row]
        if row < 3 * soft:
            # A live drag can pin a vertex after the basis was built.
            value = correction[row] if inverse[row, row % 3] > 0 else cutlass.Float32(0)
            solution[row // 3, row % 3, 0] += value
            soft_result[row // 3, row % 3] += value
    if row == 0 and info[0] != 0:
        cute.arch.atomic_add(diagnostic.iterator, cutlass.Int32(1))


@variants(())
@cute.jit
def publish(
    original: cute.Tensor,
    rhs: cute.Tensor,
    solution: cute.Tensor,
    soft_result: cute.Tensor,
    correction: cute.Tensor,
    info: cute.Tensor,
    diagnostic: cute.Tensor,
    inverse: cute.Tensor,
    soft: cutlass.Int32,
    stream: cuda.CUstream,
):
    _publish(
        original, rhs, solution, soft_result, correction, info, diagnostic, inverse, soft
    ).launch(
        grid=[cute.ceil_div(cute.size(rhs, mode=[0]), 128), 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


def aot_exports():
    for fn in (free_vertices, laplacian, expand, action, pd_elements, publish):
        yield fn, (), "solver_galerkin_" + fn.__name__


def aot_arguments(function, choices):
    i, f, u = cutlass.Int32, cutlass.Float32, cutlass.Uint32
    layouts = {
        free_vertices: ((i, 2), (i, 1), (i, 1)),
        laplacian: ((i, 2), (i, 1), (f, 2)),
        expand: ((f, 2), (i, 1), (f, 2)),
        action: ((i, 1), (i, 2), (f, 1), (f, 2), (i, 1), (i, 2), (f, 2), (f, 3)),
        publish: ((f, 1), (f, 1), (f, 3), (f, 2), (f, 1), (i, 1), (i, 2), (f, 2), i),
        pd_elements: ((u, 2), (f, 2), i, (i, 1)),
    }
    args = []
    for arg in layouts[function]:
        if arg is i:
            args.append(i(0))
        else:
            dtype, rank = arg
            args.append(
                cute.runtime.make_fake_tensor(
                    dtype,
                    tuple(cute.sym_int32() for _ in range(rank)),
                    tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,),
                )
            )
    return (*args, make_fake_stream())
