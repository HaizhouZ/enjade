# ruff: noqa: E741
"""Native assembly preparation kernels."""
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.common.math import cross, dot, sym_index
from vertex_lab.common.views import local_arrays, view
from vertex_lab.common.fields import Field

@cute.kernel
def _plane_table(plane_input: cute.Tensor, settings: cute.Tensor, scalars: cute.Tensor, previous_normals: cute.Tensor, table: cute.Tensor, counts: cute.Tensor, dt_offset: cutlass.Int32):
    assert settings is not None
    assert scalars is not None
    world = cute.arch.block_idx()[0]
    if cute.arch.thread_idx()[0] == 0:
        for p in range(cute.size(plane_input, mode=[1])):
            for k in cutlass.range_constexpr(3):
                table[world, p, k] = plane_input[world, p, k]
                table[world, p, 4 + k] = previous_normals[
                    world, p, k
                ]
            table[world, p, 3] = (
                cutlass.Float32(settings[world, 9])
                + cutlass.Float32(plane_input[world, p, 3])
            )
            table[world, p, 7] = plane_input[world, p, 3]
            table[world, p, 8] = settings[
                world, 11
            ]
            table[world, p, 9] = (
                cutlass.Float32(settings[world, 12])
                / cutlass.Float32(scalars[world, dt_offset])
            )
            for coefficient in cutlass.range_constexpr(4):
                table[world, p, 10 + coefficient] = (
                    settings[world, 4 + coefficient]
                )
            table[world, p, 14] = settings[
                world, 10
            ]
            table[world, p, 15] = settings[
                world, 13
            ]
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    if b >= a:
                        table[world, p, 16 + sym_index(a, b, 3)] = (
                            cutlass.Float32(plane_input[world, p, a])
                            * cutlass.Float32(plane_input[world, p, b])
                        )
            if p == 0:
                counts[world] = 0



@cute.kernel
def _plane_count(status: cute.Tensor, counts: cute.Tensor):
    assert status is not None
    for w in range(cute.arch.thread_idx()[0], cute.size(status, mode=[0]), cute.arch.block_dim()[0]):
        status[w, 1] = (
            cutlass.Int32(status[w, 1])
            + cutlass.Int32(counts[w])
        )


@cute.jit
def prior_membrane_metric(I, F, e, w, metric):
    assert I is not None
    assert F is not None
    p0, p1 = local_arrays(2)
    a = cutlass.Int32(I[w, cutlass.Int32(I[w, Field.tri_indices]) + 3 * e])
    b = cutlass.Int32(I[w, cutlass.Int32(I[w, Field.tri_indices]) + 3 * e + 1])
    c = cutlass.Int32(I[w, cutlass.Int32(I[w, Field.tri_indices]) + 3 * e + 2])
    for k in cutlass.range_constexpr(3):
        e0 = (
            cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * b + k])
            - cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * a + k])
        )
        e1 = (
            cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * c + k])
            - cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * a + k])
        )
        p0[k] = (
            e0 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.tri_poses]) + 4 * e])
            + e1 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.tri_poses]) + 4 * e + 2])
        )
        p1[k] = (
            e0 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.tri_poses]) + 4 * e + 1])
            + e1 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.tri_poses]) + 4 * e + 3])
        )
    metric[0] = dot(p0, p0)
    metric[1] = dot(p0, p1)
    metric[2] = dot(p1, p1)



@cute.jit
def prior_bending_angle(I, F, e, w, theta, valid):
    """Physical previous-state dihedral angle."""
    assert I is not None
    assert F is not None
    x = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
    a, b, c, d, edge, n1, n2, eh, cr = local_arrays(9)
    valid[0] = 0
    theta[0] = 0.0
    for i in cutlass.range_constexpr(4):
        for j in cutlass.range_constexpr(3):
            v = cutlass.Int32(I[w, cutlass.Int32(I[w, Field.edge_indices]) + 4 * e + i])
            x[i, j] = cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * v + j])
    for k in cutlass.range_constexpr(3):
        a[k] = x[2, k] - x[0, k]
        b[k] = x[3, k] - x[0, k]
        c[k] = x[3, k] - x[1, k]
        d[k] = x[2, k] - x[1, k]
        edge[k] = x[3, k] - x[2, k]
    cross(a, b, n1)
    cross(c, d, n2)
    l1 = cute.math.sqrt(dot(n1, n1))
    l2 = cute.math.sqrt(dot(n2, n2))
    le = cute.math.sqrt(dot(edge, edge))
    if (
        l1 >= 1e-6 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.length_scale])]) * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.length_scale])])
        and l2
        >= 1e-6 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.length_scale])]) * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.length_scale])])
        and le >= 1e-6 * cutlass.Float32(F[w, cutlass.Int32(I[w, Field.length_scale])])
    ):
        valid[0] = 1
        for k in cutlass.range_constexpr(3):
            n1[k] *= 1.0 / l1
            n2[k] *= 1.0 / l2
            eh[k] = edge[k] * (1.0 / le)
        cross(n1, n2, cr)
        sn = dot(cr, eh)
        cs = dot(n1, n2)
        theta[0] = cute.math.atan2(sn, cs)



@cute.jit
def checked_float(error, value):
    encoded = cutlass.Float32(value)
    if not cute.math.isfinite(encoded):
        cute.arch.atomic_max(error.iterator, cutlass.Int32(1))
    return encoded



@cute.kernel
def _prior(I_data: cute.Tensor, F_data: cute.Tensor, error: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, edge_angles: cute.Tensor, scales: cute.Tensor):
    assert I_data is not None
    assert F_data is not None
    width = cute.size(I_data, mode=[1])
    triangles = cute.size(prior0, mode=[0])
    edges = cute.size(prior1, mode=[0])
    layout = view(I_data, (width,), dtype=cutlass.Int32)
    total = max(triangles, edges)
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for vv in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        v = bx * 128 + vv
        if v < total:
            I = view(I_data, (width,),
                     offset=w * cute.get(I_data.stride, mode=[0]), dtype=cutlass.Int32)
            if v < triangles:
                metric = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                prior_membrane_metric(I_data, F_data, v, w, metric)
                for j in cutlass.range_constexpr(3):
                    F_data[
                        w, layout[Field.prior_tri_metric] + 3 * v + j
                    ] = metric[j]
                    (prior0)[v, w, j] = checked_float(error,
                        metric[j] - cutlass.Float32(j != 1)
                    )
                (prior0)[v, w, 3] = cutlass.Float32(0)
            if v < edges:
                theta = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
                valid = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
                theta[0] = 0.0
                valid[0] = 0
                if (
                    I[I[Field.edge_indices] + v * 4] >= 0
                    and I[I[Field.edge_indices] + v * 4 + 1] >= 0
                ):
                    prior_bending_angle(I_data, F_data, v, w, theta, valid)
                F_data[
                    w, layout[Field.prior_edge_angle] + v * 2
                ] = theta[0]
                F_data[
                    w, layout[Field.prior_edge_angle] + v * 2 + 1
                ] = cutlass.Float32(valid[0])
                (prior1)[v, w, 0] = checked_float(error,
                    theta[0]
                    - cutlass.Float32(edge_angles[v, w]) * cutlass.Float32(scales[3]),
                )
                (prior1)[v, w, 1] = cutlass.Uint32(valid[0]).bitcast(cutlass.Float32)

@variants(())
@cute.jit
def plane_table(
    plane_input: cute.Tensor,
    settings: cute.Tensor,
    scalars: cute.Tensor,
    previous_normals: cute.Tensor,
    table: cute.Tensor,
    counts: cute.Tensor,
    dt_offset: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(plane_input, mode=[0]) > 0:
        _plane_table(plane_input, settings, scalars, previous_normals, table, counts, dt_offset).launch(grid=(cute.size(plane_input, mode=[0]), 1, 1), block=(1, 1, 1), stream=stream)


@variants(())
@cute.jit
def plane_count(
    status: cute.Tensor,
    counts: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(status, mode=[0]) > 0:
        _plane_count(status, counts).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def prior(
    I_data: cute.Tensor,
    F_data: cute.Tensor,
    error: cute.Tensor,
    prior0: cute.Tensor,
    prior1: cute.Tensor,
    edge_angles: cute.Tensor,
    scales: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(I_data, mode=[0]) > 0 and max(cute.size(prior0, mode=[0]), cute.size(prior1, mode=[0])) > 0:
        _prior(I_data, F_data, error, prior0, prior1, edge_angles, scales).launch(grid=(cute.ceil_div(max(cute.size(prior0, mode=[0]), cute.size(prior1, mode=[0])), 128), cute.size(I_data, mode=[0]), 1), block=(128, 1, 1), stream=stream)


def aot_exports():
    for function in (plane_table, plane_count, prior):
        yield function, (), "assembly_local_" + function.__name__


def aot_arguments(function, choices):
    layouts = {
        plane_table: ((cutlass.Float32, 3), (cutlass.Float32, 2), (cutlass.Float32, 2),
                      (cutlass.Float32, 3), (cutlass.Float32, 3), (cutlass.Int32, 1)),
        plane_count: ((cutlass.Int32, 2), (cutlass.Int32, 1)),
        prior: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Int32, 1),
                (cutlass.Float32, 3), (cutlass.Float32, 3), (cutlass.Float32, 2),
                (cutlass.Float32, 1)),
    }
    tensors = tuple(cute.runtime.make_fake_tensor(
        dtype, tuple(cute.sym_int32() for _ in range(rank)),
        (*[cute.sym_int64() for _ in range(rank - 1)], 1),
    ) for dtype, rank in layouts[function])
    args = ((*tensors, cutlass.Int32(0), make_fake_stream()) if function is plane_table
            else (*tensors, make_fake_stream()))
    return args
