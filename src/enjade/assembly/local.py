# ruff: noqa: E741
"""Native assembly preparation kernels."""
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from enjade.aot.declarations import variants
from enjade.common.math import cross, determinant, dot, sym_index
from enjade.common.views import local_arrays, view
from enjade.common.fields import Field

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
def prior_bending_angle(I, F, e, w, theta, valid, accepted=None):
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
            if cutlass.const_expr(accepted is None):
                x[i, j] = cutlass.Float32(F[w, cutlass.Int32(I[w, Field.old_q]) + 3 * v + j])
            else:
                x[i, j] = accepted[w, v, j]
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


@cute.jit
def eig3(A, U):
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            U[i, j] = cutlass.Float32(i == j)
    for sweep in cutlass.range(8):
        for pair in cutlass.range(3):
            p = 0 if pair < 2 else 1
            q = 1 if pair == 0 else 2
            if abs(A[p, q]) > 1e-7 * (1 + abs(A[p, p]) + abs(A[q, q])):
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = cute.math.copysign(
                    1.0 / (abs(theta) + cute.math.sqrt(1 + theta * theta)), theta
                )
                c = 1 / cute.math.sqrt(1 + t * t)
                s = t * c
                apq = A[p, q]
                A[p, p] -= t * apq
                A[q, q] += t * apq
                A[p, q] = cutlass.Float32(0)
                A[q, p] = cutlass.Float32(0)
                for k in cutlass.range(3):
                    if k != p and k != q:
                        ap = A[k, p]
                        aq = A[k, q]
                        A[k, p] = c * ap - s * aq
                        A[p, k] = A[k, p]
                        A[k, q] = s * ap + c * aq
                        A[q, k] = A[k, q]
                    up = U[k, p]
                    uq = U[k, q]
                    U[k, p] = c * up - s * uq
                    U[k, q] = s * up + c * uq


@cute.jit
def j2_return(gram, correction, shear, yield_stress, hardening, alpha, original):
    # Radial return in deviatoric Kirchhoff stress for the native solid.
    # tau_dev = mu * dev(b_e). A common principal shift preserves det(Fp).
    mean = (gram[0,0] + gram[1,1] + gram[2,2]) / 3
    norm = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        norm += (gram[i,i] - mean) * (gram[i,i] - mean)
    trial = shear * cute.math.sqrt(1.5 * norm)
    limit = yield_stress + hardening * cutlass.Float32(alpha[original])
    if trial > limit:
        det = gram[0,0] * gram[1,1] * gram[2,2]
        lo = limit / trial
        hi = cutlass.Float32(1)
        # Solve q_new = sigma_y + H (alpha + ||delta log U_p||_eq).
        # When H is zero the stress scale is known exactly.
        iters = cutlass.Int32(18 if hardening > 0 else 1)
        increment = cutlass.Float32(0)
        for step in range(iters):
            a = (lo + hi) * 0.5 if hardening > 0 else lo
            shift = mean * (1 - a)
            # Starting at the trial mean lies above the positive cubic root.
            # All three corrected principal values remain positive.
            for iteration in range(10):
                x = a * gram[0,0] + shift
                y = a * gram[1,1] + shift
                z = a * gram[2,2] + shift
                shift -= (x*y*z-det) / max(x*y+y*z+z*x, 1e-20)
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                ratio = max((a * gram[i,i] + shift) / gram[i,i], 1e-20)
                correction[i] = cute.math.sqrt(ratio) - 1.0
                logp = 0.5 * cute.math.log(ratio)
                square += logp * logp
            increment = cute.math.sqrt((2.0/3.0) * square)
            if a * trial < limit + hardening * increment:
                lo = a
            else:
                hi = a
        alpha[original] += increment
    return trial > limit


@cute.jit
def plastic_metric(dim: cutlass.Constexpr, integers, scalars, positions, elements,
                   row, original, threshold, fraction, alpha, yield_stress, hardening, along, across):
    # Dm^-1 <- Dm^-1 V diag(exp(-delta_log_stretch)) V^T.
    # Pad shell metrics with a unit eigenvalue normal to the material.
    pose = cutlass.Int32(integers[0, Field.tri_poses if dim == 2 else Field.tet_poses]) + dim * dim * original
    rest, deformation, gram, basis = local_arrays(4, (3, 3))
    origin = cutlass.Int32(elements[row, 0])
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            rest[i, j] = cutlass.Float32(i == j)
            if cutlass.const_expr(i < dim and j < dim):
                rest[i, j] = scalars[0, pose + dim * i + j]
            deformation[i, j] = 0.0
    for k in cutlass.range_constexpr(dim):
        vertex = cutlass.Int32(elements[row, k + 1])
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(dim):
                deformation[i, j] += (positions[0, vertex, i] - positions[0, origin, i]) * rest[k, j]
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            gram[i, j] = cutlass.Float32(i == j and i >= dim)
            for k in cutlass.range_constexpr(3):
                gram[i, j] += deformation[k, i] * deformation[k, j]
    valid = determinant(gram) > 1e-12
    if cutlass.const_expr(dim == 3):
        valid = valid and determinant(deformation) > 0
    # Independently relax axial log stretches in the material frame.
    # Leave the angle between the columns unchanged (elastic shear).
    if valid and along >= 0:
        for j in cutlass.range_constexpr(2):
            limit = along if j == 0 else across
            eps = 0.5 * cute.math.log(max(gram[j, j], 1e-12))
            excess = eps - max(-limit, min(limit, eps))
            factor = cute.math.exp(-fraction * excess)
            for i in cutlass.range_constexpr(2):
                value = rest[i, j] * factor
                scalars[0, pose + 2 * i + j] = value
                elements[row, 7 + 2 * i + j] = value.bitcast(cutlass.Uint32)
    elif valid:
        eig3(gram, basis)
        correction = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        yielded = cutlass.Boolean(False)
        if yield_stress > 0:
            props = cutlass.Int32(integers[0, Field.tet_materials]) + 3 * original
            yielded = j2_return(gram, correction, cutlass.Float32(scalars[0, props]),
                                yield_stress, hardening, alpha, original)
        else:
            for i in cutlass.range_constexpr(dim):
                strain = 0.5 * cute.math.log(max(gram[i, i], 1e-12))
                delta = strain - max(-threshold, min(threshold, strain))
                yielded = yielded or delta != 0
                correction[i] = cute.math.exp(-fraction * delta) - 1.0
        if yielded:
            for i in cutlass.range_constexpr(dim):
                for j in cutlass.range_constexpr(dim):
                    value = cutlass.Float32(rest[i, j])
                    for k in cutlass.range_constexpr(dim):
                        for a in cutlass.range_constexpr(dim):
                            value += rest[i, a] * basis[a, k] * correction[k] * basis[j, k]
                    scalars[0, pose + dim * i + j] = value
                    if cutlass.const_expr(dim == 2):
                        elements[row, 7 + dim * i + j] = value.bitcast(cutlass.Uint32)


@cute.kernel
def _plastic(integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor,
             elements: cute.Tensor, angles: cute.Tensor, scales: cute.Tensor,
             status: cute.Tensor, alpha: cute.Tensor, yield_stress: cutlass.Float32, hardening: cutlass.Float32,
             strain: cutlass.Float32, angle: cutlass.Float32,
             along: cutlass.Float32, across: cutlass.Float32, decay: cutlass.Float32,
             rate: cutlass.Float32):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(elements, mode=[0]) and status[0, 2] == 0:
        kind = cutlass.Int32(elements[row, 4])
        original = cutlass.Int32(elements[row, 5])
        dt = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.dt])])
        fraction = 1.0 - cute.math.exp(-rate * dt)
        if kind == 1:
            if angle >= 0:
                theta = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                prior_bending_angle(integers, scalars, original, 0, theta, valid, positions)
                rest = elements[row, 8].bitcast(cutlass.Float32)
                delta = theta[0] - rest
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                if valid[0] != 0 and abs(delta) > angle:
                    flow = fraction * (delta - max(-angle, min(angle, delta)))
                    if decay > 0:
                        stiffness = elements[row, 11].bitcast(cutlass.Float32)
                        stiffness *= cute.math.exp(-decay * abs(flow))
                        elements[row, 11] = stiffness.bitcast(cutlass.Uint32)
                        scalars[0, cutlass.Int32(integers[0, Field.edge_bending_properties]) + 2 * original] = stiffness
                    value = rest + flow
                    value = cute.math.atan2(cute.math.sin(value), cute.math.cos(value))
                    elements[row, 8] = value.bitcast(cutlass.Uint32)
                    scalars[0, cutlass.Int32(integers[0, Field.edge_rest_angle]) + original] = value
                    angles[original, 0] = value / scales[3]
        elif strain >= 0 or along >= 0 or (kind == 2 and yield_stress > 0):
            if kind == 0:
                plastic_metric(2, integers, scalars, positions, elements, row, original, strain, fraction, alpha, yield_stress, hardening, along, across)
            else:
                plastic_metric(3, integers, scalars, positions, elements, row, original, strain, fraction, alpha, yield_stress, hardening, along, across)


@variants(())
@cute.jit
def plastic(integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor,
            elements: cute.Tensor, angles: cute.Tensor, scales: cute.Tensor,
            status: cute.Tensor, alpha: cute.Tensor, yield_stress: cutlass.Float32, hardening: cutlass.Float32,
             strain: cutlass.Float32, angle: cutlass.Float32,
             along: cutlass.Float32, across: cutlass.Float32, decay: cutlass.Float32,
            rate: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(elements, mode=[0])
    if count > 0:
        _plastic(integers, scalars, positions, elements, angles, scales, status,
                 alpha, yield_stress, hardening, strain, angle, along, across, decay, rate).launch(grid=(cute.ceil_div(count, 128), 1, 1),
                                             block=(128, 1, 1), stream=stream)


def aot_exports():
    for function in (plane_table, plane_count, prior, plastic):
        yield function, (), "assembly_local_" + function.__name__


def aot_arguments(function, choices):
    layouts = {
        plastic: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 3),
                  (cutlass.Uint32, 2), (cutlass.Float32, 2), (cutlass.Float32, 1),
                  (cutlass.Int32, 2), (cutlass.Float32, 1)),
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
    if function is plastic:
        return (*tensors, *(cutlass.Float32(0) for _ in range(8)), make_fake_stream())
    if function is plane_table:
        return (*tensors, cutlass.Int32(0), make_fake_stream())
    return (*tensors, make_fake_stream())
