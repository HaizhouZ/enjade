"""CuTe AOT building blocks for spatial DAT row assembly.

Arrays are contiguous device tensors; bases and packed values are rank two.  The dimensions ns (soft
vertices), nb (bodies), nv (all vertices), and capacity are model parameters,
not fixed Franka constants.  Source IDs use 4 * pair + endpoint; VT uses
endpoints 0..2 and EE uses 0..3, in native source order.

Exports cover ABD midpoint velocity decomposition, box costs, point-mode/chord
preparation, joint rows, raw VT/EE endpoint rows, normalized owner-column
packing including rigid floor bounds, and status-gated motion publication.
Publication requires the caller to finish full original-row certification first.
select_endpoints produces source-ordered ids and mesh_count for endpoint_rows
and pack_owner. Selection scratch keep/local_prefix each have 4*pair_capacity
entries; block_totals/block_offsets each have max(1, ceil(4*pair_capacity/128))
entries. ids has id_capacity entries; selected_count retains the full count and
status[2] receives bit 32 on invalid live count or output overflow. The caller
must use the same id_capacity for endpoint_rows and pack_owner.
raw_values/raw_bounds come from endpoint_rows. pack_owner writes bases[row, 2]
and values[14, row] for batch_admission and screening. rigid_margin is supplied in model length units;
the original CUDA path uses 8e-7 in its native length units. No scalar-slide
comparison mode is implemented here.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants


@cute.kernel
def _prepare(soft: cute.Tensor, plane: cute.Tensor, fixed: cute.Tensor,
             anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
             owner: cute.Tensor, points: cute.Tensor, caps: cute.Tensor,
             packed: cute.Tensor, cache: cute.Tensor, chord: cute.Tensor,
             ns: cutlass.Int32, nb: cutlass.Int32, nv: cutlass.Int32):
    t = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    n = 3 * ns + 7 * nb
    if t < ns:
        norm = cutlass.Float64(0.0)
        for k in cutlass.range_constexpr(3):
            d = cutlass.Float64(soft[3*t+k])
            norm += d*d
        for k in cutlass.range_constexpr(3):
            j = 3*t+k
            cap = cutlass.Float64(plane[t]) if k == 2 else cutlass.Float64(1.0)
            caps[j] = cap
            value = cutlass.Float64(0.0)
            if norm != 0.0:
                d = cutlass.Float64(soft[j])
                value = (d*d/norm)*cap
            packed[n+9+j] = cutlass.Float32(value)
            chord[j] = cutlass.Float64(soft[j])
    if t < nb:
        cap = cutlass.Float64(0.0) if fixed[t] != 0 else cutlass.Float64(1.0)
        for k in cutlass.range_constexpr(7):
            j = 3*ns+7*t+k
            caps[j] = cap
            packed[n+9+j] = cutlass.Float32(cap/7.0)
    if t < 3*(nv-ns):
        point, axis = t//3, t%3
        b = owner[ns+point]
        d = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
        for k in cutlass.range_constexpr(4):
            value = cutlass.Float64(0.0)
            for j in cutlass.range_constexpr(3):
                value += modes[36*b+9*k+3*axis+j]*points[3*point+j]
            cache[12*point+4*axis+k] = value
            d += value
        chord[3*ns+t] = d


@variants(())
@cute.jit
def prepare(soft: cute.Tensor, plane: cute.Tensor, fixed: cute.Tensor,
            anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
            owner: cute.Tensor, points: cute.Tensor, caps: cute.Tensor,
            packed: cute.Tensor, cache: cute.Tensor, chord: cute.Tensor,
            ns: cutlass.Int32, nb: cutlass.Int32, nv: cutlass.Int32,
            stream: cuda.CUstream):
    size = max(ns, max(nb, 3*(nv-ns)))
    _prepare(soft, plane, fixed, anchor, trial, modes, owner, points, caps,
             packed, cache, chord, ns, nb, nv).launch(
                 grid=[cute.ceil_div(size, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _endpoint_rows(ids: cute.Tensor, count: cute.Tensor, pairs: cute.Tensor,
                   geometry: cute.Tensor, coeff: cute.Tensor, anchor: cute.Tensor,
                   trial: cute.Tensor, owner: cute.Tensor, soft: cute.Tensor,
                   cache: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   bounds: cute.Tensor, status: cute.Tensor, capacity: cutlass.Int32, ns: cutlass.Int32,
                   stride: cutlass.Int32, gamma: cutlass.Float64, rigid_margin: cutlass.Float64):
    i = cute.arch.block_idx()[0]*128 + cute.arch.thread_idx()[0]
    row, slot = i//14, i%14
    if status[2] == 0 and row < min(count[0], capacity):
        source = ids[row]
        pair, h, mode = source//4, source%4, slot%7
        edge = pairs[5*pair] != 0
        left = pairs[5*pair+1+(h//2 if edge else 0)]
        right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
        v = left if slot < 7 else right
        col = cutlass.Int32(0)
        value = cutlass.Float64(0.0)
        if v < ns:
            if mode < 3:
                col = 3*v+mode
                value = cutlass.Float64(geometry[stride*pair+mode])*cutlass.Float64(soft[col])
        else:
            b = owner[v]
            col = 3*ns+7*b+mode
            for axis in cutlass.range_constexpr(3):
                motion = cutlass.Float64(0.0)
                if mode < 3:
                    if mode == axis:
                        motion = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
                else:
                    motion = cache[12*(v-ns)+4*axis+mode-3]
                value += cutlass.Float64(geometry[stride*pair+axis])*motion
        columns[i] = col
        values[i] = -value if slot < 7 else value
        if slot == 0:
            limit = gamma*cutlass.Float64(coeff[8*pair+h])
            if left >= ns or right >= ns:
                limit = max(cutlass.Float64(0.0), limit-rigid_margin)
            bounds[row] = limit


@variants(())
@cute.jit
def endpoint_rows(ids: cute.Tensor, count: cute.Tensor, pairs: cute.Tensor,
                  geometry: cute.Tensor, coeff: cute.Tensor, anchor: cute.Tensor,
                  trial: cute.Tensor, owner: cute.Tensor, soft: cute.Tensor,
                  cache: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                  bounds: cute.Tensor, status: cute.Tensor, capacity: cutlass.Int32, ns: cutlass.Int32,
                  stride: cutlass.Int32, gamma: cutlass.Float64, rigid_margin: cutlass.Float64, stream: cuda.CUstream):
    _endpoint_rows(ids, count, pairs, geometry, coeff, anchor, trial, owner, soft,
                   cache, columns, values, bounds, status, capacity, ns, stride, gamma, rigid_margin).launch(
                       grid=[cute.ceil_div(14*capacity, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _analytic_endpoint_rows(ids: cute.Tensor, count: cute.Tensor, pairs: cute.Tensor,
                            geometry: cute.Tensor, coeff: cute.Tensor, anchor: cute.Tensor,
                            trial: cute.Tensor, owner: cute.Tensor, soft: cute.Tensor,
                            cache: cute.Tensor, shape_ids: cute.Tensor, shape_upper: cute.Tensor,
                            columns: cute.Tensor, values: cute.Tensor, bounds: cute.Tensor,
                            status: cute.Tensor, capacity: cutlass.Int32, ns: cutlass.Int32,
                            stride: cutlass.Int32, gamma: cutlass.Float64, rigid_margin: cutlass.Float64):
    i = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    row, slot = i//14, i%14
    if status[2] == 0 and row < min(count[0], capacity):
        source = ids[row]
        pair, h, mode = source//4, source%4, slot%7
        edge = pairs[5*pair] != 0
        left = pairs[5*pair+1+(h//2 if edge else 0)]
        right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
        side = 0 if slot < 7 else 1
        v = left if side == 0 else right
        shape = shape_ids[2*pair+side]
        valid = shape >= -1
        col = cutlass.Int32(0)
        value = cutlass.Float64(0.0)
        if shape >= 0:
            valid = valid and v >= ns and v < cute.size(owner, mode=[0])
            body = cutlass.Int32(-1)
            if v >= ns and v < cute.size(owner, mode=[0]):
                body = owner[v]
            valid = (valid and body >= 0 and body < cute.size(anchor, mode=[0])//12
                     and body < cute.size(trial, mode=[0])//12 and 8*pair+4*side+3 < cute.size(shape_upper, mode=[0]))
            if valid:
                col = 3*ns+7*body+mode
                if mode < 3:
                    normal = cutlass.Float64(geometry[stride*pair+mode])
                    delta = cutlass.Float64(trial[12*body+mode])-cutlass.Float64(anchor[12*body+mode])
                    value = cute.math.mul(-normal if side == 0 else normal, delta,
                                          rounding=cute.math.RoundingMode.UP)
                else:
                    value = shape_upper[8*pair+4*side+mode-3]
        elif v < ns:
            if mode < 3:
                col = 3*v+mode
                value = cutlass.Float64(geometry[stride*pair+mode])*cutlass.Float64(soft[col])
            value = -value if side == 0 else value
        else:
            body = owner[v]
            col = 3*ns+7*body+mode
            for axis in cutlass.range_constexpr(3):
                motion = cutlass.Float64(0.0)
                if mode < 3:
                    if mode == axis:
                        motion = cutlass.Float64(trial[12*body+axis])-cutlass.Float64(anchor[12*body+axis])
                else:
                    motion = cache[12*(v-ns)+4*axis+mode-3]
                value += cutlass.Float64(geometry[stride*pair+axis])*motion
            value = -value if side == 0 else value
        valid = valid and cute.math.isfinite(value)
        columns[i], values[i] = col, value
        if slot == 0:
            analytic = shape_ids[2*pair] >= 0 or shape_ids[2*pair+1] >= 0
            limit = (cute.math.mul(gamma, cutlass.Float64(coeff[8*pair+h]), rounding=cute.math.RoundingMode.DOWN)
                     if analytic else gamma*cutlass.Float64(coeff[8*pair+h]))
            if left >= ns or right >= ns:
                limit = max(cutlass.Float64(0.0),
                            cute.math.add(limit, -rigid_margin, rounding=cute.math.RoundingMode.DOWN)
                            if analytic else limit-rigid_margin)
            bounds[row] = limit
            valid = valid and cute.math.isfinite(limit) and cute.math.isfinite(gamma) and cute.math.isfinite(rigid_margin)
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@variants(())
@cute.jit
def analytic_endpoint_rows(ids: cute.Tensor, count: cute.Tensor, pairs: cute.Tensor,
                           geometry: cute.Tensor, coeff: cute.Tensor, anchor: cute.Tensor,
                           trial: cute.Tensor, owner: cute.Tensor, soft: cute.Tensor,
                           cache: cute.Tensor, shape_ids: cute.Tensor, shape_upper: cute.Tensor,
                           columns: cute.Tensor, values: cute.Tensor, bounds: cute.Tensor,
                           status: cute.Tensor, capacity: cutlass.Int32, ns: cutlass.Int32,
                           stride: cutlass.Int32, gamma: cutlass.Float64, rigid_margin: cutlass.Float64,
                           stream: cuda.CUstream):
    _analytic_endpoint_rows(ids, count, pairs, geometry, coeff, anchor, trial, owner, soft, cache,
                            shape_ids, shape_upper, columns, values, bounds, status, capacity, ns,
                            stride, gamma, rigid_margin).launch(grid=[cute.ceil_div(14*capacity, 128), 1, 1],
                                                               block=[128, 1, 1], stream=stream)


def aot_exports():
    yield analytic_plane_inputs, (), "solver_hybrid_dat_assembly_analytic_plane_inputs"
    yield analytic_plane_rows, (), "solver_hybrid_dat_assembly_analytic_plane_rows"
    yield analytic_support_jobs, (), "solver_hybrid_dat_assembly_analytic_support_jobs"
    yield analytic_mode_support, (), "solver_hybrid_dat_assembly_analytic_mode_support"
    yield scalar_sparse, (), "solver_hybrid_dat_assembly_scalar_sparse"
    yield append_scalar, (), "solver_hybrid_dat_assembly_append_scalar"
    yield prepare_objective, (), "solver_hybrid_dat_assembly_prepare_objective"
    yield restore_mm, (), "solver_hybrid_dat_assembly_restore_mm"
    yield accept_spatial, (), "solver_hybrid_dat_assembly_accept_spatial"
    yield decompose_modes, (), "solver_hybrid_dat_assembly_decompose_modes"
    yield prepare, (), "solver_hybrid_dat_assembly_prepare"
    yield endpoint_rows, (), "solver_hybrid_dat_assembly_endpoint_rows"
    yield analytic_endpoint_rows, (), "solver_hybrid_dat_assembly_analytic_endpoint_rows"
    yield joint_rows, (), "solver_hybrid_dat_assembly_joint_rows"
    yield pack_owner, (), "solver_hybrid_dat_assembly_pack_owner"
    yield pack_analytic_owner, (), "solver_hybrid_dat_assembly_pack_analytic_owner"
    yield select_endpoints, (), "solver_hybrid_dat_assembly_select_endpoints"
    yield select_analytic_endpoints, (), "solver_hybrid_dat_assembly_select_analytic_endpoints"


def aot_arguments(function, choices):
    def tensor(dtype):
        return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(),), (1,))
    i, f, d = cutlass.Int32, cutlass.Float32, cutlass.Float64
    if function is analytic_plane_rows:
        def tensor2(dtype):
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()),
                                                 (cute.sym_int64(), 1))
        return (tensor(i), tensor(i), tensor(f), tensor(f), tensor(f), tensor(f), tensor(i),
                tensor(d), tensor(d), tensor(d), tensor(i), tensor2(i), tensor2(d), tensor(d),
                i(0), i(0), i(0), tensor(i), i(0), i(0), i(0), d(0), d(0), d(0), make_fake_stream())
    if function is analytic_plane_inputs:
        return (tensor(f), tensor(f), tensor(i), tensor(f), tensor(d), tensor(i),
                i(0), i(0), i(0), i(0), make_fake_stream())
    if function is analytic_support_jobs:
        return (tensor(i), tensor(f), tensor(i), tensor(i), tensor(i), tensor(f),
                tensor(i), i(0), i(0), make_fake_stream())
    if function is analytic_mode_support:
        return (tensor(i), tensor(f), tensor(f), tensor(i), tensor(f), tensor(d),
                tensor(d), tensor(i), i(0), make_fake_stream())
    if function is scalar_sparse:
        def matrix(dtype):
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()),
                                                 (cute.sym_int64(), 1))
        return (matrix(f), tensor(f), tensor(f), tensor(f), tensor(i), tensor(i),
                tensor(i), tensor(f), tensor(i), tensor(i), tensor(i), tensor(i), tensor(i),
                matrix(i), matrix(d), tensor(d), tensor(d), tensor(d), tensor(i),
                i(0), i(0), i(0), i(0), i(0), f(0), make_fake_stream())
    if function is append_scalar:
        def matrix(dtype):
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()),
                                                 (cute.sym_int64(), 1))
        return (tensor(f), tensor(f), tensor(i), matrix(f), tensor(f), tensor(f),
                tensor(d), tensor(i), matrix(f), tensor(f), tensor(f), tensor(i),
                tensor(i), tensor(i), i(0), i(0), i(0), make_fake_stream())
    if function is restore_mm:
        return (tensor(f), tensor(d), tensor(i), i(0), make_fake_stream())
    if function is prepare_objective:
        def matrix(dtype):
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()),
                                                 (cute.sym_int64(), 1))
        return (tensor(f), tensor(f), tensor(d), tensor(d), tensor(i), tensor(f),
                tensor(d), tensor(d), tensor(i), tensor(f), tensor(i), matrix(i),
                matrix(d), tensor(d), tensor(i), i(0), i(0), i(0), make_fake_stream())
    if function is accept_spatial:
        return (tensor(f), tensor(d), tensor(f), tensor(f), tensor(d), tensor(f),
                tensor(i), tensor(f), tensor(f), tensor(f), i(0), i(0), make_fake_stream())
    if function is decompose_modes:
        return (tensor(f), tensor(f), tensor(d), tensor(i), i(0), make_fake_stream())
    if function is prepare:
        return (tensor(f), tensor(f), tensor(i), tensor(f), tensor(f), tensor(d),
                tensor(i), tensor(d), tensor(d), tensor(f), tensor(d), tensor(d),
                i(0), i(0), i(0), make_fake_stream())
    if function is analytic_endpoint_rows:
        return (tensor(i), tensor(i), tensor(i), tensor(f), tensor(f), tensor(f),
                tensor(f), tensor(i), tensor(f), tensor(d), tensor(i), tensor(d),
                tensor(i), tensor(d), tensor(d), tensor(i), i(0), i(0), i(0),
                d(0), d(0), make_fake_stream())
    if function is endpoint_rows:
        return (tensor(i), tensor(i), tensor(i), tensor(f), tensor(f), tensor(f),
                tensor(f), tensor(i), tensor(f), tensor(d), tensor(i), tensor(d),
                tensor(d), tensor(i), i(0), i(0), i(0), d(0), d(0), make_fake_stream())
    if function is select_analytic_endpoints:
        return (tensor(i), tensor(f), tensor(f), tensor(d), tensor(i), tensor(f),
                tensor(f), tensor(i), tensor(d), tensor(i), tensor(i), tensor(i),
                tensor(i), tensor(i), tensor(i), tensor(i), tensor(i), i(0), i(0),
                i(0), i(0), d(0), d(0), make_fake_stream())
    if function is select_endpoints:
        return (tensor(i), tensor(f), tensor(f), tensor(d), tensor(i), tensor(i),
                tensor(i), tensor(i), tensor(i), tensor(i), tensor(i), tensor(i),
                i(0), i(0), i(0), i(0), d(0), d(0), make_fake_stream())
    if function is joint_rows:
        return (tensor(f), tensor(f), tensor(d), tensor(i), tensor(d), tensor(i),
                tensor(d), tensor(d), i(0), make_fake_stream())
    if function is pack_owner or function is pack_analytic_owner:
        def tensor2(dtype):
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()),
                                                 (cute.sym_int64(), 1))
        args = (tensor(i), tensor(i), tensor(i), tensor(d), tensor(d), tensor(i),
                tensor(i), tensor(i), tensor(d), tensor(d), tensor(f), tensor(f),
                tensor(d), tensor(d), tensor(d), tensor(f), tensor(f), tensor(i), tensor(f),
                tensor(i), tensor(i), tensor2(i), tensor2(d), tensor(d), i(0),
                i(0), i(0), i(0), d(0), f(0), f(0), f(0), i(0), i(0), i(0), i(0), i(0))
        return (*args, tensor(i), tensor(i), make_fake_stream()) if function is pack_analytic_owner else (*args, make_fake_stream())
    raise ValueError("unknown assembly export")


@cute.jit
def _attachment(q: cute.Tensor, frames: cute.Tensor, body: cutlass.Int32,
                offset: cutlass.Int32, axis: cutlass.Int32, point: cutlass.Boolean):
    value = cutlass.Float64(0.0)
    if body < 0:
        value = frames[offset+axis]
    else:
        if point:
            value = cutlass.Float64(q[12*body+axis])
        for k in cutlass.range_constexpr(3):
            value += cutlass.Float64(q[12*body+3+3*k+axis])*frames[offset+k]
    return value


@cute.jit
def _motion(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
            frames: cute.Tensor, body: cutlass.Int32, offset: cutlass.Int32,
            axis: cutlass.Int32, component: cutlass.Int32, point: cutlass.Boolean):
    value = cutlass.Float64(0.0)
    if body >= 0:
        if component < 3:
            if point and component == axis:
                value = cutlass.Float64(trial[12*body+axis])-cutlass.Float64(anchor[12*body+axis])
        else:
            for k in cutlass.range_constexpr(3):
                value += modes[36*body+9*(component-3)+3*axis+k]*frames[offset+k]
    return value


@cute.kernel
def _joint_rows(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
                desc: cute.Tensor, frames: cute.Tensor, status: cute.Tensor,
                values: cute.Tensor, bounds: cute.Tensor):
    # One block per joint, as in joint_rows. Shared arrays carry the first-warp
    # inverse/transverse certificate and the 14 independent mode columns.
    smem = SmemAllocator()
    matrix = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3, 3)))
    inv = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3, 3)))
    radius = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3, 3)))
    correction = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3, 3)))
    local = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    material = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    residual = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    sep = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    transverse = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3, 14)))
    valid = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    t, j = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    p, c, slide, first = desc[4*j], desc[4*j+1], desc[4*j+2], desc[4*j+3]
    pf, cf = 24*j, 24*j+12
    if t == 0:
        valid[0] = 1
    if t < 3:
        sep[t] = _attachment(anchor, frames, c, cf, t, True)-_attachment(anchor, frames, p, pf, t, True)
    if slide != 0 and t < 9:
        i, k = t//3, t%3
        matrix[i,k] = _attachment(anchor, frames, p, pf+3+3*k, i, False)
        r = cutlass.Float64(0.0)
        if p >= 0:
            for m in cutlass.range_constexpr(4):
                r += abs(modes[36*p+9*m+3*i+k])
        radius[i,k] = r
    cute.arch.sync_threads()
    if slide != 0:
        if t < 9:
            i, k = t//3, t%3
            u, v, h, l = (k+1)%3, (k+2)%3, (i+1)%3, (i+2)%3
            inv[i,k] = matrix[u,h]*matrix[v,l]-matrix[u,l]*matrix[v,h]
        cute.arch.sync_threads()
        if t == 0:
            det = matrix[0,0]*inv[0,0]+matrix[0,1]*inv[1,0]+matrix[0,2]*inv[2,0]
            if not (det > 0.0 and cute.math.isfinite(det)):
                valid[0] = 0
            else:
                residual[0] = det
        cute.arch.sync_threads()
        if valid[0] != 0:
            if t < 9:
                inv[t//3,t%3] /= residual[0]
            cute.arch.sync_threads()
            if t < 3:
                x = cutlass.Float64(0.0)
                for k in cutlass.range_constexpr(3):
                    x += inv[t,k]*sep[k]
                local[t] = x
            if t < 9:
                i, k = t//3, t%3
                g = cutlass.Float64(0.0)
                for h in cutlass.range_constexpr(3):
                    for l in cutlass.range_constexpr(3):
                        g += abs(inv[i,h])*radius[h,l]*abs(frames[pf+3+3*k+l])
                correction[i,k] = g
                matrix[i,k] = cutlass.Float64(i == k)-g
            cute.arch.sync_threads()
            if t < 3:
                a, r = cutlass.Float64(0.0), cutlass.Float64(0.0)
                for k in cutlass.range_constexpr(3):
                    a += frames[pf+3+3*k+t]*local[k]
                    r += correction[t,k]
                material[t], residual[t] = a, r
                if not r < 1.0:
                    cute.arch.atomic_or(valid.iterator, cutlass.Int32(2))
            cute.arch.sync_threads()
            if valid[0] == 1:
                if t < 9:
                    i, k = t//3, t%3
                    u, v, h, l = (k+1)%3, (k+2)%3, (i+1)%3, (i+2)%3
                    correction[i,k] = matrix[u,h]*matrix[v,l]-matrix[u,l]*matrix[v,h]
                cute.arch.sync_threads()
                if t == 0:
                    det = matrix[0,0]*correction[0,0]+matrix[0,1]*correction[1,0]+matrix[0,2]*correction[2,0]
                    if not (det > 0.0 and cute.math.isfinite(det)):
                        valid[0] = 0
                    else:
                        gain[0] = det
                cute.arch.sync_threads()
                if valid[0] == 1:
                    if t < 9:
                        correction[t//3,t%3] /= gain[0]
                    cute.arch.sync_threads()
                    if t < 3:
                        x = cutlass.Float64(0.0)
                        for k in cutlass.range_constexpr(3):
                            x += correction[t,k]*residual[k]
                        gain[t] = x
                    if t < 14:
                        for axis in cutlass.range_constexpr(3):
                            x = cutlass.Float64(0.0)
                            for k in cutlass.range_constexpr(3):
                                net = cutlass.Float64(0.0)
                                if t >= 7:
                                    net = _motion(anchor, trial, modes, frames, c, cf, k, t-7, True)
                                else:
                                    net = -_motion(anchor, trial, modes, frames, p, pf, k, t, True)
                                    if t >= 3 and p >= 0:
                                        for h in cutlass.range_constexpr(3):
                                            net -= modes[36*p+9*(t-3)+3*k+h]*material[h]
                                x += inv[axis,k]*net
                            transverse[axis,t] = x
    cute.arch.sync_threads()
    if valid[0] != 1:
        if t == 0:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
    else:
        rows = 42 if slide != 0 else 12
        for entry in cutlass.range(t, rows*14, 128):
            row, col = entry//14, entry%14
            a, rhs = cutlass.Float64(0.0), cutlass.Float64(0.0)
            if slide != 0 and row < 24:
                i, k = row//12, (row%6)//2
                sign = 1 if (row//6)%2 != 0 else -1
                other = 1 if row%2 != 0 else -1
                a = sign*transverse[i,col]+other*gain[i]*transverse[k,col]
                rhs = max(abs(local[i]), cutlass.Float64(0.0001/2**0.5))-sign*local[i]
            else:
                r = row-24 if slide != 0 else row
                axis, sign = r%3, (1 if r%6 < 3 else -1)
                point = slide == 0 and r < 6
                off = 0 if point else 3+3*(r//6 if slide != 0 else 2)
                residual_value = sep[axis] if point else (_attachment(anchor, frames, c, cf+off, axis, False)-_attachment(anchor, frames, p, pf+off, axis, False))
                if col >= 7:
                    a = sign*_motion(anchor, trial, modes, frames, c, cf+off, axis, col-7, point)
                else:
                    a = -sign*_motion(anchor, trial, modes, frames, p, pf+off, axis, col, point)
                rhs = max(abs(residual_value), cutlass.Float64((0.0001 if point else 0.01)/3**0.5))-sign*residual_value
            values[14*first+entry] = a
            if col == 0:
                bounds[first+row] = rhs


@variants(())
@cute.jit
def joint_rows(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
               desc: cute.Tensor, frames: cute.Tensor, status: cute.Tensor,
               values: cute.Tensor, bounds: cute.Tensor, joints: cutlass.Int32,
               stream: cuda.CUstream):
    _joint_rows(anchor, trial, modes, desc, frames, status, values, bounds).launch(
        grid=[joints, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _pack_owner(box: cute.Tensor, owner: cute.Tensor, joint_cols: cute.Tensor,
                joint_values: cute.Tensor, joint_bounds: cute.Tensor,
                ids: cute.Tensor, mesh_count: cute.Tensor, pairs: cute.Tensor,
                raw_values: cute.Tensor, raw_bounds: cute.Tensor,
                anchor: cute.Tensor, trial: cute.Tensor, points: cute.Tensor,
                cache: cute.Tensor, caps: cute.Tensor, xyz: cute.Tensor,
                thickness: cute.Tensor, plane_mask: cute.Tensor, plane_table: cute.Tensor, status: cute.Tensor,
                count: cute.Tensor, bases: cute.Tensor, values: cute.Tensor,
                bounds: cute.Tensor, boxes: cutlass.Int32, joints: cutlass.Int32,
                capacity: cutlass.Int32, ns: cutlass.Int32, gamma: cutlass.Float64,
                allowance: cutlass.Float32, push: cutlass.Float32, plane_height: cutlass.Float32,
                has_plane_mask: cutlass.Int32, horizontal: cutlass.Int32, plane_count: cutlass.Int32,
                plane_stride: cutlass.Int32, plane_rows: cutlass.Int32):
    row = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    mesh_rows = min(mesh_count[0], capacity)
    rows = boxes+joints+mesh_rows+plane_rows
    if row == 0:
        count[0] = rows if status[2] == 0 else 0
    if row < rows and status[2] == 0:
        coeff = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Float64)
        plane_row = row >= boxes+joints+mesh_rows
        first, second = cutlass.Int32(0), cutlass.Int32(0)
        bound = cutlass.Float64(0.0)
        finite = cutlass.Boolean(True)
        if row < boxes:
            vertex, signed_axis = box[2*row], box[2*row+1]
            axis = abs(signed_axis)-1
            sign = -1 if signed_axis < 0 else 1
            b = owner[vertex]
            first = 3*ns+7*b
            second = first
            chord = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
            for k in cutlass.range_constexpr(3):
                index = 12*b+3+3*k+axis
                chord += points[3*(vertex-ns)+k]*(cutlass.Float64(trial[index])-cutlass.Float64(anchor[index]))
            finite = cute.math.isfinite(chord)
            bound = max(cutlass.Float64(0.0), sign*chord)
            if horizontal != 0 and axis == 2 and sign < 0 and (has_plane_mask == 0 or plane_mask[vertex] != 0):
                gap = xyz[3*vertex+2]-thickness[vertex]
                if plane_height != 0.0:
                    gap -= plane_height
                finite = finite and cute.math.isfinite(gap) and cute.math.isfinite(allowance) and cute.math.isfinite(push)
                if gap < -allowance:
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                budget = cutlass.Float32(gamma)*max(cutlass.Float32(0.0), gap-allowance)
                floor = max(cutlass.Float32(0.0), cute.math.add(budget, -push, rounding=cute.math.RoundingMode.DOWN))
                finite = finite and cute.math.isfinite(gamma) and cute.math.isfinite(budget) and cute.math.isfinite(floor)
                bound = min(bound, cutlass.Float64(floor))
            for k in cutlass.range_constexpr(14):
                v = cutlass.Float64(0.0)
                if k < 3 and k == axis:
                    v = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
                elif k >= 3 and k < 7:
                    v = cache[12*(vertex-ns)+4*axis+k-3]
                coeff[k] = sign*v
        elif row < boxes+joints:
            j = row-boxes
            first, second = joint_cols[14*j], joint_cols[14*j+7]
            bound = joint_bounds[j]
            for k in cutlass.range_constexpr(14):
                source = k if first <= second else (k+7 if k < 7 else k-7)
                coeff[k] = joint_values[14*j+source]
        elif row < boxes+joints+mesh_rows:
            j = row-boxes-joints
            source = ids[j]
            pair, h = source//4, source%4
            edge = pairs[5*pair] != 0
            left = pairs[5*pair+1+(h//2 if edge else 0)]
            right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
            first = 3*left if left < ns else 3*ns+7*owner[left]
            second = 3*right if right < ns else 3*ns+7*owner[right]
            bound = raw_bounds[j]
            for k in cutlass.range_constexpr(14):
                source_slot = k if first <= second else (k+7 if k < 7 else k-7)
                coeff[k] = raw_values[14*j+source_slot]
        else:
            local = row-boxes-joints-mesh_rows
            vertex, plane = ns+local//plane_count, local%plane_count
            body = owner[vertex]
            first, second = 3*ns+7*body, 3*ns+7*body
            enabled = has_plane_mask == 0 or plane_mask[vertex] != 0
            for k in cutlass.range_constexpr(14):
                coeff[k] = cutlass.Float64(0.0)
            if enabled:
                gap = cute.math.add(-plane_table[plane_stride*plane+7], -thickness[vertex], rounding=cute.math.RoundingMode.DOWN)
                for axis in cutlass.range_constexpr(3):
                    normal = plane_table[plane_stride*plane+axis]
                    gap = cute.math.fma(normal, xyz[3*vertex+axis], gap, rounding=cute.math.RoundingMode.DOWN)
                    finite = finite and cute.math.isfinite(normal) and cute.math.isfinite(xyz[3*vertex+axis])
                    coeff[axis] = cute.math.mul(-cutlass.Float64(normal),
                        cutlass.Float64(trial[12*body+axis])-cutlass.Float64(anchor[12*body+axis]),
                        rounding=cute.math.RoundingMode.UP)
                    for mode in cutlass.range_constexpr(4):
                        coeff[3+mode] = cute.math.fma(-cutlass.Float64(normal), cache[12*(vertex-ns)+4*axis+mode],
                                                     coeff[3+mode], rounding=cute.math.RoundingMode.UP)
                finite = finite and cute.math.isfinite(gap) and cute.math.isfinite(allowance) and cute.math.isfinite(push)
                if gap < -allowance:
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                margin = max(cutlass.Float32(0.0), cute.math.add(gap, -allowance, rounding=cute.math.RoundingMode.DOWN))
                budget = cute.math.mul(cutlass.Float32(gamma), margin, rounding=cute.math.RoundingMode.DOWN)
                bound = cutlass.Float64(max(cutlass.Float32(0.0), cute.math.add(budget, -push, rounding=cute.math.RoundingMode.DOWN)))
                finite = finite and cute.math.isfinite(gamma) and cute.math.isfinite(budget) and cute.math.isfinite(bound)
        low, high = min(first, second), max(first, second)
        bases[row,0], bases[row,1] = low, high
        if first == second and row >= boxes:
            for k in cutlass.range_constexpr(7):
                coeff[k] += coeff[k+7]
                coeff[k+7] = 0.0
        finite = finite and cute.math.isfinite(bound)
        top, mag, scale = cutlass.Float64(0.0), cutlass.Float64(0.0), abs(bound)
        for k in cutlass.range_constexpr(14):
            v = coeff[k]
            finite = finite and cute.math.isfinite(v)
            if v != 0.0:
                cap = caps[(low if k < 7 else high)+k%7]
                finite = finite and cute.math.isfinite(cap)
                if plane_row:
                    v = cute.math.mul(v, cap, rounding=cute.math.RoundingMode.UP)
                else:
                    v *= cap
            finite = finite and cute.math.isfinite(v)
            coeff[k] = v
            top += max(cutlass.Float64(0.0), v)
            mag += abs(v)
            scale = max(scale, abs(v))
        finite = finite and cute.math.isfinite(top) and cute.math.isfinite(mag) and cute.math.isfinite(scale)
        if not finite:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        retain = top+cutlass.Float64(64.0*2**-52)*(mag+abs(bound)) > bound
        if scale == 0.0:
            scale = cutlass.Float64(1.0)
        reciprocal = cutlass.Float64(1.0)/scale
        for k in cutlass.range_constexpr(14):
            v = coeff[k] if retain else cutlass.Float64(0.0)
            if plane_row:
                values[k,row] = cute.math.div(v, scale, rounding=cute.math.RoundingMode.UP)
            else:
                values[k,row] = v*reciprocal if cute.math.isfinite(reciprocal) else v/scale
        if plane_row:
            bounds[row] = cute.math.div(bound if retain else cutlass.Float64(0.0), scale, rounding=cute.math.RoundingMode.DOWN)
        else:
            bounds[row] = (bound if retain else cutlass.Float64(0.0))/scale


@cute.kernel
def _pack_analytic_owner(box: cute.Tensor, owner: cute.Tensor, joint_cols: cute.Tensor,
                joint_values: cute.Tensor, joint_bounds: cute.Tensor,
                ids: cute.Tensor, mesh_count: cute.Tensor, pairs: cute.Tensor,
                raw_values: cute.Tensor, raw_bounds: cute.Tensor,
                anchor: cute.Tensor, trial: cute.Tensor, points: cute.Tensor,
                cache: cute.Tensor, caps: cute.Tensor, xyz: cute.Tensor,
                thickness: cute.Tensor, plane_mask: cute.Tensor, plane_table: cute.Tensor, status: cute.Tensor,
                count: cute.Tensor, bases: cute.Tensor, values: cute.Tensor,
                bounds: cute.Tensor, boxes: cutlass.Int32, joints: cutlass.Int32,
                capacity: cutlass.Int32, ns: cutlass.Int32, gamma: cutlass.Float64,
                allowance: cutlass.Float32, push: cutlass.Float32, plane_height: cutlass.Float32,
                has_plane_mask: cutlass.Int32, horizontal: cutlass.Int32, plane_count: cutlass.Int32,
                plane_stride: cutlass.Int32, plane_rows: cutlass.Int32, shape_ids: cute.Tensor, vertex_tags: cute.Tensor):
    row = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    mesh_rows = min(mesh_count[0], capacity)
    rows = boxes+joints+mesh_rows+plane_rows
    if row == 0:
        count[0] = rows if status[2] == 0 else 0
    if row < rows and status[2] == 0:
        coeff = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Float64)
        plane_row = row >= boxes+joints+mesh_rows
        conservative = plane_row
        first, second = cutlass.Int32(0), cutlass.Int32(0)
        bound = cutlass.Float64(0.0)
        finite = cutlass.Boolean(True)
        if row < boxes:
            vertex, signed_axis = box[2*row], box[2*row+1]
            axis = abs(signed_axis)-1
            sign = -1 if signed_axis < 0 else 1
            b = owner[vertex]
            first = 3*ns+7*b
            second = first
            chord = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
            for k in cutlass.range_constexpr(3):
                index = 12*b+3+3*k+axis
                chord += points[3*(vertex-ns)+k]*(cutlass.Float64(trial[index])-cutlass.Float64(anchor[index]))
            finite = cute.math.isfinite(chord)
            bound = max(cutlass.Float64(0.0), sign*chord)
            tagged = cutlass.Boolean(False)
            if vertex < 0 or vertex >= cute.size(vertex_tags, mode=[0])//2:
                finite = cutlass.Boolean(False)
            else:
                tagged = vertex_tags[2*vertex] > 0
            if horizontal != 0 and axis == 2 and sign < 0 and not tagged and (has_plane_mask == 0 or plane_mask[vertex] != 0):
                gap = xyz[3*vertex+2]-thickness[vertex]
                if plane_height != 0.0:
                    gap -= plane_height
                finite = finite and cute.math.isfinite(gap) and cute.math.isfinite(allowance) and cute.math.isfinite(push)
                if gap < -allowance:
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                budget = cutlass.Float32(gamma)*max(cutlass.Float32(0.0), gap-allowance)
                floor = max(cutlass.Float32(0.0), cute.math.add(budget, -push, rounding=cute.math.RoundingMode.DOWN))
                finite = finite and cute.math.isfinite(gamma) and cute.math.isfinite(budget) and cute.math.isfinite(floor)
                bound = min(bound, cutlass.Float64(floor))
            for k in cutlass.range_constexpr(14):
                v = cutlass.Float64(0.0)
                if k < 3 and k == axis:
                    v = cutlass.Float64(trial[12*b+axis])-cutlass.Float64(anchor[12*b+axis])
                elif k >= 3 and k < 7:
                    v = cache[12*(vertex-ns)+4*axis+k-3]
                coeff[k] = sign*v
        elif row < boxes+joints:
            j = row-boxes
            first, second = joint_cols[14*j], joint_cols[14*j+7]
            bound = joint_bounds[j]
            for k in cutlass.range_constexpr(14):
                source = k if first <= second else (k+7 if k < 7 else k-7)
                coeff[k] = joint_values[14*j+source]
        elif row < boxes+joints+mesh_rows:
            j = row-boxes-joints
            source = ids[j]
            pair, h = source//4, source%4
            valid_shape = pair >= 0 and 2*pair+1 < cute.size(shape_ids, mode=[0])
            finite = finite and valid_shape
            if valid_shape:
                finite = finite and shape_ids[2*pair] >= -1 and shape_ids[2*pair+1] >= -1
                conservative = shape_ids[2*pair] >= 0 or shape_ids[2*pair+1] >= 0
            edge = pairs[5*pair] != 0
            left = pairs[5*pair+1+(h//2 if edge else 0)]
            right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
            first = 3*left if left < ns else 3*ns+7*owner[left]
            second = 3*right if right < ns else 3*ns+7*owner[right]
            bound = raw_bounds[j]
            for k in cutlass.range_constexpr(14):
                source_slot = k if first <= second else (k+7 if k < 7 else k-7)
                coeff[k] = raw_values[14*j+source_slot]
        else:
            local = row-boxes-joints-mesh_rows
            vertex, plane = ns+local//plane_count, local%plane_count
            body = owner[vertex]
            first, second = 3*ns+7*body, 3*ns+7*body
            enabled = has_plane_mask == 0 or plane_mask[vertex] != 0
            if vertex < 0 or vertex >= cute.size(vertex_tags, mode=[0])//2:
                finite = cutlass.Boolean(False)
                enabled = cutlass.Boolean(False)
            elif vertex_tags[2*vertex] > 0:
                enabled = cutlass.Boolean(False)
            for k in cutlass.range_constexpr(14):
                coeff[k] = cutlass.Float64(0.0)
            if enabled:
                gap = cute.math.add(-plane_table[plane_stride*plane+7], -thickness[vertex], rounding=cute.math.RoundingMode.DOWN)
                for axis in cutlass.range_constexpr(3):
                    normal = plane_table[plane_stride*plane+axis]
                    gap = cute.math.fma(normal, xyz[3*vertex+axis], gap, rounding=cute.math.RoundingMode.DOWN)
                    finite = finite and cute.math.isfinite(normal) and cute.math.isfinite(xyz[3*vertex+axis])
                    coeff[axis] = cute.math.mul(-cutlass.Float64(normal),
                        cutlass.Float64(trial[12*body+axis])-cutlass.Float64(anchor[12*body+axis]),
                        rounding=cute.math.RoundingMode.UP)
                    for mode in cutlass.range_constexpr(4):
                        coeff[3+mode] = cute.math.fma(-cutlass.Float64(normal), cache[12*(vertex-ns)+4*axis+mode],
                                                     coeff[3+mode], rounding=cute.math.RoundingMode.UP)
                finite = finite and cute.math.isfinite(gap) and cute.math.isfinite(allowance) and cute.math.isfinite(push)
                if gap < -allowance:
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                margin = max(cutlass.Float32(0.0), cute.math.add(gap, -allowance, rounding=cute.math.RoundingMode.DOWN))
                budget = cute.math.mul(cutlass.Float32(gamma), margin, rounding=cute.math.RoundingMode.DOWN)
                bound = cutlass.Float64(max(cutlass.Float32(0.0), cute.math.add(budget, -push, rounding=cute.math.RoundingMode.DOWN)))
                finite = finite and cute.math.isfinite(gamma) and cute.math.isfinite(budget) and cute.math.isfinite(bound)
        low, high = min(first, second), max(first, second)
        bases[row,0], bases[row,1] = low, high
        if first == second and row >= boxes:
            for k in cutlass.range_constexpr(7):
                if conservative:
                    coeff[k] = cute.math.add(coeff[k], coeff[k+7], rounding=cute.math.RoundingMode.UP)
                else:
                    coeff[k] += coeff[k+7]
                coeff[k+7] = 0.0
        finite = finite and cute.math.isfinite(bound)
        top, mag, scale = cutlass.Float64(0.0), cutlass.Float64(0.0), abs(bound)
        for k in cutlass.range_constexpr(14):
            v = coeff[k]
            finite = finite and cute.math.isfinite(v)
            if v != 0.0:
                cap = caps[(low if k < 7 else high)+k%7]
                finite = finite and cute.math.isfinite(cap) and (not conservative or cap >= 0.0)
                if conservative:
                    v = cute.math.mul(v, cap, rounding=cute.math.RoundingMode.UP)
                else:
                    v *= cap
            finite = finite and cute.math.isfinite(v)
            coeff[k] = v
            if conservative:
                top = cute.math.add(top, max(cutlass.Float64(0.0), v), rounding=cute.math.RoundingMode.UP)
                mag = cute.math.add(mag, abs(v), rounding=cute.math.RoundingMode.UP)
            else:
                top += max(cutlass.Float64(0.0), v)
                mag += abs(v)
            scale = max(scale, abs(v))
        finite = finite and cute.math.isfinite(top) and cute.math.isfinite(mag) and cute.math.isfinite(scale)
        if not finite:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        retain = top+cutlass.Float64(64.0*2**-52)*(mag+abs(bound)) > bound
        if scale == 0.0:
            scale = cutlass.Float64(1.0)
        reciprocal = cutlass.Float64(1.0)/scale
        for k in cutlass.range_constexpr(14):
            v = coeff[k] if retain else cutlass.Float64(0.0)
            if conservative:
                values[k,row] = cute.math.div(v, scale, rounding=cute.math.RoundingMode.UP)
            else:
                values[k,row] = v*reciprocal if cute.math.isfinite(reciprocal) else v/scale
        if conservative:
            bounds[row] = cute.math.div(bound if retain else cutlass.Float64(0.0), scale, rounding=cute.math.RoundingMode.DOWN)
        else:
            bounds[row] = (bound if retain else cutlass.Float64(0.0))/scale


@cute.kernel
def _clear_failed_packed_count(count: cute.Tensor, status: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0 and status[2] != 0:
        count[0] = 0


@variants(())
@cute.jit
def pack_owner(box: cute.Tensor, owner: cute.Tensor, joint_cols: cute.Tensor,
               joint_values: cute.Tensor, joint_bounds: cute.Tensor,
               ids: cute.Tensor, mesh_count: cute.Tensor, pairs: cute.Tensor,
               raw_values: cute.Tensor, raw_bounds: cute.Tensor,
               anchor: cute.Tensor, trial: cute.Tensor, points: cute.Tensor,
               cache: cute.Tensor, caps: cute.Tensor, xyz: cute.Tensor,
               thickness: cute.Tensor, plane_mask: cute.Tensor, plane_table: cute.Tensor, status: cute.Tensor,
               count: cute.Tensor, bases: cute.Tensor, values: cute.Tensor,
               bounds: cute.Tensor, boxes: cutlass.Int32, joints: cutlass.Int32,
               capacity: cutlass.Int32, ns: cutlass.Int32, gamma: cutlass.Float64,
               allowance: cutlass.Float32, push: cutlass.Float32, plane_height: cutlass.Float32,
               has_plane_mask: cutlass.Int32, horizontal: cutlass.Int32, plane_count: cutlass.Int32,
               plane_stride: cutlass.Int32, plane_rows: cutlass.Int32, stream: cuda.CUstream):
    _pack_owner(box, owner, joint_cols, joint_values, joint_bounds, ids, mesh_count,
                pairs, raw_values, raw_bounds, anchor, trial, points, cache, caps,
                xyz, thickness, plane_mask, plane_table, status, count, bases, values, bounds,
                boxes, joints, capacity, ns, gamma, allowance, push, plane_height, has_plane_mask, horizontal, plane_count, plane_stride, plane_rows).launch(
                    grid=[cute.ceil_div(max(1, boxes+joints+capacity+plane_rows), 128), 1, 1],
                    block=[128, 1, 1], stream=stream)
    _clear_failed_packed_count(count, status).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@variants(())
@cute.jit
def pack_analytic_owner(box: cute.Tensor, owner: cute.Tensor, joint_cols: cute.Tensor,
               joint_values: cute.Tensor, joint_bounds: cute.Tensor,
               ids: cute.Tensor, mesh_count: cute.Tensor, pairs: cute.Tensor,
               raw_values: cute.Tensor, raw_bounds: cute.Tensor,
               anchor: cute.Tensor, trial: cute.Tensor, points: cute.Tensor,
               cache: cute.Tensor, caps: cute.Tensor, xyz: cute.Tensor,
               thickness: cute.Tensor, plane_mask: cute.Tensor, plane_table: cute.Tensor, status: cute.Tensor,
               count: cute.Tensor, bases: cute.Tensor, values: cute.Tensor,
               bounds: cute.Tensor, boxes: cutlass.Int32, joints: cutlass.Int32,
               capacity: cutlass.Int32, ns: cutlass.Int32, gamma: cutlass.Float64,
               allowance: cutlass.Float32, push: cutlass.Float32, plane_height: cutlass.Float32,
               has_plane_mask: cutlass.Int32, horizontal: cutlass.Int32, plane_count: cutlass.Int32,
               plane_stride: cutlass.Int32, plane_rows: cutlass.Int32, shape_ids: cute.Tensor, vertex_tags: cute.Tensor, stream: cuda.CUstream):
    _pack_analytic_owner(box, owner, joint_cols, joint_values, joint_bounds, ids, mesh_count,
                pairs, raw_values, raw_bounds, anchor, trial, points, cache, caps,
                xyz, thickness, plane_mask, plane_table, status, count, bases, values, bounds,
                boxes, joints, capacity, ns, gamma, allowance, push, plane_height, has_plane_mask, horizontal, plane_count, plane_stride, plane_rows, shape_ids, vertex_tags).launch(
                    grid=[cute.ceil_div(max(1, boxes+joints+capacity+plane_rows), 128), 1, 1],
                    block=[128, 1, 1], stream=stream)
    _clear_failed_packed_count(count, status).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _select_endpoints(pairs: cute.Tensor, geometry: cute.Tensor, coeff: cute.Tensor,
                      chord: cute.Tensor, live_count: cute.Tensor,
                      local_prefix: cute.Tensor, keep: cute.Tensor,
                      block_totals: cute.Tensor, status: cute.Tensor,
                      ns: cutlass.Int32, pair_capacity: cutlass.Int32,
                      stride: cutlass.Int32, gamma: cutlass.Float64,
                      rigid_margin: cutlass.Float64):
    # A 128-thread block owns 32 consecutive pairs, preserving the native
    # source order 4*pair+endpoint. Each prefix is exclusive within its block.
    smem = SmemAllocator()
    scan = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    lane = cute.arch.thread_idx()[0]
    block = cute.arch.block_idx()[0]
    source = 128*block+lane
    pair, h = source//4, source%4
    live = live_count[0]
    if source == 0 and (live < 0 or live > pair_capacity):
        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
    count = min(max(live, 0), pair_capacity)
    selected = cutlass.Int32(0)
    if pair < count and status[2] == 0:
        valid_pair = (pair < cute.size(pairs, mode=[0])//5 and
                      pair < cute.size(coeff, mode=[0])//8 and stride >= 3)
        if valid_pair:
            valid_pair = pair < cute.size(geometry, mode=[0])//stride
        if not valid_pair:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        else:
            edge = pairs[5*pair] != 0
            if edge or h < 3:
                left = pairs[5*pair+1+(h//2 if edge else 0)]
                right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
                vertices = cute.size(chord, mode=[0])//3
                if left < 0 or right < 0 or left >= vertices or right >= vertices:
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                else:
                    limit = gamma*cutlass.Float64(coeff[8*pair+h])
                    finite = cute.math.isfinite(gamma) and cute.math.isfinite(rigid_margin) and cute.math.isfinite(limit)
                    if left >= ns or right >= ns:
                        limit = max(cutlass.Float64(0.0), limit-rigid_margin)
                    top = cutlass.Float64(0.0)
                    for k in cutlass.range_constexpr(3):
                        normal = cutlass.Float64(geometry[stride*pair+k])
                        finite = (finite and cute.math.isfinite(normal)
                                  and cute.math.isfinite(chord[3*left+k])
                                  and cute.math.isfinite(chord[3*right+k]))
                        a = cute.math.mul(-normal, chord[3*left+k], rounding=cute.math.RoundingMode.UP)
                        b = cute.math.mul(normal, chord[3*right+k], rounding=cute.math.RoundingMode.UP)
                        positive = cute.math.add(max(cutlass.Float64(0.0), a),
                                                 max(cutlass.Float64(0.0), b),
                                                 rounding=cute.math.RoundingMode.UP)
                        top = cute.math.add(top, positive, rounding=cute.math.RoundingMode.UP)
                    if not finite or not cute.math.isfinite(limit) or not cute.math.isfinite(top):
                        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                    else:
                        selected = cutlass.Int32(top > limit-cutlass.Float64(1.e-14))
    scan[lane] = selected
    cute.arch.sync_threads()
    for shift in cutlass.range_constexpr(7):
        distance = 1 << shift
        prior = cutlass.Int32(0)
        if lane >= distance:
            prior = scan[lane-distance]
        cute.arch.sync_threads()
        scan[lane] = scan[lane]+prior
        cute.arch.sync_threads()
    if source < 4*pair_capacity:
        local_prefix[source] = scan[lane]-selected
        keep[source] = selected
    if lane == 127:
        block_totals[block] = scan[lane]


@cute.kernel
def _select_analytic_endpoints(pairs: cute.Tensor, geometry: cute.Tensor, coeff: cute.Tensor,
                      chord: cute.Tensor, owner: cute.Tensor, anchor: cute.Tensor,
                      trial: cute.Tensor, shape_ids: cute.Tensor, shape_upper: cute.Tensor,
                      live_count: cute.Tensor,
                      local_prefix: cute.Tensor, keep: cute.Tensor,
                      block_totals: cute.Tensor, status: cute.Tensor,
                      ns: cutlass.Int32, pair_capacity: cutlass.Int32,
                      stride: cutlass.Int32, gamma: cutlass.Float64,
                      rigid_margin: cutlass.Float64):
    # A 128-thread block owns 32 consecutive pairs, preserving the native
    # source order 4*pair+endpoint. Each prefix is exclusive within its block.
    smem = SmemAllocator()
    scan = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    lane = cute.arch.thread_idx()[0]
    block = cute.arch.block_idx()[0]
    source = 128*block+lane
    pair, h = source//4, source%4
    live = live_count[0]
    if source == 0 and (live < 0 or live > pair_capacity):
        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
    count = min(max(live, 0), pair_capacity)
    selected = cutlass.Int32(0)
    if pair < count and status[2] == 0:
        valid_pair = (pair < cute.size(pairs, mode=[0])//5 and
                      pair < cute.size(coeff, mode=[0])//8 and stride >= 3)
        if valid_pair:
            valid_pair = pair < cute.size(geometry, mode=[0])//stride
        if not valid_pair:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        else:
            edge = pairs[5*pair] != 0
            if edge or h < 3:
                left = pairs[5*pair+1+(h//2 if edge else 0)]
                right = pairs[5*pair+1+(2+h%2 if edge else h+1)]
                vertices = cute.size(chord, mode=[0])//3
                if (left < 0 or right < 0 or left >= vertices or right >= vertices
                        or 2*pair+1 >= cute.size(shape_ids, mode=[0])
                        or 8*pair+7 >= cute.size(shape_upper, mode=[0])):
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                else:
                    limit = gamma*cutlass.Float64(coeff[8*pair+h])
                    finite = cute.math.isfinite(gamma) and cute.math.isfinite(rigid_margin) and cute.math.isfinite(limit)
                    if left >= ns or right >= ns:
                        limit = max(cutlass.Float64(0.0), limit-rigid_margin)
                    top = cutlass.Float64(0.0)
                    if shape_ids[2*pair] < 0 and shape_ids[2*pair+1] < 0:
                        for k in cutlass.range_constexpr(3):
                            normal = cutlass.Float64(geometry[stride*pair+k])
                            finite = (finite and shape_ids[2*pair] == -1 and shape_ids[2*pair+1] == -1
                                      and cute.math.isfinite(normal) and cute.math.isfinite(chord[3*left+k])
                                      and cute.math.isfinite(chord[3*right+k]))
                            a = cute.math.mul(-normal, chord[3*left+k], rounding=cute.math.RoundingMode.UP)
                            b = cute.math.mul(normal, chord[3*right+k], rounding=cute.math.RoundingMode.UP)
                            positive = cute.math.add(max(cutlass.Float64(0.0), a),
                                                     max(cutlass.Float64(0.0), b),
                                                     rounding=cute.math.RoundingMode.UP)
                            top = cute.math.add(top, positive, rounding=cute.math.RoundingMode.UP)
                    else:
                        for side in cutlass.range_constexpr(2):
                            vertex = left if side == 0 else right
                            shape = shape_ids[2*pair+side]
                            finite = finite and shape >= -1
                            body = cutlass.Int32(-1)
                            if shape >= 0:
                                finite = finite and vertex < cute.size(owner, mode=[0])
                                if vertex < cute.size(owner, mode=[0]):
                                    body = owner[vertex]
                                finite = (finite and body >= 0 and body < cute.size(anchor, mode=[0])//12
                                          and body < cute.size(trial, mode=[0])//12)
                            for k in cutlass.range_constexpr(3):
                                normal = cutlass.Float64(geometry[stride*pair+k])
                                sign_normal = -normal if side == 0 else normal
                                motion = chord[3*vertex+k]
                                if shape >= 0 and body >= 0 and body < cute.size(anchor, mode=[0])//12 and body < cute.size(trial, mode=[0])//12:
                                    motion = cutlass.Float64(trial[12*body+k])-cutlass.Float64(anchor[12*body+k])
                                finite = finite and cute.math.isfinite(normal) and cute.math.isfinite(motion)
                                term = cute.math.mul(sign_normal, motion, rounding=cute.math.RoundingMode.UP)
                                top = cute.math.add(top, max(cutlass.Float64(0.0), term), rounding=cute.math.RoundingMode.UP)
                            if shape >= 0:
                                for mode in cutlass.range_constexpr(4):
                                    bound = shape_upper[8*pair+4*side+mode]
                                    finite = finite and cute.math.isfinite(bound)
                                    top = cute.math.add(top, max(cutlass.Float64(0.0), bound), rounding=cute.math.RoundingMode.UP)
                    if not finite or not cute.math.isfinite(limit) or not cute.math.isfinite(top):
                        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                    else:
                        selected = cutlass.Int32(top > limit-cutlass.Float64(1.e-14))
    scan[lane] = selected
    cute.arch.sync_threads()
    for shift in cutlass.range_constexpr(7):
        distance = 1 << shift
        prior = cutlass.Int32(0)
        if lane >= distance:
            prior = scan[lane-distance]
        cute.arch.sync_threads()
        scan[lane] = scan[lane]+prior
        cute.arch.sync_threads()
    if source < 4*pair_capacity:
        local_prefix[source] = scan[lane]-selected
        keep[source] = selected
    if lane == 127:
        block_totals[block] = scan[lane]


@cute.kernel
def _scan_endpoint_blocks(block_totals: cute.Tensor, block_offsets: cute.Tensor,
                          selected_count: cute.Tensor, status: cute.Tensor,
                          blocks: cutlass.Int32, id_capacity: cutlass.Int32):
    # Scan an arbitrary number of 128-block segments in native source order.
    smem = SmemAllocator()
    scan = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    carry = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    lane = cute.arch.thread_idx()[0]
    if lane == 0:
        carry[0] = 0
    cute.arch.sync_threads()
    for base in cutlass.range(0, blocks, 128):
        index = base+lane
        value = block_totals[index] if index < blocks else cutlass.Int32(0)
        scan[lane] = value
        cute.arch.sync_threads()
        for shift in cutlass.range_constexpr(7):
            distance = 1 << shift
            prior = cutlass.Int32(0)
            if lane >= distance:
                prior = scan[lane-distance]
            cute.arch.sync_threads()
            scan[lane] = scan[lane]+prior
            cute.arch.sync_threads()
        if index < blocks:
            block_offsets[index] = carry[0]+scan[lane]-value
        cute.arch.sync_threads()
        if lane == 0:
            carry[0] += scan[127]
        cute.arch.sync_threads()
    if lane == 0:
        selected_count[0] = carry[0]
        if carry[0] > id_capacity:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@cute.kernel
def _scatter_endpoints(keep: cute.Tensor, local_prefix: cute.Tensor,
                       block_offsets: cute.Tensor, ids: cute.Tensor,
                       pair_capacity: cutlass.Int32, id_capacity: cutlass.Int32):
    block, lane = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    source = 128*block+lane
    if source < 4*pair_capacity and keep[source] != 0:
        dest = block_offsets[block]+local_prefix[source]
        if dest < id_capacity:
            ids[dest] = source


@variants(())
@cute.jit
def select_endpoints(pairs: cute.Tensor, geometry: cute.Tensor, coeff: cute.Tensor,
                     chord: cute.Tensor, live_count: cute.Tensor,
                     local_prefix: cute.Tensor, keep: cute.Tensor,
                     block_totals: cute.Tensor, block_offsets: cute.Tensor,
                     ids: cute.Tensor, selected_count: cute.Tensor, status: cute.Tensor,
                     ns: cutlass.Int32, pair_capacity: cutlass.Int32,
                     id_capacity: cutlass.Int32, stride: cutlass.Int32,
                     gamma: cutlass.Float64, rigid_margin: cutlass.Float64,
                     stream: cuda.CUstream):
    blocks = max(1, cute.ceil_div(4*pair_capacity, 128))
    _select_endpoints(pairs, geometry, coeff, chord, live_count, local_prefix, keep,
                      block_totals, status, ns, pair_capacity, stride, gamma,
                      rigid_margin).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_endpoint_blocks(block_totals, block_offsets, selected_count, status,
                          blocks, id_capacity).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)
    _scatter_endpoints(keep, local_prefix, block_offsets, ids, pair_capacity,
                       id_capacity).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def select_analytic_endpoints(pairs: cute.Tensor, geometry: cute.Tensor, coeff: cute.Tensor,
                              chord: cute.Tensor, owner: cute.Tensor, anchor: cute.Tensor,
                              trial: cute.Tensor, shape_ids: cute.Tensor, shape_upper: cute.Tensor,
                              live_count: cute.Tensor, local_prefix: cute.Tensor, keep: cute.Tensor,
                              block_totals: cute.Tensor, block_offsets: cute.Tensor, ids: cute.Tensor,
                              selected_count: cute.Tensor, status: cute.Tensor,
                              ns: cutlass.Int32, pair_capacity: cutlass.Int32, id_capacity: cutlass.Int32,
                              stride: cutlass.Int32, gamma: cutlass.Float64, rigid_margin: cutlass.Float64,
                              stream: cuda.CUstream):
    """Select all VT/EE endpoint rows using full-shape mode support for analytic ends."""
    blocks = max(1, cute.ceil_div(4*pair_capacity, 128))
    _select_analytic_endpoints(pairs, geometry, coeff, chord, owner, anchor, trial,
        shape_ids, shape_upper, live_count, local_prefix, keep, block_totals, status,
        ns, pair_capacity, stride, gamma, rigid_margin).launch(
            grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_endpoint_blocks(block_totals, block_offsets, selected_count, status,
                          blocks, id_capacity).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)
    _scatter_endpoints(keep, local_prefix, block_offsets, ids, pair_capacity,
                       id_capacity).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.jit
def _shuffle_f64(value: cutlass.Float64, lane: cutlass.Int32):
    """Shuffle both words of one FP64 value within the current warp."""
    bits = value.bitcast(cutlass.Uint64)
    low = cute.arch.shuffle_sync(cutlass.Uint32(bits & cutlass.Uint64(0xffffffff)), lane)
    high = cute.arch.shuffle_sync(cutlass.Uint32(bits >> cutlass.Uint64(32)), lane)
    return ((cutlass.Uint64(high) << cutlass.Uint64(32)) | cutlass.Uint64(low)).bitcast(cutlass.Float64)


@cute.kernel
def _decompose_modes(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
                     status: cute.Tensor, bodies: cutlass.Int32):
    # One complete warp per body, with the first nine lanes representing
    # world-row/material-column entries, exactly as decompose_body in CUDA.
    thread = cute.arch.thread_idx()[0]
    lane = thread % 32
    body = (cute.arch.block_idx()[0]*128+thread)//32
    if body < bodies:
        i, j = (lane%9)//3, lane%3
        index = 12*body+3+3*j+i
        mid = cutlass.Float64(0.5)*cutlass.Float64(anchor[index])+cutlass.Float64(0.5)*cutlass.Float64(trial[index])
        delta = cutlass.Float64(trial[index])-cutlass.Float64(anchor[index])
        if lane < 9 and (not cute.math.isfinite(mid) or not cute.math.isfinite(delta)):
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        u, v, k, l = (i+1)%3, (i+2)%3, (j+1)%3, (j+2)%3
        cof = (_shuffle_f64(mid, 3*u+k)*_shuffle_f64(mid, 3*v+l)
               -_shuffle_f64(mid, 3*u+l)*_shuffle_f64(mid, 3*v+k))
        det = cutlass.Float64(0.0)
        for h in cutlass.range_constexpr(3):
            det += _shuffle_f64(mid, h)*_shuffle_f64(cof, h)
        if not (det > cutlass.Float64(1.e-12) and cute.math.isfinite(det)):
            if lane == 0:
                cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        else:
            grad = cutlass.Float64(0.0)
            for h in cutlass.range_constexpr(3):
                grad += _shuffle_f64(delta, 3*i+h)*_shuffle_f64(cof, 3*j+h)/det
            residual = delta
            for axis in cutlass.range_constexpr(3):
                u, v = (axis+1)%3, (axis+2)%3
                spin = cutlass.Float64(0.5)*(_shuffle_f64(grad, 3*v+u)-_shuffle_f64(grad, 3*u+v))
                mv = _shuffle_f64(mid, 3*v+j)
                mu = _shuffle_f64(mid, 3*u+j)
                entry = spin*(-mv if i == u else (mu if i == v else cutlass.Float64(0.0)))
                if lane < 9:
                    if not cute.math.isfinite(entry):
                        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                    modes[36*body+9*axis+lane] = entry
                residual -= entry
            if lane < 9:
                if not cute.math.isfinite(residual):
                    cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                modes[36*body+27+lane] = residual


@variants(())
@cute.jit
def decompose_modes(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
                    status: cute.Tensor, bodies: cutlass.Int32, stream: cuda.CUstream):
    _decompose_modes(anchor, trial, modes, status, bodies).launch(
        grid=[cute.ceil_div(max(1, bodies), 4), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _accept_spatial(unit: cute.Tensor, caps: cute.Tensor, anchor: cute.Tensor,
                    trial: cute.Tensor, modes: cute.Tensor, delta: cute.Tensor,
                    status: cute.Tensor, soft_delta: cute.Tensor,
                    factor: cute.Tensor, pose: cute.Tensor,
                    ns: cutlass.Int32, nb: cutlass.Int32):
    # Publication is gated on the shared status, as in accept_spatial_motion.
    # The caller must finish the full original-row certificate and set status
    # before launching this kernel; this kernel does not perform certification.
    i = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if status[2] == 0:
        if i < 3*ns:
            soft_delta[i] = cutlass.Float32(cutlass.Float64(delta[i])*(caps[i]*cutlass.Float64(unit[i])))
        if i < ns:
            factor[i] = cutlass.Float32(1.0)
        if i < 12*nb:
            b, k = i//12, i%12
            j = 3*ns+7*b
            d = cutlass.Float64(0.0)
            if k < 3:
                d = (caps[j+k]*cutlass.Float64(unit[j+k]))*(cutlass.Float64(trial[i])-cutlass.Float64(anchor[i]))
            else:
                for m in cutlass.range_constexpr(4):
                    d += (caps[j+3+m]*cutlass.Float64(unit[j+3+m]))*modes[36*b+9*m+3*(k%3)+(k-3)//3]
            pose[i] = cutlass.Float32(cutlass.Float64(anchor[i])+d)


@variants(())
@cute.jit
def accept_spatial(unit: cute.Tensor, caps: cute.Tensor, anchor: cute.Tensor,
                   trial: cute.Tensor, modes: cute.Tensor, delta: cute.Tensor,
                   status: cute.Tensor, soft_delta: cute.Tensor,
                   factor: cute.Tensor, pose: cute.Tensor,
                   ns: cutlass.Int32, nb: cutlass.Int32, stream: cuda.CUstream):
    """Publish only after the caller's full original-row certificate succeeds."""
    _accept_spatial(unit, caps, anchor, trial, modes, delta, status, soft_delta,
                    factor, pose, ns, nb).launch(
                        grid=[cute.ceil_div(max(1, max(3*ns, 12*nb)), 128), 1, 1],
                        block=[128, 1, 1], stream=stream)


@cute.kernel
def _displacement_bounds(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
                         rest: cute.Tensor, ranges: cute.Tensor, delta: cute.Tensor,
                         cap: cute.Tensor, upper: cute.Tensor, flip: cute.Tensor,
                         packed: cute.Tensor, status: cute.Tensor, ns: cutlass.Int32, nb: cutlass.Int32,
                         ratio_probe: cutlass.Int32):
    j = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    n = 3*ns+7*nb
    if j < n:
        extent, price = cutlass.Float64(0.0), cutlass.Float64(1.0)
        valid = cute.math.isfinite(cap[j]) and cute.math.isfinite(packed[n+9+j])
        if j < 3*ns:
            extent = abs(cutlass.Float64(delta[j]))
            valid = valid and cute.math.isfinite(extent)
        else:
            body, mode = (j-3*ns)//7, (j-3*ns)%7
            total = cutlass.Float64(0.0)
            for v in cutlass.range(ranges[body], ranges[body+1]):
                squared = cutlass.Float64(0.0)
                for k in cutlass.range_constexpr(3):
                    chord = cutlass.Float64(trial[12*body+k])-cutlass.Float64(anchor[12*body+k])
                    value = chord if mode == k else cutlass.Float64(0.0)
                    for m in cutlass.range_constexpr(4):
                        part = cutlass.Float64(0.0)
                        for h in cutlass.range_constexpr(3):
                            part += modes[36*body+9*m+3*k+h]*rest[3*v+h]
                        chord += part
                        if mode == 3+m:
                            value = part
                    squared += value*value
                    total += (cutlass.Int32(chord > 0.0)-cutlass.Int32(chord < 0.0))*value
                    valid = valid and cute.math.isfinite(chord) and cute.math.isfinite(value)
                valid = valid and cute.math.isfinite(squared) and cute.math.isfinite(total)
                extent = max(extent, cute.math.sqrt(squared))
            price = total/(cutlass.Float64(ranges[body+1]-ranges[body])*extent) if extent != 0.0 else cutlass.Float64(0.0)
        valid = valid and cute.math.isfinite(extent) and cute.math.isfinite(price)
        use_ratio = ((ratio_probe >= 1 and ratio_probe <= 3)
                     or (ratio_probe == 4 and j >= 3*ns)
                     or (ratio_probe == 5 and j < 3*ns))
        if use_ratio:
            selected = ratio_probe >= 4 or (ratio_probe & (1 if j < 3*ns else 2)) != 0
            signed_price = price*(cutlass.Float64(1000.0)*extent*cap[j]) if selected else cutlass.Float64(packed[n+9+j])
            upper[j] = cutlass.Float64(1.0)
            packed[j] = cutlass.Float32(1.0)
            flip[j] = cutlass.Int32(signed_price < 0.0)
            packed[n+9+j] = cutlass.Float32(abs(signed_price))
        else:
            bound = cutlass.Float64(1000.0)*extent*cap[j]
            if ratio_probe == 6:
                bound = cutlass.Float64(cutlass.Float32(bound))
            native_price = ((ratio_probe == 7 and j >= 3*ns)
                            or (ratio_probe == 8 and j < 3*ns) or ratio_probe == 9)
            if native_price:
                price = cutlass.Float64(packed[n+9+j])/bound if bound > 0.0 else cutlass.Float64(0.0)
            upper[j] = bound
            packed[j] = cutlass.Float32(bound)
            flip[j] = cutlass.Int32(price < 0.0)
            packed[n+9+j] = cutlass.Float32(abs(price))
        valid = (valid and cute.math.isfinite(upper[j]) and cute.math.isfinite(packed[j])
                 and cute.math.isfinite(packed[n+9+j]))
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@cute.kernel
def _displacement_rows(count: cute.Tensor, owner: cute.Tensor, values: cute.Tensor,
                       rhs: cute.Tensor, upper: cute.Tensor, flip: cute.Tensor, status: cute.Tensor):
    thread = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    for row in cutlass.range(thread, count[0], 128*128):
        shift = cutlass.Float64(0.0)
        valid = cute.math.isfinite(rhs[row])
        for k in cutlass.range_constexpr(14):
            val = values[k,row]
            valid = valid and cute.math.isfinite(val)
            if val != 0.0:
                j = owner[row,k//7]+k%7
                if flip[j] != 0 and upper[j] > 0.0:
                    shift += val
                values[k,row] = val*(cutlass.Float64(-1.0) if flip[j] != 0 else cutlass.Float64(1.0))/upper[j] if upper[j] > 0.0 else cutlass.Float64(0.0)
                valid = valid and cute.math.isfinite(upper[j]) and cute.math.isfinite(values[k,row])
        rhs[row] -= shift
        if not valid or not cute.math.isfinite(shift) or not cute.math.isfinite(rhs[row]):
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@variants(())
@cute.jit
def prepare_objective(anchor: cute.Tensor, trial: cute.Tensor, modes: cute.Tensor,
                      rest: cute.Tensor, ranges: cute.Tensor, delta: cute.Tensor,
                      cap: cute.Tensor, upper: cute.Tensor, flip: cute.Tensor,
                      packed: cute.Tensor, count: cute.Tensor, owner: cute.Tensor,
                      values: cute.Tensor, rhs: cute.Tensor, status: cute.Tensor, ns: cutlass.Int32,
                      nb: cutlass.Int32, ratio_probe: cutlass.Int32, stream: cuda.CUstream):
    """Convert packed rows/objective in-place: 0 is mm, 3 is production ratios.

    `upper` is FP64; `flip` is int32; `packed` holds FP32 bounds and costs.
    `owner[row,2]` and `values[14,row]` use the active row count as stride.
    Non-finite conversion results latch integration status and clear live rows.
    """
    _displacement_bounds(anchor, trial, modes, rest, ranges, delta, cap, upper,
                         flip, packed, status, ns, nb, ratio_probe).launch(
                             grid=[cute.ceil_div(max(1, 3*ns+7*nb), 128), 1, 1],
                             block=[128, 1, 1], stream=stream)
    _displacement_rows(count, owner, values, rhs, upper, flip, status).launch(
        grid=[128, 1, 1], block=[128, 1, 1], stream=stream)
    _clear_failed_packed_count(count, status).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _restore_mm(x: cute.Tensor, upper: cute.Tensor, flip: cute.Tensor, n: cutlass.Int32):
    j = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if j < n:
        y = cutlass.Float64(x[j])
        if flip[j] != 0:
            y = cutlass.Float64(cutlass.Float32(upper[j]))-cutlass.Float64(x[j])
        x[j] = cutlass.Float32(min(cutlass.Float64(1.0), max(cutlass.Float64(0.0), y/upper[j]))) if upper[j] > 0.0 else cutlass.Float32(0.0)


@variants(())
@cute.jit
def restore_mm(x: cute.Tensor, upper: cute.Tensor, flip: cute.Tensor,
               n: cutlass.Int32, stream: cuda.CUstream):
    _restore_mm(x, upper, flip, n).launch(
        grid=[cute.ceil_div(max(1, n), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _scalar_joint_rows(anchor: cute.Tensor, trial: cute.Tensor, desc: cute.Tensor,
                       local: cute.Tensor, scale: cute.Tensor, budget: cute.Tensor,
                       frames: cute.Tensor, body_columns: cute.Tensor,
                       raw: cute.Tensor, bounds: cute.Tensor, soft: cute.Tensor,
                       ids: cute.Tensor, rows: cute.Tensor, status: cute.Tensor,
                       columns: cutlass.Int32, stride: cutlass.Int32):
    # As in add_joints, one warp per joint, one signed constraint per lane.
    # Atomic reservation preserves the CUDA append/failure semantics; the order
    # among concurrently scheduled blocks/lanes is not deterministic.
    joint, lane = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    p, c, slide = desc[4*joint], desc[4*joint+1], desc[4*joint+2] != 0
    k, sign = lane//2, (1 if lane%2 != 0 else -1)
    if k < (11 if slide else 6):
        pf, cf = 24*joint, 24*joint+12
        axis = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float64)
        da = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float64)
        delta = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
        dp = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
        dc = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
        for dim in cutlass.range_constexpr(3):
            pa = _attachment(anchor, frames, p, pf, dim, True)
            ca = _attachment(anchor, frames, c, cf, dim, True)
            delta[dim] = ca-pa
            dp[dim] = _attachment(trial, frames, p, pf, dim, True)-pa
            dc[dim] = _attachment(trial, frames, c, cf, dim, True)-ca
            for h in cutlass.range_constexpr(3):
                av = _attachment(anchor, frames, p, pf+3+3*h, dim, False)
                axis[h,dim] = av
                da[h,dim] = _attachment(trial, frames, p, pf+3+3*h, dim, False)-av
        gp, gc, bound = cutlass.Float64(0.0), cutlass.Float64(0.0), cutlass.Float64(0.0)
        valid = cutlass.Boolean(True)
        if slide and k < 2:
            det = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
            pure = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
            mixed = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            for degree in cutlass.range_constexpr(4):
                det[degree], pure[degree] = cutlass.Float64(0.0), cutlass.Float64(0.0)
            for degree in cutlass.range_constexpr(3):
                mixed[degree] = cutlass.Float64(0.0)
            # Construct cross-product polynomial coefficients in the same
            # degree/component order as cofactors() and dot3().
            for degree in cutlass.range_constexpr(3):
                dv, dd, pv, pd, cv = (cutlass.Float64(0.0), cutlass.Float64(0.0),
                                       cutlass.Float64(0.0), cutlass.Float64(0.0), cutlass.Float64(0.0))
                for dim in cutlass.range_constexpr(3):
                    x, y = (dim+1)%3, (dim+2)%3
                    u, v = (k+1)%3, (k+2)%3
                    wd = cutlass.Float64(0.0)
                    vk = cutlass.Float64(0.0)
                    if degree == 0:
                        wd = axis[1,x]*axis[2,y]-axis[1,y]*axis[2,x]
                        vk = axis[u,x]*axis[v,y]-axis[u,y]*axis[v,x]
                    elif degree == 1:
                        wd = (da[1,x]*axis[2,y]-da[1,y]*axis[2,x])+(axis[1,x]*da[2,y]-axis[1,y]*da[2,x])
                        vk = (da[u,x]*axis[v,y]-da[u,y]*axis[v,x])+(axis[u,x]*da[v,y]-axis[u,y]*da[v,x])
                    else:
                        wd = da[1,x]*da[2,y]-da[1,y]*da[2,x]
                        vk = da[u,x]*da[v,y]-da[u,y]*da[v,x]
                    dv += wd*axis[0,dim]
                    dd += wd*da[0,dim]
                    pv += vk*delta[dim]
                    pd += vk*dp[dim]
                    cv += vk*dc[dim]
                det[degree] += dv
                det[degree+1] += dd
                pure[degree] += pv
                pure[degree+1] -= pd
                mixed[degree] = sign*cv
            if det[0]+min(cutlass.Float64(0.0), det[1])+min(cutlass.Float64(0.0), det[2])+min(cutlass.Float64(0.0), det[3]) <= 0.0:
                cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                valid = cutlass.Boolean(False)
            else:
                limit = max(cutlass.Float64(0.0001/2**0.5), abs(pure[0]/det[0]))
                for degree in cutlass.range_constexpr(4):
                    pure[degree] = sign*pure[degree]-limit*det[degree]
                gp = pure[1]+max(cutlass.Float64(0.0), pure[2])+max(cutlass.Float64(0.0), pure[3])
                gc, bound = mixed[0], max(cutlass.Float64(0.0), -pure[0])
                for degree in cutlass.range(1, 3):
                    term = max(cutlass.Float64(0.0), mixed[degree])/(degree+1)
                    gp += degree*term
                    gc += term
        else:
            point = not slide and k < 3
            frame_axis = (k-2)//3 if slide else 2
            dim = (k-2)%3 if slide else k%3
            r = delta[dim] if point else (_attachment(anchor, frames, c, cf+3+3*frame_axis, dim, False)-axis[frame_axis,dim])
            parent_motion = dp[dim] if point else da[frame_axis,dim]
            child_motion = dc[dim] if point else (_attachment(trial, frames, c, cf+3+3*frame_axis, dim, False)-_attachment(anchor, frames, c, cf+3+3*frame_axis, dim, False))
            gp, gc = -sign*parent_motion, sign*child_motion
            limit = max(cutlass.Float64((0.0001 if point else 0.01)/3**0.5), abs(r))
            bound = limit-sign*r
        pc, cc = cutlass.Int32(-1), body_columns[c]
        if p >= 0:
            pc = body_columns[p]
        if pc < 0:
            gp = cutlass.Float64(0.0)
        if cc < 0:
            gc = cutlass.Float64(0.0)
        if valid and max(gp, cutlass.Float64(0.0))+max(gc, cutlass.Float64(0.0)) > bound:
            row = cute.arch.atomic_add(rows.iterator, cutlass.Int32(1))
            if row >= stride:
                cute.arch.atomic_or(status.iterator+2, cutlass.Int32(1))
            else:
                norm = max(cutlass.Float32(1.e-30), max(abs(cutlass.Float32(gp)), abs(cutlass.Float32(gc))))
                scale[2*row] = 1.0 / norm
                scale[2*row+1] = max(cutlass.Float32(gp), 0.0) + max(cutlass.Float32(gc), 0.0)
                budget[row] = cutlass.Float32(bound) / norm
                for col in cutlass.range(columns):
                    value = gc if col == cc else (gp if col == pc else cutlass.Float64(0.0))
                    raw[col,row] = cutlass.Float32(value)
                    local[col,row] = cutlass.Float32(value) / norm
                soft[2*row], soft[2*row+1] = cutlass.Float32(0.0), cutlass.Float32(0.0)
                ids[2*row], ids[2*row+1] = 0, 0
                bounds[row] = cutlass.Float32(bound)


@variants(())
@cute.jit
def append_scalar(anchor: cute.Tensor, trial: cute.Tensor, desc: cute.Tensor,
                  local: cute.Tensor, scale: cute.Tensor, budget: cute.Tensor,
                  frames: cute.Tensor, body_columns: cute.Tensor, raw: cute.Tensor,
                  bounds: cute.Tensor, soft: cute.Tensor, ids: cute.Tensor, rows: cute.Tensor,
                  status: cute.Tensor, columns: cutlass.Int32, joints: cutlass.Int32,
                  stride: cutlass.Int32, stream: cuda.CUstream):
    """Append maximal joint bounds to the local Jacobi rows."""
    if joints > 0:
        _scalar_joint_rows(anchor, trial, desc, local, scale, budget, frames, body_columns,
                           raw, bounds, soft, ids, rows, status, columns, stride).launch(
                               grid=[joints, 1, 1], block=[32, 1, 1], stream=stream)


@cute.kernel
def _scalar_sparse(raw: cute.Tensor, soft: cute.Tensor, bound: cute.Tensor,
                   caps_cost: cute.Tensor, ids: cute.Tensor, pairs: cute.Tensor,
                   active: cute.Tensor, coeff: cute.Tensor, mixed_count: cute.Tensor,
                   active_count: cute.Tensor, live_rows: cute.Tensor, mixed_rows: cute.Tensor,
                   counts: cute.Tensor, columns_out: cute.Tensor, values: cute.Tensor,
                   bounds: cute.Tensor, caps: cute.Tensor, costs: cute.Tensor,
                   status: cute.Tensor, ns: cutlass.Int32, rigid_columns: cutlass.Int32,
                   mixed_capacity: cutlass.Int32, contact_capacity: cutlass.Int32,
                   row_capacity: cutlass.Int32, gamma: cutlass.Float32):
    i = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    mixed, contacts = mixed_count[0], active_count[0]
    n = rigid_columns+ns
    total = mixed+4*contacts
    valid = (mixed >= 0 and mixed <= mixed_capacity and contacts >= 0
             and contacts <= contact_capacity and total <= row_capacity)
    if i == 0:
        live_rows[0] = total if valid else 0
        mixed_rows[0] = mixed if valid else 0
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(1))
    if i < n:
        caps[i] = cutlass.Float64(1.0) if i < rigid_columns else cutlass.Float64(caps_cost[i-rigid_columns])
        costs[i] = cutlass.Float64(caps_cost[ns+i])
    if valid and i < total:
        size = cutlass.Int32(0)
        invalid = cutlass.Boolean(False)
        rhs = cutlass.Float64(0.0)
        if i < mixed:
            rhs = cutlass.Float64(bound[i])
            # NativeRow visits every rigid column followed by both soft slots;
            # Row::add retains only nonzero entries without merging duplicates.
            for k in cutlass.range(rigid_columns+2):
                col = cutlass.Int32(0)
                value = cutlass.Float32(0.0)
                if k < rigid_columns:
                    col, value = k, raw[k,i]
                else:
                    soft_id = ids[2*i+k-rigid_columns]
                    col = rigid_columns+soft_id
                    value = soft[2*i+k-rigid_columns]
                    if value != 0.0 and soft_id < 0:
                        invalid = cutlass.Boolean(True)
                        cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                if value != 0.0:
                    if col >= n:
                        invalid = cutlass.Boolean(True)
                    else:
                        columns_out[size,i] = col
                        values[size,i] = cutlass.Float64(value)
                        size += 1
        else:
            local = i-mixed
            h, contact = local%4, active[local//4]
            if contact < 0 or contact >= cute.size(pairs, mode=[0])//5 or contact >= cute.size(coeff, mode=[0])//8:
                invalid = cutlass.Boolean(True)
                cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
            else:
                edge = pairs[5*contact] != 0
                first = h//2 if edge else 0
                second = 2+h%2 if edge else h+1
                if (edge or h != 3) and first != second:
                    rhs = cutlass.Float64(gamma)*cutlass.Float64(coeff[8*contact+h])
                    for k in cutlass.range_constexpr(2):
                        endpoint = first if k == 0 else second
                        soft_id = pairs[5*contact+1+endpoint]
                        col = rigid_columns+soft_id
                        # Native RowScalar is float: negate before promotion to FP64.
                        value = -coeff[8*contact+4+endpoint]
                        if value != 0.0:
                            if soft_id < 0:
                                invalid = cutlass.Boolean(True)
                                cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
                            elif col >= n:
                                invalid = cutlass.Boolean(True)
                            else:
                                columns_out[size,i] = col
                                values[size,i] = cutlass.Float64(value)
                                size += 1
        if invalid:
            size, rhs = cutlass.Int32(0), cutlass.Float64(0.0)
        counts[i], bounds[i] = size, rhs


@variants(())
@cute.jit
def scalar_sparse(raw: cute.Tensor, soft: cute.Tensor, bound: cute.Tensor,
                  caps_cost: cute.Tensor, ids: cute.Tensor, pairs: cute.Tensor,
                  active: cute.Tensor, coeff: cute.Tensor, mixed_count: cute.Tensor,
                  active_count: cute.Tensor, live_rows: cute.Tensor, mixed_rows: cute.Tensor,
                  counts: cute.Tensor, columns_out: cute.Tensor, values: cute.Tensor,
                  bounds: cute.Tensor, caps: cute.Tensor, costs: cute.Tensor,
                  status: cute.Tensor, ns: cutlass.Int32, rigid_columns: cutlass.Int32,
                  mixed_capacity: cutlass.Int32, contact_capacity: cutlass.Int32,
                  row_capacity: cutlass.Int32, gamma: cutlass.Float32,
                  stream: cuda.CUstream):
    """Convert scalar NativeRow into unnormalized FP64 source rows.

    Raw is FP32 [rigid_columns,mixed_capacity] with columns already populated
    using append_scalar's body_columns map. Soft/ids contain two terms per
    mixed row. Counts is int32 [row_capacity]; columns_out and values have
    [rigid_columns+2,row_capacity] slot-major layout; bounds is FP64. Caps and
    costs use rigid columns first followed by ns soft columns. mixed rows keep
    their IDs, then every active pair contributes four rows including the empty
    fourth VT row. Nonzero out-of-range terms empty the complete row, matching
    NativeRow::load. The source scalar path treats contact vertex IDs as soft
    indices; it does not turn rigid contact vertices into rigid scalar columns.
    live_rows[0] and mixed_rows[0] are the row counts; row_capacity is explicit.
    Invalid counts/capacities set status[2] bit 1 and publish zero live rows.
    Coefficients are the original FP32 values promoted to FP64, without merging
    duplicate indices or normalizing. Input IDs must be nonnegative.
    """
    size = max(1, max(row_capacity, rigid_columns+ns))
    _scalar_sparse(raw, soft, bound, caps_cost, ids, pairs, active, coeff,
                   mixed_count, active_count, live_rows, mixed_rows, counts, columns_out,
                   values, bounds, caps, costs, status, ns, rigid_columns,
                   mixed_capacity, contact_capacity, row_capacity, gamma).launch(
                       grid=[cute.ceil_div(size, 128), 1, 1],
                       block=[128, 1, 1], stream=stream)


@cute.kernel
def _analytic_plane_inputs(plane_table: cute.Tensor, anchor: cute.Tensor, shape_ids: cute.Tensor,
                           directions: cute.Tensor, pose_modes: cute.Tensor, status: cute.Tensor,
                           shape_count: cutlass.Int32, plane_count: cutlass.Int32,
                           plane_stride: cutlass.Int32, bodies: cutlass.Int32):
    t = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    jobs = shape_count*plane_count
    if t < jobs:
        valid = (plane_stride >= 8 and t < cute.size(shape_ids, mode=[0]) and
                 t < cute.size(directions, mode=[0])//3)
        plane = t % plane_count
        if valid:
            valid = plane < cute.size(plane_table, mode=[0])//plane_stride
        if valid:
            shape_ids[t] = t//plane_count
            for k in cutlass.range_constexpr(3):
                normal = plane_table[plane_stride*plane+k]
                valid = valid and cute.math.isfinite(normal)
                directions[3*t+k] = -normal
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
    if t < 36*bodies:
        body, entry = t//36, t%36
        valid = t < cute.size(pose_modes, mode=[0]) and body < cute.size(anchor, mode=[0])//12
        if valid:
            mode, i, j = entry//9, (entry%9)//3, entry%3
            value = cutlass.Float64(0.0)
            if mode == 0:
                value = cutlass.Float64(anchor[12*body+3+3*j+i])
                valid = cute.math.isfinite(value)
            pose_modes[t] = value
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@variants(())
@cute.jit
def analytic_plane_inputs(plane_table: cute.Tensor, anchor: cute.Tensor, shape_ids: cute.Tensor,
                          directions: cute.Tensor, pose_modes: cute.Tensor, status: cute.Tensor,
                          shape_count: cutlass.Int32, plane_count: cutlass.Int32,
                          plane_stride: cutlass.Int32, bodies: cutlass.Int32, stream: cuda.CUstream):
    """Prepare shape/plane support jobs and the current affine pose modes."""
    jobs = shape_count*plane_count
    _analytic_plane_inputs(plane_table, anchor, shape_ids, directions, pose_modes, status,
                           shape_count, plane_count, plane_stride, bodies).launch(
        grid=[cute.ceil_div(max(1, max(jobs, 36*bodies)), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _analytic_plane_rows(shapes: cute.Tensor, proxies: cute.Tensor, plane_table: cute.Tensor,
                         anchor: cute.Tensor, trial: cute.Tensor, thickness: cute.Tensor,
                         mask: cute.Tensor, caps: cute.Tensor, pose_upper: cute.Tensor,
                         move_upper: cute.Tensor, status: cute.Tensor, bases: cute.Tensor,
                         values: cute.Tensor, bounds: cute.Tensor,
                         shape_count: cutlass.Int32, plane_count: cutlass.Int32,
                         plane_stride: cutlass.Int32, row_offset: cute.Tensor,
                         ns: cutlass.Int32, has_mask: cutlass.Int32, capacity: cutlass.Int32,
                         gamma: cutlass.Float64, allowance: cutlass.Float64, push: cutlass.Float64):
    job = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if job < shape_count*plane_count and status[2] == 0:
        shape, plane = job//plane_count, job%plane_count
        row64 = cutlass.Int64(row_offset[0])+cutlass.Int64(job)
        row = cutlass.Int32(row64)
        valid = cutlass.Boolean(True)
        invalid = ((shape >= cute.size(shapes, mode=[0])//4) | (shape >= cute.size(proxies, mode=[0]))
                   | (plane_stride < 8) | (row64 < 0) | (row64 >= capacity)
                   | (row64 >= cute.size(bases, mode=[0])) | (row64 >= cute.size(values, mode=[1]))
                   | (row64 >= cute.size(bounds, mode=[0])) | (cute.size(bases, mode=[1]) < 2)
                   | (cute.size(values, mode=[0]) < 14) | (job >= cute.size(pose_upper, mode=[0])//4)
                   | (job >= cute.size(move_upper, mode=[0])//4))
        if invalid:
            valid = cutlass.Boolean(False)
        if valid and plane >= cute.size(plane_table, mode=[0])//plane_stride:
            valid = cutlass.Boolean(False)
        body, proxy = cutlass.Int32(-1), cutlass.Int32(-1)
        if valid:
            body, proxy = shapes[4*shape+1], proxies[shape]
            invalid_owner = ((body < 0) | (body >= cute.size(anchor, mode=[0])//12)
                             | (body >= cute.size(trial, mode=[0])//12) | (proxy < 0)
                             | (proxy >= cute.size(thickness, mode=[0]))
                             | (3*ns+7*body+6 >= cute.size(caps, mode=[0])))
            if invalid_owner:
                valid = cutlass.Boolean(False)
            if has_mask != 0 and proxy >= cute.size(mask, mode=[0]):
                valid = cutlass.Boolean(False)
        if valid:
            base = 3*ns+7*body
            bases[row,0], bases[row,1] = base, base
            for k in cutlass.range(14):
                values[k,row] = cutlass.Float64(0.0)
            bounds[row] = cutlass.Float64(0.0)
            enabled = has_mask == 0
            if has_mask != 0:
                enabled = mask[proxy] != 0
            if enabled:
                bound = cute.math.add(-cutlass.Float64(plane_table[plane_stride*plane+7]),
                                      -cutlass.Float64(thickness[proxy]), rounding=cute.math.RoundingMode.DOWN)
                bound = cute.math.add(bound, -pose_upper[4*job], rounding=cute.math.RoundingMode.DOWN)
                coeff = cute.make_rmem_tensor(cute.make_layout((7,)), cutlass.Float64)
                if ((not cute.math.isfinite(bound)) | (not cute.math.isfinite(gamma)) | (gamma < 0.0)
                        | (not cute.math.isfinite(allowance)) | (allowance < 0.0) | (not cute.math.isfinite(push))):
                    valid = cutlass.Boolean(False)
                for k in cutlass.range(3):
                    normal = cutlass.Float64(plane_table[plane_stride*plane+k])
                    position = cutlass.Float64(anchor[12*body+k])
                    delta = cutlass.Float64(trial[12*body+k])-position
                    if (not cute.math.isfinite(normal)) | (not cute.math.isfinite(position)) | (not cute.math.isfinite(delta)):
                        valid = cutlass.Boolean(False)
                    bound = cute.math.fma(normal, position, bound, rounding=cute.math.RoundingMode.DOWN)
                    coeff[k] = cute.math.mul(-normal, delta, rounding=cute.math.RoundingMode.UP)
                if bound < -allowance:
                    valid = cutlass.Boolean(False)
                budget = cute.math.mul(gamma, max(cutlass.Float64(0.0),
                    cute.math.add(bound, -allowance, rounding=cute.math.RoundingMode.DOWN)), rounding=cute.math.RoundingMode.DOWN)
                rhs = max(cutlass.Float64(0.0), cute.math.add(budget, -push, rounding=cute.math.RoundingMode.DOWN))
                scale = abs(rhs)
                for k in cutlass.range(7):
                    if k >= 3:
                        coeff[k] = move_upper[4*job+k-3]
                    cap = caps[base+k]
                    if (not cute.math.isfinite(coeff[k])) | (not cute.math.isfinite(cap)) | (cap < 0.0):
                        valid = cutlass.Boolean(False)
                    coeff[k] = cute.math.mul(coeff[k], cap, rounding=cute.math.RoundingMode.UP)
                    if not cute.math.isfinite(coeff[k]):
                        valid = cutlass.Boolean(False)
                    scale = max(scale, abs(coeff[k]))
                if (not cute.math.isfinite(bound)) | (not cute.math.isfinite(rhs)) | (not cute.math.isfinite(scale)):
                    valid = cutlass.Boolean(False)
                if scale == 0.0:
                    scale = cutlass.Float64(1.0)
                if valid:
                    for k in cutlass.range(7):
                        values[k,row] = cute.math.div(coeff[k], scale, rounding=cute.math.RoundingMode.UP)
                    bounds[row] = cute.math.div(rhs, scale, rounding=cute.math.RoundingMode.DOWN)
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@cute.kernel
def _finish_analytic_plane_rows(live: cute.Tensor, status: cute.Tensor,
                                shape_count: cutlass.Int32, plane_count: cutlass.Int32,
                                capacity: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        start = cutlass.Int64(live[0])
        added = cutlass.Int64(shape_count)*cutlass.Int64(plane_count)
        total = start+added
        invalid = ((shape_count < 0) | (plane_count < 0) | (capacity < 0)
                   | (start < 0) | (total < start) | (total > capacity))
        if invalid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        if invalid or status[2] != 0:
            live[0] = 0
        else:
            live[0] = cutlass.Int32(total)


@variants(())
@cute.jit
def analytic_plane_rows(shapes: cute.Tensor, proxies: cute.Tensor, plane_table: cute.Tensor,
                        anchor: cute.Tensor, trial: cute.Tensor, thickness: cute.Tensor,
                        mask: cute.Tensor, caps: cute.Tensor, pose_upper: cute.Tensor,
                        move_upper: cute.Tensor, status: cute.Tensor, bases: cute.Tensor,
                        values: cute.Tensor, bounds: cute.Tensor,
                        shape_count: cutlass.Int32, plane_count: cutlass.Int32,
                        plane_stride: cutlass.Int32, row_offset: cute.Tensor,
                        ns: cutlass.Int32, has_mask: cutlass.Int32, capacity: cutlass.Int32,
                        gamma: cutlass.Float64, allowance: cutlass.Float64, push: cutlass.Float64,
                        stream: cuda.CUstream):
    """Append normalized shape/plane rows and publish the gated live count."""
    _analytic_plane_rows(shapes, proxies, plane_table, anchor, trial, thickness, mask, caps,
                         pose_upper, move_upper, status, bases, values, bounds, shape_count,
                         plane_count, plane_stride, row_offset, ns, has_mask, capacity, gamma,
                         allowance, push).launch(grid=[cute.ceil_div(max(1, shape_count*plane_count), 128), 1, 1],
                                                 block=[128, 1, 1], stream=stream)
    _finish_analytic_plane_rows(row_offset, status, shape_count, plane_count, capacity).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _analytic_support_jobs(pairs: cute.Tensor, geometry: cute.Tensor, tags: cute.Tensor,
                           live: cute.Tensor, shape_ids: cute.Tensor, directions: cute.Tensor,
                           status: cute.Tensor, capacity: cutlass.Int32, stride: cutlass.Int32):
    job = cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    pair, side = job//2, job%2
    if job < 2*capacity:
        valid = (job < cute.size(shape_ids, mode=[0]) and
                 job < cute.size(directions, mode=[0])//3)
        count = live[0]
        if job == 0 and (count < 0 or count > capacity):
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))
        if valid:
            shape_ids[job] = -1
            for k in cutlass.range_constexpr(3):
                directions[3*job+k] = cutlass.Float32(0.0)
            if pair < min(max(count, 0), capacity):
                valid = (pair < cute.size(pairs, mode=[0])//5 and stride >= 3)
                if valid:
                    valid = pair < cute.size(geometry, mode=[0])//stride
                if valid:
                    left = pairs[5*pair+1]
                    valid = left >= 0 and left < cute.size(tags, mode=[0])//2
                    if valid:
                        first_tag = tags[2*left]
                        first_shape = first_tag-1 if first_tag > 0 else cutlass.Int32(-1)
                        shape = first_shape if side == 0 else cutlass.Int32(-1)
                        if first_shape >= 0 and side == 1 and pairs[5*pair] != 0:
                            right = pairs[5*pair+3]
                            valid = right >= 0 and right < cute.size(tags, mode=[0])//2
                            if valid:
                                right_tag = tags[2*right]
                                shape = right_tag-1 if right_tag > 0 else cutlass.Int32(-1)
                                valid = shape >= 0
                        if shape >= 0 and valid:
                            shape_ids[job] = shape
                            for k in cutlass.range_constexpr(3):
                                normal = geometry[stride*pair+k]
                                valid = valid and cute.math.isfinite(normal)
                                directions[3*job+k] = -normal if side == 0 else normal
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@variants(())
@cute.jit
def analytic_support_jobs(pairs: cute.Tensor, geometry: cute.Tensor, tags: cute.Tensor,
                          live: cute.Tensor, shape_ids: cute.Tensor, directions: cute.Tensor,
                          status: cute.Tensor, capacity: cutlass.Int32, stride: cutlass.Int32,
                          stream: cuda.CUstream):
    """Prepare dense shape support jobs; -1 marks a missing analytic endpoint."""
    _analytic_support_jobs(pairs, geometry, tags, live, shape_ids, directions, status, capacity, stride).launch(
        grid=[cute.ceil_div(max(1, 2*capacity), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _analytic_mode_support(shapes: cute.Tensor, data: cute.Tensor, vertices: cute.Tensor,
                           shape_ids: cute.Tensor, directions: cute.Tensor, modes: cute.Tensor,
                           upper: cute.Tensor, status: cute.Tensor, jobs: cutlass.Int32):
    """Upper-bound direction dot each affine matrix mode on a complete shape."""
    t = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    job, mode = t // 4, t % 4
    if job < jobs:
        valid = (job < cute.size(shape_ids, mode=[0]) and
                 job < cute.size(directions, mode=[0]) // 3 and
                 job < cute.size(upper, mode=[0]) // 4)
        shape = cutlass.Int32(-1)
        kind, body = cutlass.Int32(-1), cutlass.Int32(-1)
        if valid:
            shape = shape_ids[job]
            valid = shape >= -1 and shape < cute.size(shapes, mode=[0]) // 4 and shape < cute.size(data, mode=[0]) // 15
            if shape == -1:
                upper[4*job+mode] = cutlass.Float64(0.0)
        if valid and shape >= 0:
            kind, body = shapes[4*shape], shapes[4*shape+1]
            valid = kind >= 0 and kind <= 4 and body >= 0 and body < cute.size(modes, mode=[0]) // 36
        if valid and shape >= 0:
            # q bounds the body-coordinate vector M^T n, and u bounds
            # R_shape^T q. All input floats are exactly representable in FP64.
            qlo = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            qhi = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            ulo = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            uhi = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            for j in cutlass.range_constexpr(3):
                qlo[j], qhi[j] = cutlass.Float64(0.0), cutlass.Float64(0.0)
                for i in cutlass.range_constexpr(3):
                    n = cutlass.Float64(directions[3*job+i])
                    m = modes[36*body+9*mode+3*i+j]
                    valid = valid and cute.math.isfinite(n) and cute.math.isfinite(m)
                    qlo[j] = cute.math.fma(n, m, qlo[j], rounding=cute.math.RoundingMode.DOWN)
                    qhi[j] = cute.math.fma(n, m, qhi[j], rounding=cute.math.RoundingMode.UP)
                valid = valid and cute.math.isfinite(qlo[j]) and cute.math.isfinite(qhi[j])
            center = cutlass.Float64(0.0)
            for j in cutlass.range_constexpr(3):
                c = cutlass.Float64(data[15*shape+j])
                valid = valid and cute.math.isfinite(c)
                center = cute.math.fma(c, qhi[j] if c >= 0 else qlo[j], center,
                                       rounding=cute.math.RoundingMode.UP)
                ulo[j], uhi[j] = cutlass.Float64(0.0), cutlass.Float64(0.0)
                for i in cutlass.range_constexpr(3):
                    r = cutlass.Float64(data[15*shape+3+3*i+j])
                    valid = valid and cute.math.isfinite(r)
                    ulo[j] = cute.math.fma(r, qlo[i] if r >= 0 else qhi[i], ulo[j],
                                            rounding=cute.math.RoundingMode.DOWN)
                    uhi[j] = cute.math.fma(r, qhi[i] if r >= 0 else qlo[i], uhi[j],
                                            rounding=cute.math.RoundingMode.UP)
                valid = valid and cute.math.isfinite(ulo[j]) and cute.math.isfinite(uhi[j])
            support = cutlass.Float64(0.0)
            if kind == 4:
                first, count = shapes[4*shape+2], shapes[4*shape+3]
                valid = valid and first >= 0 and count > 0 and first <= cute.size(vertices, mode=[0]) // 3 and count <= cute.size(vertices, mode=[0]) // 3 - first
                if valid:
                    support = cutlass.Float64(-float('inf'))
                    for v in cutlass.range(count):
                        score = cutlass.Float64(0.0)
                        for j in cutlass.range_constexpr(3):
                            x = cutlass.Float64(vertices[3*(first+v)+j])
                            valid = valid and cute.math.isfinite(x)
                            score = cute.math.fma(x, uhi[j] if x >= 0 else ulo[j], score,
                                                  rounding=cute.math.RoundingMode.UP)
                        support = max(support, score)
            elif kind == 1:
                for j in cutlass.range_constexpr(3):
                    size = cutlass.Float64(data[15*shape+12+j])
                    valid = valid and cute.math.isfinite(size) and size >= 0
                    support = cute.math.fma(size, max(abs(ulo[j]), abs(uhi[j])), support,
                                            rounding=cute.math.RoundingMode.UP)
            else:
                radius = cutlass.Float64(data[15*shape+12])
                height = cutlass.Float64(data[15*shape+13])
                valid = valid and cute.math.isfinite(radius) and radius >= 0
                square = cutlass.Float64(0.0)
                for j in cutlass.range_constexpr(3):
                    magnitude = max(abs(ulo[j]), abs(uhi[j]))
                    if kind != 3 or j < 2:
                        square = cute.math.fma(magnitude, magnitude, square, rounding=cute.math.RoundingMode.UP)
                length = cute.math.sqrt(square, rounding=cute.math.RoundingMode.UP)
                support = cute.math.mul(radius, length, rounding=cute.math.RoundingMode.UP)
                if kind == 2 or kind == 3:
                    valid = valid and cute.math.isfinite(height) and height >= 0
                    support = cute.math.fma(height, max(abs(ulo[2]), abs(uhi[2])), support,
                                            rounding=cute.math.RoundingMode.UP)
            bound = cute.math.add(center, support, rounding=cute.math.RoundingMode.UP)
            valid = valid and cute.math.isfinite(bound)
            if valid:
                upper[4*job+mode] = bound
        if not valid:
            cute.arch.atomic_or(status.iterator+2, cutlass.Int32(32))


@variants(())
@cute.jit
def analytic_mode_support(shapes: cute.Tensor, data: cute.Tensor, vertices: cute.Tensor,
                          shape_ids: cute.Tensor, directions: cute.Tensor, modes: cute.Tensor,
                          upper: cute.Tensor, status: cute.Tensor, jobs: cutlass.Int32,
                          stream: cuda.CUstream):
    _analytic_mode_support(shapes, data, vertices, shape_ids, directions, modes, upper, status, jobs).launch(
        grid=[cute.ceil_div(max(1, 4*jobs), 128), 1, 1], block=[128, 1, 1], stream=stream)
