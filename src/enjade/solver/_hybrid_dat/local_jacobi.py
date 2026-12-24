"""Local Jacobi joint-row preparation."""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from enjade.aot.declarations import variants
from enjade.contact.dat_joint import jacobi_joint_bound, joint_tile_slot


@cute.kernel
def _scalar_joint_rows(
    anchor: cute.Tensor,
    trial: cute.Tensor,
    desc: cute.Tensor,
    local: cute.Tensor,
    scale: cute.Tensor,
    budget: cute.Tensor,
    frames: cute.Tensor,
    body_columns: cute.Tensor,
    raw: cute.Tensor,
    bounds: cute.Tensor,
    soft: cute.Tensor,
    ids: cute.Tensor,
    rows: cute.Tensor,
    status: cute.Tensor,
    columns: cutlass.Int32,
    stride: cutlass.Int32,
    endpoints: cutlass.Int32,
):
    # One warp per joint, one signed constraint per lane.
    # Atomic reservation preserves the CUDA append/failure semantics; the order
    # among concurrently scheduled blocks/lanes is not deterministic.
    joint, lane = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    p, c, slide = desc[4 * joint], desc[4 * joint + 1], desc[4 * joint + 2] != 0
    k, sign = lane // 2, (1 if lane % 2 != 0 else -1)
    if k < (11 if slide else 6):
        gp, gc, bound, valid = jacobi_joint_bound(
            anchor, trial, frames, joint, p, c, slide, k, sign, status, True)
        pc, cc = cutlass.Int32(-1), body_columns[c]
        if p >= 0:
            pc = body_columns[p]
        if pc < 0:
            gp = cutlass.Float64(0.0)
        if cc < 0:
            gc = cutlass.Float64(0.0)
        if valid and max(gp, cutlass.Float64(0.0)) + max(gc, cutlass.Float64(0.0)) > bound:
            row = cute.arch.atomic_add(rows.iterator, cutlass.Int32(1))
            if row >= stride:
                cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(1))
            elif endpoints == 2:
                # World and static parents contribute zero, with a valid dummy index.
                ids[2 * row], ids[2 * row + 1] = max(pc, 0), max(cc, 0)
                soft[2 * row], soft[2 * row + 1] = cutlass.Float32(gp), cutlass.Float32(gc)
                bounds[row] = cutlass.Float32(bound)
            else:
                norm = max(cutlass.Float32(1.0e-30), max(abs(cutlass.Float32(gp)), abs(cutlass.Float32(gc))))
                scale[2 * row] = 1.0 / norm
                scale[2 * row + 1] = max(cutlass.Float32(gp), 0.0) + max(cutlass.Float32(gc), 0.0)
                budget[row] = cutlass.Float32(bound) / norm
                if endpoints == 1:
                    # Keep the same column order as a dense scan, even for
                    # reversed joint edges and static parents.
                    first = pc <= cc
                    ids[2 * row], ids[2 * row + 1] = max(min(pc, cc), 0), max(max(pc, cc), 0)
                    for h in cutlass.range_constexpr(2):
                        value = cutlass.Float32(gp if first == (h == 0) else gc)
                        raw[row >> 5, joint_tile_slot(h, row)] = value
                        local[row >> 5, joint_tile_slot(h, row)] = value / norm
                else:
                    for col in cutlass.range(columns):
                        value = gc if col == cc else (gp if col == pc else cutlass.Float64(0.0))
                        raw[row >> 5, joint_tile_slot(col, row)] = cutlass.Float32(value)
                        local[row >> 5, joint_tile_slot(col, row)] = cutlass.Float32(value) / norm
                    # Stable key for the ordered rigid LP.
                    ids[2 * row], ids[2 * row + 1] = -1, 32 * joint + lane
                soft[2 * row], soft[2 * row + 1] = cutlass.Float32(0.0), cutlass.Float32(0.0)
                bounds[row] = cutlass.Float32(bound)


@cute.jit
def _endpoint_before(ids, values, limits, i, j):
    less, equal = cutlass.Boolean(False), cutlass.Boolean(True)
    for h in cutlass.range_constexpr(2):
        a, b = ids[2*i+h], ids[2*j+h]
        less = less or (equal and a < b)
        equal = equal and a == b
    for h in cutlass.range_constexpr(2):
        a, b = values[2*i+h], values[2*j+h]
        less = less or (equal and a < b)
        equal = equal and a == b
    a, b = limits[i], limits[j]
    return less or (equal and (a < b or (a == b and i < j)))


@cute.kernel
def _order_endpoints(local, raw, scale, budget, bounds, soft, ids, rows, stride):
    """Canonicalize terminal scalar constraints before packing, including ties."""

    lane = cute.arch.thread_idx()[0]
    count = min(rows[0], stride)
    if count > 1:
        # Terminal rows never consume Jacobi's Local, Raw, Scale or Budget.
        # Treat float bits as integer keys to preserve even signed zero.
        def words(tensor, length):
            return cute.make_tensor(cute.recast_ptr(tensor.iterator, dtype=cutlass.Int32),
                                    cute.make_layout((length,)))

        left, right = words(local, 2 * stride), words(raw, 2 * stride)
        order, temp = words(scale, 2 * stride), words(budget, stride)
        limits = cute.make_tensor(order.iterator + stride, cute.make_layout((stride,)))
        for i in cutlass.range(lane, count, 128):
            order[i] = i
            for h in cutlass.range_constexpr(2):
                left[2*i+h] = ids[2*i+h]
                right[2*i+h] = soft[2*i+h].bitcast(cutlass.Int32)
            limits[i] = bounds[i].bitcast(cutlass.Int32)
        cute.arch.sync_threads()
        # Direct ranks for a warp. Merge larger runs without a quadratic scan.
        width = cutlass.Int32(1)
        if count <= 32:
            if lane < count:
                rank = cutlass.Int32(0)
                for j in cutlass.range(count):
                    rank += cutlass.Int32(_endpoint_before(left, right, limits, j, lane))
                order[rank] = lane
            cute.arch.sync_threads()
            width = count
        while width < count:
            for i in cutlass.range(lane, count, 128):
                base = i // (2 * width) * (2 * width)
                start = base + (width if i - base < width else 0)
                lo, hi = cutlass.Int32(start), min(start + width, count)
                src = order[i]
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _endpoint_before(left, right, limits, order[mid], src):
                        lo = mid + 1
                    else:
                        hi = mid
                temp[base + i % width + lo - start] = src
            cute.arch.sync_threads()
            for i in cutlass.range(lane, count, 128):
                order[i] = temp[i]
            cute.arch.sync_threads()
            width *= 2
        for i in cutlass.range(lane, count, 128):
            src = order[i]
            bounds[i] = limits[src].bitcast(cutlass.Float32)
            for h in cutlass.range_constexpr(2):
                ids[2*i+h] = left[2*src+h]
                soft[2*i+h] = right[2*src+h].bitcast(cutlass.Float32)


@variants(())
@cute.jit
def append_scalar(anchor: cute.Tensor, trial: cute.Tensor, desc: cute.Tensor,
                  local: cute.Tensor, scale: cute.Tensor, budget: cute.Tensor,
                  frames: cute.Tensor, body_columns: cute.Tensor, raw: cute.Tensor,
                  bounds: cute.Tensor, soft: cute.Tensor, ids: cute.Tensor, rows: cute.Tensor,
                  status: cute.Tensor, columns: cutlass.Int32, joints: cutlass.Int32,
                  stride: cutlass.Int32, endpoints: cutlass.Int32, stream: cuda.CUstream):
    """Append maximal joint bounds to the local Jacobi rows."""
    if joints > 0:
        _scalar_joint_rows(anchor, trial, desc, local, scale, budget, frames, body_columns,
                           raw, bounds, soft, ids, rows, status, columns, stride, endpoints).launch(
                               grid=[joints, 1, 1], block=[32, 1, 1], stream=stream)
    if endpoints == 2:
        _order_endpoints(local, raw, scale, budget, bounds, soft, ids, rows, stride).launch(
            grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


def aot_exports():
    yield append_scalar, (), "solver_hybrid_dat_local_jacobi_append_scalar"

def aot_arguments(function, choices):
    def tensor(dtype):
        return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(),), (1,))
    def matrix(dtype):
        return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1))
    i, f, d = cutlass.Int32, cutlass.Float32, cutlass.Float64
    if function is append_scalar:
        return (tensor(f), tensor(f), tensor(i), matrix(f), tensor(f), tensor(f),
                tensor(d), tensor(i), matrix(f), tensor(f), tensor(f), tensor(i),
                tensor(i), tensor(i), i(0), i(0), i(0), i(0), make_fake_stream())
    raise ValueError(function)
