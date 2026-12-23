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
            else:
                norm = max(cutlass.Float32(1.0e-30), max(abs(cutlass.Float32(gp)), abs(cutlass.Float32(gc))))
                scale[2 * row] = 1.0 / norm
                scale[2 * row + 1] = max(cutlass.Float32(gp), 0.0) + max(cutlass.Float32(gc), 0.0)
                budget[row] = cutlass.Float32(bound) / norm
                for col in cutlass.range(columns):
                    value = gc if col == cc else (gp if col == pc else cutlass.Float64(0.0))
                    raw[row >> 5, joint_tile_slot(col, row)] = cutlass.Float32(value)
                    local[row >> 5, joint_tile_slot(col, row)] = cutlass.Float32(value) / norm
                soft[2 * row], soft[2 * row + 1] = cutlass.Float32(0.0), cutlass.Float32(0.0)
                # These coefficients are rigid-only. Keep a stable key for
                # the terminal LP independent of the atomic reservation.
                ids[2 * row], ids[2 * row + 1] = -1, 32 * joint + lane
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
                tensor(i), tensor(i), i(0), i(0), i(0), make_fake_stream())
    raise ValueError(function)
