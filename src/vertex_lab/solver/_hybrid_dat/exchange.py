"""FP64 distributed inverse exchange for the hybrid DAT resident simplex.

This device function is a migration building block, not a solver entry point.
Its caller owns pricing, ratio selection, shared-memory allocation, and the
cooperative grid barrier before the next pivot reads spilled inverse rows.
"""
import cutlass
from cutlass import cute
from vertex_lab.aot.backend import atomic_cas


@cute.jit
def exchange_distributed(resident: cute.Tensor, backing: cute.Tensor,
                         version: cute.Tensor, valid: cute.Tensor,
                         direction: cute.Tensor, pivot: cute.Tensor,
                         status: cute.Tensor,
                         active_count: cutlass.Int32, slots: cutlass.Int32,
                         before: cutlass.Int32, leaving: cutlass.Int32,
                         block: cutlass.Int32, blocks: cutlass.Int32):
    """Apply the original row-major distributed inverse rank-one update.

    ``resident`` is [resident rows, resident columns + padding]; ``backing``
    is [2, n, n]. The caller has frozen ``pivot`` and ``direction`` and has
    already made a newly touched identity column available at ``before``.
    Every CTA owns a resident copy; spill rows have one writer across the grid.
    Version changes occur after stores, as in the source implementation.
    """
    tid = cute.arch.thread_idx()[0]
    width = cute.arch.block_dim()[0]
    warp, lane = tid // 32, tid % 32
    warps = width // 32
    resident_rows = cute.size(resident, mode=[0])
    resident_columns = cute.size(resident, mode=[1]) - 1
    for a in cutlass.range(warp, min(active_count, resident_rows), warps):
        if direction[a] != 0.0 or a == leaving:
            for p in cutlass.range(lane, min(slots, resident_columns), 32):
                was = cutlass.Float64(0.0)
                if p == before:
                    was = cutlass.Float64(a == leaving)
                elif p < valid[a]:
                    was = resident[a, p]
                value = pivot[p] if a == leaving else was - direction[a] * pivot[p]
                if not cute.math.isfinite(value):
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                resident[a, p] = value
    for a in cutlass.range(block * warps + warp, active_count, blocks * warps):
        if direction[a] != 0.0 or a == leaving:
            first = resident_columns if a < resident_rows else 0
            for p in cutlass.range(first + lane, slots, 32):
                was = cutlass.Float64(0.0)
                if p == before:
                    was = cutlass.Float64(a == leaving)
                elif p < valid[a]:
                    was = backing[version[a], a, p]
                value = pivot[p] if a == leaving else was - direction[a] * pivot[p]
                if not cute.math.isfinite(value):
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                backing[1 - version[a], a, p] = value
    cute.arch.sync_threads()
    for a in cutlass.range(tid, active_count, width):
        if direction[a] != 0.0 or a == leaving:
            version[a] = 1 - version[a]
            valid[a] = slots
    cute.arch.sync_threads()


@cute.jit
def exchange_scalar(resident: cute.Tensor, backing: cute.Tensor,
                    version: cute.Tensor, valid: cute.Tensor,
                    direction: cute.Tensor, pivot: cute.Tensor,
                    status: cute.Tensor,
                    active_count: cutlass.Int32, slots: cutlass.Int32,
                    before: cutlass.Int32, leaving: cutlass.Int32,
                    block: cutlass.Int32):
    """Update the scalar solver's column-major, block-zero spill banks."""
    tid = cute.arch.thread_idx()[0]
    warp, lane = tid // 32, tid % 32
    warps = cute.arch.block_dim()[0] // 32
    resident_rows = cute.size(resident, mode=[0])
    resident_columns = cute.size(resident, mode=[1]) - 1
    for a in cutlass.range(warp, active_count, warps):
        if direction[a] != 0.0 or a == leaving:
            for p in cutlass.range(lane, slots, 32):
                local = p < resident_columns and a < resident_rows
                if local or block == 0:
                    was = cutlass.Float64(0.0)
                    if p == before:
                        was = cutlass.Float64(a == leaving)
                    elif p < valid[a]:
                        if local:
                            was = resident[a, p]
                        else:
                            was = backing[version[a], p, a]
                    next_value = pivot[p] if a == leaving else was - direction[a] * pivot[p]
                    if not cute.math.isfinite(next_value):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                    if local:
                        resident[a, p] = next_value
                    else:
                        backing[1 - version[a], p, a] = next_value
    cute.arch.sync_threads()
    for a in cutlass.range(tid, active_count, cute.arch.block_dim()[0]):
        if direction[a] != 0.0 or a == leaving:
            version[a] = 1 - version[a]
            valid[a] = slots
    cute.arch.sync_threads()
