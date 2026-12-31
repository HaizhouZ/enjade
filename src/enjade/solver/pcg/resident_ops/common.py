"""Cooperative vector update and rod preconditioning phases."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Int32
from kCuteDSL.core import GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.backend.device.common import grid_sync
from enjade.backend.device.components import AtomicFlags
from enjade.core.operators.pcg_vectors import common as vectors
from enjade.core.operators.pcg_vectors.components import ResidentState
from enjade.core.operators.rod_pcg import common as rod
from enjade.core.operators.rod_pcg.spec import ChainSpec


@common_kernel
@cute.jit
def update(
    a: ResidentState,
    step: Int32,
    budget: Int32,
    width: Constexpr[int],
    mpm: Constexpr[bool],
    chain: Constexpr[bool],
    start: Int32,
    count: Int32,
) -> None:
    if step == 0:
        vectors.update(a, 0, budget, True, width, mpm, chain, start, count)
    else:
        vectors.update(a, step - 1, budget, False, width, mpm, chain, start, count)


@common_kernel
@cute.jit
def precondition(
    a: ResidentState,
    step: Int32,
    budget: Int32,
    width: Constexpr[int],
    mpm: Constexpr[bool],
    chain: Constexpr[bool],
) -> None:
    blocks = a.split if a.split > 0 else a.workers
    block = cute.arch.block_idx()[0]
    if block < blocks:
        update(a, step, budget, width, mpm, chain, cutlass.Int32(0), blocks)
    grid_sync()
    if cutlass.const_expr(chain):
        assert (
            a.work is not None and a.matrix is not None and a.rod_status_ptr is not None
        )
        scalar = (
            cutlass.Float32
            if cutlass.const_expr(a.spec.precision == 32)
            else cutlass.Float64
        )
        flags: GMemWrite[I32] = GMemWrite(
            AtomicFlags(
                ChainSpec("float32" if a.spec.precision == 32 else "float64"),
                a.rod_status_ptr,
            ),
            alignment_bytes=4,
        )
        b = cutlass.utils.SmemAllocator().allocate_tensor(
            scalar, cute.make_layout((1536,)), 8 if a.spec.precision == 64 else 4
        )
        cached = step != 0 and a.cached != 0
        if block >= blocks:
            update(a, step, budget, width, mpm, True, blocks, a.workers - blocks)
        else:
            if cached:
                if block == 0:
                    rod.apply_short(a, step, budget, b)
            else:
                rod.factor_resident(
                    a.matrix,
                    a.work,
                    flags,
                    scalar,
                    a.sections,
                    4 * block + cute.arch.thread_idx()[0] // 32,
                    4 * blocks,
                    a.r,
                    a.layout,
                    a.k,
                )
        grid_sync()
        if not cached:
            src = rod.solve_levels(
                a.work, flags, scalar, a.sections, a.workers, a.longest, a.cached
            )
            rod.publish_chain(a, src, step, budget)
            grid_sync()
