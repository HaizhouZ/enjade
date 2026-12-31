"""Clear per-world contact rows before a new response pass."""

from cutlass.cute import Int32
from kCuteDSL.core import GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field
from enjade.interactions.contact.reset.spec import ResetSpec


@common_kernel
@cute.jit
def reset_rows(
    cursor: GMemWrite[I32],
    degrees: GMemWrite[I32],
    history_control: GMemReadWrite[I32],
    history_numeric_counts: GMemWrite[I32],
    integers: GMemWrite[I32] | GMemReadWrite[I32],
    status: GMemWrite[I32] | GMemReadWrite[I32],
    jobs: Int32,
    n: Int32,
    flags: StatusFlags[ResetSpec],
) -> None:
    bx, w, _ = cute.arch.block_idx()
    for v in cutlass.range(bx * 128 + cute.arch.thread_idx()[0], n, jobs * 128):
        if v == 0:
            status.store(0, (w, 0))
            status.store(0, (w, 1))
            integers.store(0, (w, Field.candidate_count))
            integers.store(0, (w, Field.contact_count))
            if cutlass.Int32(history_control.load((w, 0))) < 2147483647:
                history_control.store(
                    cutlass.Int32(history_control.load((w, 0))) + 1, (w, 0)
                )
            else:
                flags.set(w, cutlass.Int32(2))
            history_control.store(0, (w, 2))
            history_control.store(0, (w, 3))
            integers.store(0, (w, Field.dat_vertex_count))
            degrees.store(0, (w, n))
            history_numeric_counts.store(0, (w, n))
        degrees.store(0, (w, v))
        history_numeric_counts.store(0, (w, v))
        cursor.store(0, (w, v))
