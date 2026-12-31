"""Mark all rigid-support words for one contact."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Int32
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.solver.assembly.bsr.contact_emit.components import SupportFlags


@common_kernel
@cute.jit
def mark_support(
    flags: SupportFlags,
    targets: CuteTensorLike,
    soft: Int32,
    body_parts: Constexpr[int],
) -> None:
    for a in cutlass.range_constexpr(4):
        own = targets[a]
        first = cutlass.Boolean(own >= soft)
        for prior in cutlass.range_constexpr(a):
            first = first and targets[prior] != own
        if first:
            for b in cutlass.range_constexpr(4):
                peer = targets[b]
                if peer >= 0 and peer != own:
                    word = peer // 32
                    mask = cutlass.Uint32((1 << body_parts) - 1 if peer >= soft else 1)
                    for part in cutlass.range_constexpr(body_parts):
                        flags.mark(own + part, word, mask << (peer % 32))
                        if peer >= soft and peer % 32 + body_parts > 32:
                            flags.mark(own + part, word + 1, mask >> (32 - peer % 32))
