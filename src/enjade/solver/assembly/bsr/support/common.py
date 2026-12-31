"""Compute support from the bodies joined to a particular body."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Int32, Uint32
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32


@common_kernel
@cute.jit
def support_word(
    offsets: GMemRead[I32],
    entries: GMemRead[I32],
    ids: GMemRead[I32],
    body: Int32,
    word: Int32,
    soft: Int32,
    body_parts: Constexpr[int],
) -> Uint32:
    bits = cutlass.Uint32(0)
    for part in cutlass.range_constexpr(body_parts):
        column = soft + body_parts * body + part
        if column // 32 == word:
            bits |= cutlass.Uint32(1) << (column % 32)
    for at in cutlass.range(
        cutlass.Int32(offsets.load(body + 1)) - cutlass.Int32(offsets.load(body))
    ):
        entry = cutlass.Int32(entries.load(cutlass.Int32(offsets.load(body)) + at))
        peer = cutlass.Int32(ids.load((entry // 2, 1 - entry % 2)))
        if peer >= 0:
            for part in cutlass.range_constexpr(body_parts):
                column = soft + body_parts * peer + part
                if column // 32 == word:
                    bits |= cutlass.Uint32(1) << (column % 32)
    return bits
