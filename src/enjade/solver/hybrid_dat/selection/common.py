"""Concurrent monotone labels and stable warp offsets for DAT."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.device.spec import Addressable


@common_kernel
@cute.jit
def first_lane(bits: Integer) -> Integer:
    return cutlass.Int32(31 - cute.arch.clz(bits & cutlass.Uint32(0) - bits))


@common_kernel
@cute.jit
def merge_labels(parent: Addressable, a: Integer, b: Integer) -> None:
    """Link larger labels to smaller ones, following any concurrent link."""
    while a != b:
        hi, lo = (max(a, b), min(a, b))
        previous = cute.arch.atomic_min(parent.iterator + hi * parent.stride[0], lo)
        a, b = (lo if previous == hi else previous, lo)


@common_kernel
@cute.jit
def label_root(
    parent: Addressable, a: Integer, compress: Constexpr[bool] = False
) -> Integer:
    """Compress paths only in the single-writer phase of admission."""
    while parent[a] != a:
        if cutlass.const_expr(compress):
            parent[a] = parent[cutlass.Int32(parent[a])]
        a = cutlass.Int32(parent[a])
    return a


@common_kernel
@cute.jit
def before_lane(mask: Integer, lane: int | Integer) -> Integer:
    lower = (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)
    return cutlass.Int32(cute.arch.popc(mask & lower))
