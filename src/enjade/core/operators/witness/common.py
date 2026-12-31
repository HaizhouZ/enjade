from __future__ import annotations

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.device.components import StatusFlags
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.operators.contact_owner.spec import OwnerSpec

EPISODE_DECAY = 0.9


@common_kernel
@cute.jit
def finish_point(
    world: int | Integer,
    row: int | Integer,
    previous: GMemWrite[I32],
    rows: GMemRead[I32],
    state: GMemReadWrite[F32],
    inputs: GMemRead[F32],
    flags: StatusFlags[OwnerSpec],
) -> None:
    """Publish accepted contact history and flag nonfinite force values."""
    slot = cutlass.Int32(rows.load((world, row)))
    if slot >= 0:
        previous.store(slot, (world, row))
        (packet,) = local_arrays(1, (8,), cutlass.Float32)
        for k in cutlass.range_constexpr(8):
            packet[k] = state.load((world, slot, k))
        normal, force = local_arrays(2)
        for k in cutlass.range_constexpr(3):
            normal[k] = packet[4 + k]
            force[k] = inputs.load((world, slot, 17 + k))
        fn = dot(force, normal)
        for k in cutlass.range_constexpr(3):
            packet[k] = force[k]
            if not abs(force[k]) < cutlass.Float32(float("inf")):
                flags.set(world, cutlass.Int32(2))
        packet[7] = 1.0 if fn > 0 else packet[7] * EPISODE_DECAY
        for k in cutlass.range_constexpr(8):
            state.store(packet[k], (world, slot, k))
