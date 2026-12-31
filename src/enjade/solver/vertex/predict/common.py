"""One coordinate of the mesh predictor."""

from cutlass.cute import Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.core.fields.spec import Field


@common_kernel
@cute.jit
def predict_axis(
    world: Int32,
    vertex: Int32,
    axis: Int32,
    mpm_end: Int32,
    displacement: GMemWrite[F32],
    force: GMemRead[F32],
    gravity: GMemRead[F32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    scalars: GMemReadWrite[F32],
    target: GMemRead[F32],
    velocity: GMemRead[F32],
) -> None:
    dt = cutlass.Float32(scalars.load((world, integers.load((world, Field.dt)))))
    position = cutlass.Float32(positions.load((world, vertex, axis)))
    scalars.store(
        position, (world, integers.load((world, Field.old_q)) + vertex * 3 + axis)
    )
    scalars.store(
        position, (world, integers.load((world, Field.reference)) + vertex * 3 + axis)
    )
    value = cutlass.Float32(target.load((world, vertex, axis)))
    mass = cutlass.Float32(
        scalars.load((world, integers.load((world, Field.particle_mass)) + vertex))
    )
    if (
        integers.load((world, integers.load((world, Field.particle_flags)) + vertex))
        & 1
        != 0
        and mass > 0
    ):
        load = (
            cutlass.Float32(force.load((world, vertex, axis)))
            if vertex >= mpm_end
            else cutlass.Float32(0.0)
        )
        value = (
            position
            + dt * cutlass.Float32(velocity.load((world, vertex, axis)))
            + dt * dt * (cutlass.Float32(gravity.load((world, axis))) + load / mass)
        )
    scalars.store(
        value, (world, integers.load((world, Field.inertia)) + vertex * 3 + axis)
    )
    displacement.store(value - position, (world, vertex, axis))
