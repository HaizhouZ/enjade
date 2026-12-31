"""Typed per-vertex trial and anchor state updates."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field, TransitionPhaseId
from enjade.core.layout.body_math.common import curve_fraction
from enjade.solver.vertex.state.spec import PointStateSpec


@common_kernel
@cute.jit
def update_state_point(
    mode: Constexpr[int],
    v: Int32,
    w: Int32,
    diagnostic: GMemRead[I32],
    integration_aligned: GMemWrite[F32],
    integration_anchor: GMemReadWrite[F32],
    integration_displacement: GMemReadWrite[F32],
    integration_factors: GMemReadWrite[F32],
    integration_integers: GMemRead[I32],
    integration_positions: GMemReadWrite[F32],
    integration_scalars: GMemReadWrite[F32],
    integration_status: GMemReadWrite[I32],
    integration_target: GMemRead[F32],
    integration_trial: GMemReadWrite[F32],
    integration_velocity: GMemWrite[F32],
    plane_table: GMemRead[F32],
    plane_count: Int32,
    flags: StatusFlags[PointStateSpec],
) -> None:
    valid = cutlass.Boolean(cutlass.Int32(integration_status.load((w, 2))) == 0)
    if mode == TransitionPhaseId.ANCHOR_ACCEPT:
        valid_active = (
            valid
            and (
                cutlass.Int32(
                    integration_integers.load((0, Field.collision_vertex_mask))
                )
                == 0
                or cutlass.Int32(
                    integration_integers.load(
                        (
                            w,
                            cutlass.Int32(
                                integration_integers.load(
                                    (0, Field.collision_vertex_mask)
                                )
                            )
                            + v,
                        )
                    )
                )
                != 0
            )
            and (
                cutlass.Int32(integration_integers.load((0, Field.body_count))) == 0
                or v
                < cutlass.Int32(integration_integers.load((0, Field.soft_vertex_count)))
            )
        )
        if valid_active:
            for plane in range(plane_count):
                budget = cutlass.Float32(
                    -cutlass.Float32(plane_table.load((w, plane, 7)))
                    - cutlass.Float32(
                        integration_scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load(
                                        (0, Field.collision_thickness)
                                    )
                                )
                                + v,
                            )
                        )
                    )
                )
                closing = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    normal = cutlass.Float32(plane_table.load((w, plane, k)))
                    budget = cute.math.fma(
                        normal,
                        cutlass.Float32(
                            integration_scalars.load(
                                (
                                    w,
                                    cutlass.Int32(
                                        integration_integers.load((0, Field.reference))
                                    )
                                    + 3 * v
                                    + k,
                                )
                            )
                        ),
                        budget,
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                    closing = cute.math.fma(
                        -normal,
                        cutlass.Float32(integration_displacement.load((w, v, k))),
                        closing,
                        rounding=cute.math.RoundingMode.UP,
                    )
                fraction = cute.make_rmem_tensor(
                    cute.make_layout((1,)), cutlass.Float32
                )
                curve_fraction(
                    cutlass.Float32(closing),
                    0.0,
                    cutlass.Float32(budget),
                    cutlass.Float32(
                        integration_scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load((0, Field.dat_gamma))
                                ),
                            )
                        )
                    ),
                    fraction,
                )
                integration_factors.store(
                    min(
                        cutlass.Float32(integration_factors.load((w, v))),
                        cutlass.Float32(fraction[0]),
                    ),
                    (w, v),
                )
    if mode == TransitionPhaseId.TRIAL:
        failed = (
            cutlass.Int32(diagnostic.load((w, 0))) != 0
            or cutlass.Int32(diagnostic.load((w, 1))) != 0
            or cutlass.Int32(diagnostic.load((w, 2))) != 0
        )
        if v == 0 and valid and failed:
            flags.set(w, cutlass.Int32(16))
        valid = valid and (not failed)
    packed = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        value = cutlass.Float32(integration_positions.load((w, v, k)))
        if mode == TransitionPhaseId.TRIAL:
            if valid:
                value = cutlass.Float32(
                    integration_trial.load((w, v, k))
                ) + cutlass.Float32(integration_displacement.load((w, v, k)))
                if (
                    cutlass.Int32(
                        integration_integers.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load((0, Field.particle_flags))
                                )
                                + v,
                            )
                        )
                    )
                    & 1
                    == 0
                    or cutlass.Float32(
                        integration_scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load((0, Field.particle_mass))
                                )
                                + v,
                            )
                        )
                    )
                    == 0
                ):
                    value = cutlass.Float32(integration_target.load((w, v, k)))
                integration_trial.store(value, (w, v, k))
        elif mode == TransitionPhaseId.TRIAL_BIND:
            value = cutlass.Float32(integration_trial.load((w, v, k)))
        elif mode == TransitionPhaseId.ANCHOR_BIND or mode == TransitionPhaseId.COMMIT:
            value = cutlass.Float32(integration_anchor.load((w, v, k)))
        elif mode == TransitionPhaseId.ANCHOR_ACCEPT:
            value = cutlass.Float32(integration_anchor.load((w, v, k)))
            if valid and (
                cutlass.Int32(integration_integers.load((0, Field.body_count))) == 0
                or v
                < cutlass.Int32(integration_integers.load((0, Field.soft_vertex_count)))
            ):
                value = cute.math.fma(
                    cutlass.Float32(integration_displacement.load((w, v, k))),
                    cutlass.Float32(integration_factors.load((w, v))),
                    cutlass.Float32(
                        integration_scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load((0, Field.reference))
                                )
                                + 3 * v
                                + k,
                            )
                        )
                    ),
                )
                integration_anchor.store(value, (w, v, k))
        integration_positions.store(value, (w, v, k))
        if mode in (TransitionPhaseId.TRIAL_BIND, TransitionPhaseId.COMMIT):
            packed[k] = value
        integration_scalars.store(
            value,
            (
                w,
                cutlass.Int32(integration_integers.load((0, Field.reference)))
                + 3 * v
                + k,
            ),
        )
        integration_displacement.store(0.0, (w, v, k))
        if mode == TransitionPhaseId.ANCHOR_BIND:
            integration_displacement.store(
                cutlass.Float32(integration_trial.load((w, v, k))) - value, (w, v, k)
            )
        if mode == TransitionPhaseId.COMMIT:
            integration_velocity.store(
                (
                    value
                    - cutlass.Float32(
                        integration_scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integration_integers.load((0, Field.old_q))
                                )
                                + 3 * v
                                + k,
                            )
                        )
                    )
                )
                / cutlass.Float32(
                    integration_scalars.load(
                        (w, cutlass.Int32(integration_integers.load((0, Field.dt))))
                    )
                ),
                (w, v, k),
            )
        if value.bitcast(cutlass.Uint32) & cutlass.Uint32(2139095040) == cutlass.Uint32(
            2139095040
        ):
            flags.set(w, cutlass.Int32(2))
    integration_factors.store(1.0, (w, v))
    if mode in (TransitionPhaseId.TRIAL_BIND, TransitionPhaseId.COMMIT):
        packed[3] = 0.0
        for k in cutlass.range_constexpr(4):
            integration_aligned.store(cutlass.Float32(packed[k]), (v, w, k))
