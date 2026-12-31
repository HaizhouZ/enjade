"""Typed per-body state transitions for vertex kernels."""

from cutlass.cute import Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.core.operators.affine.common import update_affine
from enjade.core.operators.body.common import advance_body
from enjade.solver.vertex.body_update.spec import BodyUpdateSpec


class BodyUpdate(KernelComponent[BodyUpdateSpec]):
    def __init__(
        self,
        spec: BodyUpdateSpec,
        arg_body_assembly_diagnostic: GMemRead[I32] | None,
        arg_body_assembly_displacement: GMemRead[F32] | None,
        arg_body_data_anchor: GMemReadWrite[F32] | None,
        arg_body_data_basis: GMemRead[F32] | None,
        arg_body_data_committed: GMemReadWrite[F32] | None,
        arg_body_data_factor: GMemReadWrite[F32] | None,
        arg_body_data_force: GMemRead[F32] | None,
        arg_body_data_inertia: GMemWrite[F32] | None,
        arg_body_data_mode: GMemRead[I32] | None,
        arg_body_data_motion: GMemReadWrite[F32] | None,
        arg_body_data_parameters: GMemRead[F32] | None,
        arg_body_data_params: GMemRead[F32] | None,
        arg_body_data_prior: GMemReadWrite[F32] | None,
        arg_body_data_rdot: GMemReadWrite[F32] | None,
        arg_body_data_target: GMemRead[F32] | None,
        arg_body_data_trial: GMemReadWrite[F32] | None,
        arg_body_data_velocity: GMemReadWrite[F32] | None,
        integers: GMemRead[I32],
        scalars: CuteTensorLike,
        status: CuteTensorLike,
        gravity: GMemRead[F32],
    ) -> None:
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        super().__init__(
            spec,
            *(
                (arg_body_assembly_diagnostic,)
                if arg_body_assembly_diagnostic is not None
                else ()
            ),
            *(
                (arg_body_assembly_displacement,)
                if arg_body_assembly_displacement is not None
                else ()
            ),
            *((arg_body_data_anchor,) if arg_body_data_anchor is not None else ()),
            *((arg_body_data_basis,) if arg_body_data_basis is not None else ()),
            *(
                (arg_body_data_committed,)
                if arg_body_data_committed is not None
                else ()
            ),
            *((arg_body_data_factor,) if arg_body_data_factor is not None else ()),
            *((arg_body_data_force,) if arg_body_data_force is not None else ()),
            *((arg_body_data_inertia,) if arg_body_data_inertia is not None else ()),
            *((arg_body_data_mode,) if arg_body_data_mode is not None else ()),
            *((arg_body_data_motion,) if arg_body_data_motion is not None else ()),
            *(
                (arg_body_data_parameters,)
                if arg_body_data_parameters is not None
                else ()
            ),
            *((arg_body_data_params,) if arg_body_data_params is not None else ()),
            *((arg_body_data_prior,) if arg_body_data_prior is not None else ()),
            *((arg_body_data_rdot,) if arg_body_data_rdot is not None else ()),
            *((arg_body_data_target,) if arg_body_data_target is not None else ()),
            *((arg_body_data_trial,) if arg_body_data_trial is not None else ()),
            *((arg_body_data_velocity,) if arg_body_data_velocity is not None else ()),
            integers,
            scalars_view,
            status_view,
            gravity,
        )
        self.arg_body_assembly_diagnostic = arg_body_assembly_diagnostic
        self.arg_body_assembly_displacement = arg_body_assembly_displacement
        self.arg_body_data_anchor = arg_body_data_anchor
        self.arg_body_data_basis = arg_body_data_basis
        self.arg_body_data_committed = arg_body_data_committed
        self.arg_body_data_factor = arg_body_data_factor
        self.arg_body_data_force = arg_body_data_force
        self.arg_body_data_inertia = arg_body_data_inertia
        self.arg_body_data_mode = arg_body_data_mode
        self.arg_body_data_motion = arg_body_data_motion
        self.arg_body_data_parameters = arg_body_data_parameters
        self.arg_body_data_params = arg_body_data_params
        self.arg_body_data_prior = arg_body_data_prior
        self.arg_body_data_rdot = arg_body_data_rdot
        self.arg_body_data_target = arg_body_data_target
        self.arg_body_data_trial = arg_body_data_trial
        self.arg_body_data_velocity = arg_body_data_velocity
        self.integers, self.scalars, self.status, self.gravity = (
            integers,
            scalars_view,
            status_view,
            gravity,
        )

    @cute.jit
    def update(self, world: Int32, body: Int32) -> None:
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert self.arg_body_assembly_diagnostic is not None
            assert self.arg_body_assembly_displacement is not None
            assert self.arg_body_data_anchor is not None
            assert self.arg_body_data_committed is not None
            assert self.arg_body_data_factor is not None
            assert self.arg_body_data_force is not None
            assert self.arg_body_data_inertia is not None
            assert self.arg_body_data_mode is not None
            assert self.arg_body_data_motion is not None
            assert self.arg_body_data_prior is not None
            assert self.arg_body_data_target is not None
            assert self.arg_body_data_trial is not None
            assert self.arg_body_data_velocity is not None
            if cutlass.const_expr(self.spec.with_bodies == 12):
                assert (
                    self.arg_body_data_parameters is not None
                    and self.arg_body_data_basis is not None
                )
                update_affine(
                    self.spec.phase,
                    world,
                    body,
                    self.arg_body_data_committed,
                    self.arg_body_data_prior,
                    self.arg_body_data_anchor,
                    self.arg_body_data_trial,
                    self.arg_body_data_target,
                    self.arg_body_data_velocity,
                    self.arg_body_data_inertia,
                    self.arg_body_data_force,
                    self.arg_body_data_parameters,
                    self.arg_body_data_mode,
                    self.arg_body_data_basis,
                    self.arg_body_data_factor,
                    self.arg_body_data_motion,
                    self.integers,
                    self.scalars,
                    self.status,
                    self.gravity,
                    self.arg_body_assembly_displacement,
                    self.arg_body_assembly_diagnostic,
                )
            else:
                assert (
                    self.arg_body_data_params is not None
                    and self.arg_body_data_rdot is not None
                )
                advance_body(
                    self.spec.phase,
                    body,
                    world,
                    self.arg_body_data_committed,
                    self.arg_body_data_prior,
                    self.arg_body_data_anchor,
                    self.arg_body_data_trial,
                    self.arg_body_data_target,
                    self.arg_body_data_inertia,
                    self.arg_body_data_velocity,
                    self.arg_body_data_force,
                    self.arg_body_data_params,
                    self.arg_body_data_rdot,
                    self.arg_body_data_mode,
                    self.arg_body_data_factor,
                    self.arg_body_data_motion,
                    self.integers,
                    self.scalars,
                    self.status,
                    self.gravity,
                    self.arg_body_assembly_displacement,
                    self.arg_body_assembly_diagnostic,
                )
