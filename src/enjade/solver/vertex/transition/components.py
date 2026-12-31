"""Capability-owned rigid and vertex transition inputs."""

from cutlass.cute import Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import SurfacePhaseId, TransitionPhaseId
from enjade.core.operators.affine.common import update_affine
from enjade.core.operators.body.common import advance_body, surface_point
from enjade.solver.vertex.state.common import update_state_point
from enjade.solver.vertex.state.spec import PointStateSpec
from enjade.solver.vertex.transition.spec import TransitionSpec


class BodyReads(KernelComponent[TransitionSpec]):
    """Read-only views shared with the body update."""

    def __init__(
        self, spec: TransitionSpec, scalars: CuteTensorLike, status: CuteTensorLike
    ) -> None:
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        super().__init__(spec, scalars_view, status_view)
        self.scalars = scalars_view
        self.status = status_view


class TransitionState(KernelComponent[TransitionSpec]):
    def __init__(
        self,
        spec: TransitionSpec,
        body_transition_assembly_displacement: GMemRead[F32],
        body_transition_data_anchor: GMemReadWrite[F32],
        body_transition_data_basis: GMemRead[F32] | None,
        body_transition_data_committed: GMemReadWrite[F32],
        body_transition_data_factor: GMemReadWrite[F32],
        body_transition_data_force: GMemRead[F32],
        body_transition_data_inertia: GMemWrite[F32],
        body_transition_data_mode: GMemRead[I32],
        body_transition_data_motion: GMemReadWrite[F32],
        body_transition_data_parameters: GMemRead[F32] | None,
        body_transition_data_params: GMemRead[F32] | None,
        body_transition_data_prior: GMemReadWrite[F32],
        body_transition_data_rdot: GMemReadWrite[F32] | None,
        body_transition_data_target: GMemRead[F32],
        body_transition_data_trial: GMemReadWrite[F32],
        body_transition_data_velocity: GMemReadWrite[F32],
        diagnostic: GMemRead[I32],
        integration_aligned: GMemWrite[F32],
        integration_anchor: GMemReadWrite[F32],
        integration_displacement: GMemReadWrite[F32],
        integration_factors: GMemReadWrite[F32],
        integration_gravity: GMemRead[F32],
        integration_integers: GMemRead[I32],
        integration_positions: GMemReadWrite[F32],
        integration_scalars: GMemReadWrite[F32],
        integration_status: GMemReadWrite[I32],
        integration_target: GMemRead[F32],
        integration_trial: GMemReadWrite[F32],
        integration_velocity: GMemWrite[F32],
        plane_table: GMemRead[F32],
        body_reads: BodyReads,
        flags: StatusFlags[PointStateSpec],
        planes: Int32,
    ) -> None:
        super().__init__(
            spec,
            body_transition_assembly_displacement,
            body_transition_data_anchor,
            *(
                (body_transition_data_basis,)
                if body_transition_data_basis is not None
                else ()
            ),
            body_transition_data_committed,
            body_transition_data_factor,
            body_transition_data_force,
            body_transition_data_inertia,
            body_transition_data_mode,
            body_transition_data_motion,
            *(
                (body_transition_data_parameters,)
                if body_transition_data_parameters is not None
                else ()
            ),
            *(
                (body_transition_data_params,)
                if body_transition_data_params is not None
                else ()
            ),
            body_transition_data_prior,
            *(
                (body_transition_data_rdot,)
                if body_transition_data_rdot is not None
                else ()
            ),
            body_transition_data_target,
            body_transition_data_trial,
            body_transition_data_velocity,
            diagnostic,
            integration_aligned,
            integration_anchor,
            integration_displacement,
            integration_factors,
            integration_gravity,
            integration_integers,
            integration_positions,
            integration_scalars,
            integration_status,
            integration_target,
            integration_trial,
            integration_velocity,
            plane_table,
            body_reads.scalars,
            body_reads.status,
            flags,
            planes,
        )
        self.body_transition_assembly_displacement = (
            body_transition_assembly_displacement
        )
        self.body_transition_data_anchor = body_transition_data_anchor
        self.body_transition_data_basis = body_transition_data_basis
        self.body_transition_data_committed = body_transition_data_committed
        self.body_transition_data_factor = body_transition_data_factor
        self.body_transition_data_force = body_transition_data_force
        self.body_transition_data_inertia = body_transition_data_inertia
        self.body_transition_data_mode = body_transition_data_mode
        self.body_transition_data_motion = body_transition_data_motion
        self.body_transition_data_parameters = body_transition_data_parameters
        self.body_transition_data_params = body_transition_data_params
        self.body_transition_data_prior = body_transition_data_prior
        self.body_transition_data_rdot = body_transition_data_rdot
        self.body_transition_data_target = body_transition_data_target
        self.body_transition_data_trial = body_transition_data_trial
        self.body_transition_data_velocity = body_transition_data_velocity
        self.diagnostic = diagnostic
        self.integration_aligned = integration_aligned
        self.integration_anchor = integration_anchor
        self.integration_displacement = integration_displacement
        self.integration_factors = integration_factors
        self.integration_gravity = integration_gravity
        self.integration_integers = integration_integers
        self.integration_positions = integration_positions
        self.integration_scalars = integration_scalars
        self.integration_status = integration_status
        self.integration_target = integration_target
        self.integration_trial = integration_trial
        self.integration_velocity = integration_velocity
        self.plane_table = plane_table
        self.scalars_read = body_reads.scalars
        self.status_read = body_reads.status
        self.flags = flags
        self.planes = planes

    @cute.jit
    def point(self, world: Int32, vertex: Int32) -> None:
        update_state_point(
            self.spec.mode,
            vertex,
            world,
            self.diagnostic,
            self.integration_aligned,
            self.integration_anchor,
            self.integration_displacement,
            self.integration_factors,
            self.integration_integers,
            self.integration_positions,
            self.integration_scalars,
            self.integration_status,
            self.integration_target,
            self.integration_trial,
            self.integration_velocity,
            self.plane_table,
            self.planes,
            self.flags,
        )

    @cute.jit
    def body(self, world: Int32, body: Int32) -> None:
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert self.body_transition_data_parameters is not None
            assert self.body_transition_data_basis is not None
            update_affine(
                self.spec.mode,
                world,
                body,
                self.body_transition_data_committed,
                self.body_transition_data_prior,
                self.body_transition_data_anchor,
                self.body_transition_data_trial,
                self.body_transition_data_target,
                self.body_transition_data_velocity,
                self.body_transition_data_inertia,
                self.body_transition_data_force,
                self.body_transition_data_parameters,
                self.body_transition_data_mode,
                self.body_transition_data_basis,
                self.body_transition_data_factor,
                self.body_transition_data_motion,
                self.integration_integers,
                self.scalars_read,
                self.status_read,
                self.integration_gravity,
                self.body_transition_assembly_displacement,
                self.diagnostic,
            )
        else:
            assert self.body_transition_data_params is not None
            assert self.body_transition_data_rdot is not None
            advance_body(
                self.spec.mode,
                body,
                world,
                self.body_transition_data_committed,
                self.body_transition_data_prior,
                self.body_transition_data_anchor,
                self.body_transition_data_trial,
                self.body_transition_data_target,
                self.body_transition_data_inertia,
                self.body_transition_data_velocity,
                self.body_transition_data_force,
                self.body_transition_data_params,
                self.body_transition_data_rdot,
                self.body_transition_data_mode,
                self.body_transition_data_factor,
                self.body_transition_data_motion,
                self.integration_integers,
                self.scalars_read,
                self.status_read,
                self.integration_gravity,
                self.body_transition_assembly_displacement,
                self.diagnostic,
            )


class SurfaceViews(KernelComponent[TransitionSpec]):
    """Surface projection views for the completed body transition."""

    def __init__(
        self,
        spec: TransitionSpec,
        points: GMemRead[F32],
        curve: GMemWrite[F32],
        integers: GMemRead[I32],
        body_anchor: CuteTensorLike,
        body_trial: CuteTensorLike,
        motion: CuteTensorLike,
        positions: CuteTensorLike,
        displacement: CuteTensorLike,
        aligned: CuteTensorLike,
        scalars: CuteTensorLike,
        anchor: CuteTensorLike,
        trial: CuteTensorLike,
    ) -> None:
        body_anchor_view: GMemRead[F32] = GMemRead(body_anchor, alignment_bytes=4)
        body_trial_view: GMemRead[F32] = GMemRead(body_trial, alignment_bytes=4)
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        positions_view: GMemWrite[F32] = GMemWrite(positions, alignment_bytes=4)
        displacement_view: GMemWrite[F32] = GMemWrite(displacement, alignment_bytes=4)
        aligned_view: GMemWrite[F32] = GMemWrite(aligned, alignment_bytes=4)
        scalars_view: GMemWrite[F32] = GMemWrite(scalars, alignment_bytes=4)
        anchor_view: GMemWrite[F32] = GMemWrite(anchor, alignment_bytes=4)
        trial_view: GMemWrite[F32] = GMemWrite(trial, alignment_bytes=4)
        super().__init__(
            spec,
            points,
            curve,
            integers,
            body_anchor_view,
            body_trial_view,
            motion_view,
            positions_view,
            displacement_view,
            aligned_view,
            scalars_view,
            anchor_view,
            trial_view,
        )
        self.points = points
        self.curve = curve
        self.integers = integers
        self.body_anchor = body_anchor_view
        self.body_trial = body_trial_view
        self.motion = motion_view
        self.positions = positions_view
        self.displacement = displacement_view
        self.aligned = aligned_view
        self.scalars = scalars_view
        self.anchor = anchor_view
        self.trial = trial_view

    @cute.jit
    def project(
        self, world: Int32, point: Int32, vertices: Int32, count: Int32
    ) -> None:
        if cutlass.const_expr(self.spec.mode == TransitionPhaseId.TRIAL):
            surface_point(
                SurfacePhaseId.TRIAL,
                self.spec.body_dofs,
                point,
                world,
                self.points,
                self.body_trial,
                self.motion,
                self.curve,
                self.integers,
                self.positions,
                self.displacement,
                self.aligned,
                self.scalars,
                self.trial,
                vertices,
                count,
            )
        else:
            phase = (
                SurfacePhaseId.CURVE
                if cutlass.const_expr(self.spec.mode == TransitionPhaseId.ANCHOR_BIND)
                else SurfacePhaseId.ANCHOR
            )
            surface_point(
                phase,
                self.spec.body_dofs,
                point,
                world,
                self.points,
                self.body_anchor,
                self.motion,
                self.curve,
                self.integers,
                self.positions,
                self.displacement,
                self.aligned,
                self.scalars,
                self.anchor,
                vertices,
                count,
            )
