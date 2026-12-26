"""Runtime solver state and scheduling."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import cuda.bindings.driver as cuda
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.common.state import BindingOwner
from enjade.contact.runtime_dat import DATRefinementAlgo
from enjade.model.body_model import BodyMode
from enjade.model.data import TransitionPhase
from enjade.model.joints import JointKind
from enjade.model.primitive import PrimitiveKind
from enjade.solver._schedule.assembly import AssemblyPlan
from enjade.solver._schedule.outer import OuterSchedule
from enjade.solver.refinement import Refinement

if TYPE_CHECKING:
    from cutlass.cute import Tensor as Argument

    from enjade.assembly.bsr.step import AssemblyAlgo
    from enjade.assembly.data import PlaneStateData
    from enjade.assembly.local_step import (
        CompactLocalAlgo,
        CompactLocalData,
        PlaneStoreAlgo,
    )
    from enjade.assembly.plan import CompactMaterialData
    from enjade.contact.data import ContactHistoryData
    from enjade.contact.runtime import ContactAlgo
    from enjade.model.joint_dat import JointBlockStep
    from enjade.model.joint_state import JointAlgo, JointData
    from enjade.model.mpm_step import MPMAssemblyAlgo
    from enjade.model.rigid import RigidBodySystemAlgo
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver._schedule.contracts import LinearSolve
    from enjade.solver.data import AssemblyData, IntegrationData
    from enjade.solver.episode import InitialMotion
    from enjade.solver.mpm_grid import GridLimits


GAUSS = [
    [0.06943184420297371, 0.17392742256872687],
    [0.33000947820757187, 0.3260725774312731],
    [0.6699905217924281, 0.3260725774312731],
    [0.9305681557970262, 0.17392742256872687],
    [0.019855071751231912, 0.050614268145188344],
    [0.10166676129318664, 0.11119051722668717],
    [0.2372337950418355, 0.15685332293894352],
    [0.4082826787521751, 0.18134189168918088],
    [0.5917173212478248, 0.18134189168918088],
    [0.7627662049581645, 0.15685332293894352],
    [0.8983332387068134, 0.11119051722668717],
    [0.9801449282487681, 0.050614268145188344],
]


class TrialLineSearchAlgo:
    integration: IntegrationData[gpu.Tensor]
    assembly: AssemblyData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor] | None
    contact_compliance: gpu.Tensor | None
    contact_tangent_compliance: gpu.Tensor | None
    contact_area_weight: gpu.Tensor | None
    inputs: gpu.Tensor | None
    plane: PlaneStateData[gpu.Tensor]
    body: RigidBodyStateData | None
    joint_data: JointData | None
    direction: gpu.Tensor
    affine: bool
    dtype: str
    stats: gpu.Tensor
    dt: float
    work: gpu.Tensor
    quadrature: gpu.Tensor
    call_finish: Callable[..., None]

    def __init__(self, model, assembly, direction, mesh_contacts=False,
                 integration=None, history=None, inputs=None, plane=None, body=None,
                 joints=None, local=None, dt=None, contact_compliance=None, contact_tangent_compliance=None, contact_area_weight=None, integral=False, budget=None):
        if integration is None:
            raise ValueError("TrialLineSearchAlgo requires integration positions")
        if plane is None:
            raise ValueError("TrialLineSearchAlgo requires plane state")
        self.assembly = assembly
        self.integration = integration
        self.history = history
        self.inputs = inputs
        self.contact_compliance = contact_compliance
        self.contact_tangent_compliance = contact_tangent_compliance
        self.contact_area_weight = contact_area_weight
        self.plane = plane
        self.body = body if model.bodies else None
        self.joint_data = joints if model.joints else None
        self.direction = direction
        self.affine = bool(model.bodies) and assembly.body_dofs == 12
        pure_rigid_mesh = (
            bool(model.bodies)
            and not model.soft_vertex_count
            and not model.joints
            and mesh_contacts
            and not self.affine
        )
        reason = self.unsupported_reason(model, self.affine, mesh_contacts)
        if reason:
            raise ValueError(reason)
        self.dtype = (
            "float32"
            if self.affine or pure_rigid_mesh or not model.soft_vertex_count
            else "float64"
        )
        self.stats = gpu.zeros((self.integration.positions.shape[0], 8), dtype=self.dtype)
        if model.soft_vertex_count or self.affine or pure_rigid_mesh:
            self._local(model, local, dt, pure_rigid_mesh, integral, budget)
        else:
            self._rigid()

    def _joint_plane_arguments(self, has_joints: bool) -> tuple[
        Argument | None, Argument | None, Argument | None, Argument | None, Argument | None,
        Argument, Argument, Argument, Argument, Argument, Argument,
    ]:
        joint = self.joint_data if has_joints else None
        plane = self.plane
        assert plane.compliance is not None and plane.tangent_compliance is not None
        return (
            joint.control.as_cute(2) if joint is not None else None,
            joint.frames.as_cute(3) if joint is not None else None,
            joint.ids.as_cute(1) if joint is not None else None,
            joint.params.as_cute(2) if joint is not None else None,
            joint.response.as_cute(2) if joint is not None else None,
            plane.active.as_cute(2), plane.compliance.as_cute(2), plane.depth.as_cute(2),
            plane.state.as_cute(3), plane.table.as_cute(2), plane.tangent_compliance.as_cute(3),
        )

    def _local(self, model, local, dt, pure_rigid_mesh, integral, budget):
        if (self.history is None or self.inputs is None
                or self.contact_compliance is None or self.contact_tangent_compliance is None
                or self.contact_area_weight is None or local is None):
            raise ValueError("Local line search requires contact and local state")
        n = self.assembly.geometry_n
        nodes = self.assembly.soft + (self.assembly.body_dofs // 3) * self.assembly.bodies
        mixed = bool(model.bodies)
        planes = len(model.planes)
        vector_tasks = (
            max(nodes, len(model.bodies) + len(model.joints))
            if self.affine
            else nodes
        )
        from ._schedule.policy import TRIAL_CONTACT_TILES

        contact_blocks = TRIAL_CONTACT_TILES
        vectors = (vector_tasks + 127) // 128
        plane_blocks = (planes * n + 31) // 32
        blocks = vectors + plane_blocks + contact_blocks
        # Share the device with concurrent worlds. Splitting trades repeated
        # row loads for more parallel evaluation of independent trial lengths.
        split = not mixed and not integral and 3 * contact_blocks <= budget.share
        self.work = gpu.empty((blocks, 19 if integral else 10), dtype=self.dtype)
        if integral:
            self.quadrature = gpu.tensor(GAUSS, dtype="float32")
        has_joints = bool(self.affine and model.joints)
        if dt is None:
            raise ValueError("Local line search requires the initial time step")
        self.dt = float(dt)
        native = programs().solver.soft_linesearch
        dofs = self.assembly.body_dofs if mixed else 6
        terms = (
            native.terms(mixed, dofs, has_joints, pure_rigid_mesh, integral, split),
            self.assembly.displacement.as_cute(2) if mixed else None,
            self.assembly.residual.as_cute(2),
            self.assembly.rhs.as_cute(0),
            self.body.direction.as_cute(2) if self.body is not None and dofs == 12 else None,
            self.body.parameters.as_cute(2) if self.body is not None and dofs == 12 else None,
            self.body.plane_tangent.as_cute(2) if self.body is not None else None,
            self.body.points.as_cute(2) if self.body is not None and dofs == 12 and self.body.points is not None else None,
            self.body.prior.as_cute(2) if self.body is not None and self.body.prior is not None else None,
            self.body.trial.as_cute(2) if self.body is not None else None,
            self.contact_area_weight.as_cute(1),
            self.contact_compliance.as_cute(1),
            self.contact_tangent_compliance.as_cute(2),
            self.direction.as_cute(1),
            self.history.data.as_cute(2),
            self.history.rows.as_cute(1),
            self.history.state.as_cute(2),
            self.inputs.as_cute(2),
            self.integration.integers.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.integration.trial.as_cute(2),
            *self._joint_plane_arguments(has_joints),
            self.quadrature.as_cute(1) if integral else None,
        )

        def bind(adaptive):
            workers = budget.trial_grid(vectors, plane_blocks, n, adaptive, split)
            evaluate = gpu.BoundLaunch(*terms, self.work.as_cute(1), self.dt, int(adaptive), workers)
            finish = gpu.BoundLaunch(
                native.finish(mixed, dofs, pure_rigid_mesh, integral),
                self.assembly.displacement.as_cute(2) if mixed else None,
                self.direction.as_cute(1), self.stats.as_cute(1), self.work.as_cute(1),
                self.integration.status.as_cute(1), self.assembly.solver_soft, int(adaptive),
            )

            def search():
                evaluate()
                finish()

            return search

        # Only concurrent endpoint graphs used the live row count. Keep full
        # logical reductions for eager, serial and quadrature evaluations.
        full = bind(False)
        if integral or budget.concurrent == 1:
            self.call_finish = full
        else:
            adaptive = bind(True)

            def run():
                (adaptive if gpu.is_concurrent_capture() else full)()

            self.call_finish = run

    @staticmethod
    def unsupported_reason(model, affine, mesh_contacts) -> str | None:
        """Share binding limits between default selection and kernel validation."""
        if model.mpm is not None:
            return "Trial line search does not support dependent grid contact"
        if model.soft_vertex_count:
            if model.contact.reference_area:
                return "Trial line search does not support reference-area contact"
            return None
        if affine:
            return None
        if model.bodies and not model.joints and mesh_contacts:
            if model.contact.reference_area or any(b.mode != BodyMode.DYNAMIC for b in model.bodies):
                return "Rigid mesh line search requires dynamic bodies and no reference-area contact"
            return None
        count = len(model.bodies)
        if (
            not 2 <= count <= 32
            or not model.joints
            or len(model.rest) > 64
            or count + len(model.joints) + 3 * len(model.rest) > 256
            or model.soft_vertex_count
            or len(model.planes) != 1
            or mesh_contacts
            or model.contact.self_contact
            or model.contact.reference_area
            or any(b.mode != BodyMode.DYNAMIC for b in model.bodies)
            or any(
                len(b.collision_surface)
                or b.convex_parts
                or b.slot_count != sum(s.plane_samples() for s in b.primitives)
                for b in model.bodies
            )
            or any(j.kind != JointKind.REVOLUTE or j.parent < 0 for j in model.joints)
            or any(
                s.kind not in (PrimitiveKind.SPHERE, PrimitiveKind.CAPSULE)
                for b in model.bodies
                for s in b.primitives
            )
        ):
            return (
                "Rigid line search requires floating bodies with revolute joints, at most "
                "32 bodies/64 analytic plane routes, and no soft, mesh or self contact"
            )
        return None

    def _rigid(self):
        self.quadrature = gpu.tensor(GAUSS, dtype="float32")
        if self.body is None or self.joint_data is None:
            raise ValueError("Rigid line search requires body and joint state")
        native = programs().solver.soft_linesearch

        def finish():
            assert self.body is not None and self.joint_data is not None
            assert self.body.prior is not None
            native.rigid_linesearch(
                self.assembly.displacement.as_cute(2),
                self.assembly.rhs.as_cute(0),
                self.body.inertia.as_cute(2),
                self.body.params.as_cute(2),
                self.body.prior.as_cute(2),
                self.body.trial.as_cute(2),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                *self._joint_plane_arguments(True),
                self.quadrature.as_cute(1),
                self.stats.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        self.call_finish = finish

    def __call__(self):
        self.call_finish()


class VertexCompleteAlgo:
    integration: IntegrationData[gpu.Tensor]
    plane: PlaneStateData[gpu.Tensor]
    local: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    body: RigidBodySystemAlgo | None
    prediction: tuple[Callable[[], None], ...]
    prediction_complete: Callable[[], None]
    anchor_complete: Callable[[], None]
    call_health: Callable[[], None]

    def __init__(self, integration, local, plane, body, degrees, cursor, swept_prediction, fb_kernels=None):
        self.integration = integration
        self.plane = plane.data
        self.local = local
        self.degrees = degrees
        self.cursor = cursor
        self.body = body
        stages = programs().solver.vertex
        if self.integration.positions.numel():
            self.call_health = gpu.BoundLaunch(stages.health(256),
                self.integration.positions.as_cute(2), self.integration.status.as_cute(1),
                self.integration.velocity.as_cute(2))
        mode = 0 if self.body is None else (12 if self.body.body_dofs == 12 else 1)
        analytic = bool(self.local.layout[Field.shape_geometry])
        body_args = (
            self.body.assembly.diagnostic.as_cute(1) if self.body is not None else None,
            self.body.assembly.displacement.as_cute(2) if self.body is not None else None,
            self.body.data.anchor.as_cute(2) if self.body is not None else None,
            self.body.data.basis.as_cute(3) if self.body is not None and mode == 12 else None,
            self.body.data.committed.as_cute(2) if self.body is not None else None,
            self.body.data.factor.as_cute(1) if self.body is not None else None,
            self.body.data.force.as_cute(2) if self.body is not None else None,
            self.body.data.inertia.as_cute(2) if self.body is not None else None,
            self.body.data.mode.as_cute(0) if self.body is not None else None,
            self.body.data.motion.as_cute(2) if self.body is not None else None,
            self.body.data.parameters.as_cute(2) if self.body is not None and mode == 12 else None,
            self.body.data.params.as_cute(2) if self.body is not None and mode == 1 else None,
            self.body.data.prior.as_cute(2) if self.body is not None else None,
            self.body.data.rdot.as_cute(3) if self.body is not None and mode == 1 else None,
            self.body.data.target.as_cute(2) if self.body is not None else None,
            self.body.data.trial.as_cute(2) if self.body is not None else None,
            self.body.data.velocity.as_cute(2) if self.body is not None else None,
        )

        if fb_kernels is None:
            predict = stages.predict_planes(256, mode)
            prediction = stages.vertex_complete(True, 128, analytic, mode)
            outer = stages.vertex_complete(False, 128, analytic, mode)
        else:
            if mode != 12 or analytic or self.plane.table.shape[1] != 1:
                raise ValueError("Cloth-only FB kernels require affine mesh bodies and one plane")
            predict = fb_kernels.predict_planes
            prediction = fb_kernels.prediction
            outer = fb_kernels.outer

        def predict_planes():
            return gpu.BoundLaunch(predict,
                *body_args,
                self.integration.displacement.as_cute(2),
                self.integration.factors.as_cute(1),
                self.integration.force.as_cute(2),
                self.integration.gravity.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.integration.scalars.as_cute(1),
                self.integration.status.as_cute(1),
                self.integration.target.as_cute(2),
                self.integration.velocity.as_cute(2),
                self.plane.counts.as_cute(0),
                self.plane.table.as_cute(2),
                bool(swept_prediction), False)
        self.prediction = (
            *((plane.call_plane_table,) if plane.planes else ()),
            predict_planes(),
        )
        vertex_args = (
            *body_args,
            self.cursor.as_cute(1),
            self.degrees.as_cute(1),
            self.integration.aligned.as_cute(2),
            self.integration.anchor.as_cute(2),
            self.integration.displacement.as_cute(2),
            self.integration.factors.as_cute(1),
            self.integration.gravity.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.local.error.as_cute(0),
            self.plane.active.as_cute(2),
            self.plane.counts.as_cute(0),
            self.plane.depth.as_cute(2),
            self.plane.previous_normals.as_cute(2),
            self.plane.recovered.as_cute(3),
            self.plane.state.as_cute(3),
            self.plane.table.as_cute(2),
        )
        self.prediction_complete = gpu.BoundLaunch(prediction, *vertex_args)
        self.anchor_complete = gpu.BoundLaunch(outer, *vertex_args)


def _compact_affine(model, threads):
    """Limit single-block affine updates to two 128-thread tiles."""
    return model.analytic_collision and threads <= 256


@disjoint_base
class DualStateSolve(BindingOwner):
    _fused_anchor: bool = False
    initial_motion: InitialMotion
    integration: IntegrationData[gpu.Tensor]
    plane_table: gpu.Tensor
    plane_count: int
    body_transition: RigidBodySystemAlgo | None
    pcg: LinearSolve
    assembly: AssemblyAlgo | MPMAssemblyAlgo
    _mpm: MPMAssemblyAlgo | None = None
    grid_limits: GridLimits | None = None
    local_grid_accept: tuple[Callable[[], None], ...] = ()
    local: CompactLocalAlgo
    plane: PlaneStoreAlgo
    contact: ContactAlgo
    contact_trial_pose: gpu.Tensor
    joint: JointAlgo | None
    complete: VertexCompleteAlgo
    rigid_data: RigidBodyStateData | None
    diagnostic: gpu.Tensor
    dat: DATRefinementAlgo
    joint_acceptance: JointBlockStep | None
    linesearch: TrialLineSearchAlgo | None
    outer_finish_call: Callable[[], object] | None
    states: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    transitions: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    before_outer: tuple[Callable[[], object], ...]
    dual_calls: tuple[Callable[[], object], ...]
    finalizers: tuple[Callable[[], object], ...]
    section_accept: Callable[[bool], object] | None = None
    plastic_step: Callable[[], object] | None = None
    plastic_reset: tuple[tuple[gpu.Tensor, gpu.Tensor], ...] = ()

    def validate_bindings(self) -> None:
        if self.pcg.assembly is not self.assembly.data or self.contact.integration is not self.integration:
            raise RuntimeError("Solver stages do not share their bound data")
        if not callable(self.accept) or (self.final_accept is not None and not callable(self.final_accept)):
            raise RuntimeError("Invalid acceptance callback")

    def __init__(
        self,
        integration,
        pcg: LinearSolve,
        assembly=None,
        joint=None,
        local=None,
        plane=None,
        contact=None,
        body=None,
        *,
        joint_dat=False,
        dat_max_passes,
        point_dat=False,
        hybrid_dat=False,
        mixed_grid_dat=False,
        refinement=False,
        fb_kernels=None,
    ):
        if assembly is None or local is None or plane is None or contact is None:
            raise ValueError("DualStateSolve requires assembly, local, plane and contact state")
        diagnostic = assembly.data.diagnostic
        self.integration = integration
        self.plane_table = plane.data.table
        self.plane_count = plane.planes
        self.body_transition = body
        self.pcg = pcg
        self.assembly = assembly
        if assembly.data.is_mpm:
            from enjade.model.mpm_step import MPMAssemblyAlgo

            if not isinstance(assembly, MPMAssemblyAlgo):
                raise RuntimeError("MPM solve requires MPM assembly")
            self._mpm = assembly
        self.joint = joint
        self.local = local
        self.plane = plane
        self.contact = contact
        self.diagnostic = diagnostic
        self.rigid_data = body.data if body is not None else None
        self.iterations = OuterSchedule()

        world = contact.search_pages.world
        spatial_points = hybrid_dat and not joint_dat
        self._bind_transitions(world, point_dat or spatial_points, joint_dat)
        # Rigid meshes already own a complete curved coverage buffer.
        spatial_points |= mixed_grid_dat and not world.model.bodies
        self._bind_contact(world, dat_max_passes, joint_dat, point_dat, spatial_points, fb_kernels)
        self._bind_finish(world, fb_kernels)
        self._bind_dat_constraints(world, dat_max_passes, joint_dat, point_dat, hybrid_dat)
        self.linesearch = None
        self._ccd_accept: Callable[[bool], None] | None = None
        self.final_accept: Callable[[bool], None] | None = None
        self.refinement = Refinement(self) if refinement else None
        self.assembly_plan = AssemblyPlan.bind(self, hybrid_dat=hybrid_dat, joint_dat=joint_dat)

    def _state_args(self) -> tuple[
        Argument, Argument, Argument, Argument, Argument, Argument, Argument,
        Argument, Argument, Argument, Argument, Argument, Argument,
    ]:
        return (
            self.diagnostic.as_cute(1),
            self.integration.aligned.as_cute(2),
            self.integration.anchor.as_cute(2),
            self.integration.displacement.as_cute(2),
            self.integration.factors.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.integration.target.as_cute(2),
            self.integration.trial.as_cute(2),
            self.integration.velocity.as_cute(2),
            self.plane_table.as_cute(2),
        )

    def bind_analytic_refresh(self):
        contact = self.contact
        cached = contact.search_pages.world.contact_cache is not None
        return gpu.BoundLaunch(
            programs().solver.dual_state_local_pcg.analytic_refresh(cached),
            *self._state_args(),
            self.assembly.data.active.as_cute(0),
            self.assembly.data.contact_ends.as_cute(1),
            contact.history.control.as_cute(1),
            contact.plane_data.counts.as_cute(0),
            contact.search_pages.control.as_cute(1) if cached else None,
            contact.local_n, contact.local_capacity, 0,
        )

    def _bind_transitions(self, w, project_points, joint_dat):
        self.integration.trial = self.integration.positions.clone()
        self.integration.anchor = self.integration.positions.clone()
        native = programs().solver.dual_state_local_pcg
        state_args = self._state_args()
        self.states = {
            phase: (gpu.BoundLaunch(native.dual_state(phase.value, 128), *state_args),)
            if self.integration.positions.numel()
            else ()
            for phase in TransitionPhase
        }
        self.point_publish: tuple[gpu.BoundLaunch, ...] = ()
        if project_points:
            moving = any(b.mode != "static" for b in w.model.bodies)
            if not w.model.soft_vertex_count or (moving and not joint_dat):
                raise ValueError("Point DAT requires mesh points with independent motion or articulated affine bodies")
            if (w.model.analytic_collision and not joint_dat) or (w.model.data.dat_group is not None and w.model.mpm is None):
                raise ValueError("Point DAT requires ungrouped mesh points")
            # Point projection and the final spatial LP both apply the plane cap.
            self.point_publish = (gpu.BoundLaunch(
                native.dual_state(TransitionPhase.ANCHOR_ACCEPT.value, 128),
                *state_args[:-1], self.plane_table[:, :0].as_cute(2)),)
        self.transitions = dict(self.states)
        if self.body_transition is not None:
            self._bind_body_transitions(w, native)

    def _bind_body_transitions(self, w, native):
        integration, diagnostic = self.integration, self.diagnostic
        bodies = self.body_transition
        assert bodies is not None
        bodies.bind_surfaces()
        threads = 1 << (
            (max(32, (w.n + 31) // 32 * 32 + bodies.count) - 1).bit_length()
        )
        # Keep large and mixed affine scenes on the multi-block path.
        self._fused_anchor = bodies.body_dofs == 12 and _compact_affine(w.model, threads)
        inline_surface = (
            (bodies.body_dofs == 6 or self._fused_anchor)
            and threads <= gpu.device_properties(self.integration.positions.device).max_threads_per_block
        )
        plane_table = self.plane_table

        def transition_args(inline, threads=threads):
            assert bodies.data.prior is not None
            state = (
                diagnostic.as_cute(1),
                integration.aligned.as_cute(2),
                integration.anchor.as_cute(2),
                integration.displacement.as_cute(2),
                integration.factors.as_cute(1),
                integration.gravity.as_cute(1),
                integration.integers.as_cute(1),
                integration.positions.as_cute(2),
                integration.scalars.as_cute(1),
                integration.status.as_cute(1),
                integration.target.as_cute(2),
                integration.trial.as_cute(2),
                integration.velocity.as_cute(2),
                plane_table.as_cute(2),
            )
            surface: tuple[()] | tuple[Argument, Argument, int] = ()
            if inline:
                assert bodies.data.points is not None
                surface = (bodies.data.curve.as_cute(2), bodies.data.points.as_cute(2), threads)
            return (
                bodies.assembly.displacement.as_cute(2),
                bodies.data.anchor.as_cute(2),
                bodies.data.basis.as_cute(3) if bodies.body_dofs == 12 else None,
                bodies.data.committed.as_cute(2),
                bodies.data.factor.as_cute(1),
                bodies.data.force.as_cute(2),
                bodies.data.inertia.as_cute(2),
                bodies.data.mode.as_cute(0),
                bodies.data.motion.as_cute(2),
                bodies.data.parameters.as_cute(2) if bodies.body_dofs == 12 else None,
                bodies.data.params.as_cute(2) if bodies.body_dofs == 6 else None,
                bodies.data.prior.as_cute(2),
                bodies.data.rdot.as_cute(3) if bodies.body_dofs == 6 else None,
                bodies.data.target.as_cute(2),
                bodies.data.trial.as_cute(2),
                bodies.data.velocity.as_cute(2),
                *state, *surface,
            )

        for mode, surface_calls in (
            (TransitionPhase.TRIAL, bodies.trial_calls),
            (TransitionPhase.ANCHOR_BIND, bodies.curve_calls),
            (TransitionPhase.ANCHOR_ACCEPT, bodies.anchor_calls),
            (TransitionPhase.COMMIT, ()),
        ):
            if not self.integration.positions.numel():
                self.transitions[mode] = (bodies.states[mode.value],)
                continue
            # Commit has no surface pass. Keep the original 6D register limit.
            inline = inline_surface and (
                mode != TransitionPhase.COMMIT or (bodies.body_dofs == 6 and threads <= 512)
            )
            transition = native.dual_transition if inline else native.parallel_transition
            kernel = transition(mode.value, bodies.body_dofs)
            calls = (gpu.BoundLaunch.from_arguments(kernel, lambda inline=inline: transition_args(inline)),)
            if not inline and mode != TransitionPhase.COMMIT:
                calls += surface_calls
            self.transitions[mode] = calls

    def _bind_contact(self, w, dat_max_passes, joint_dat, point_dat, spatial_points, fb_kernels):
        local, plane, body = self.local, self.plane, self.body_transition
        assembly, contact = self.assembly, self.contact
        self.complete = VertexCompleteAlgo(
            self.integration, local.data, plane, body,
            self.assembly.vertex_degrees, self.assembly.cursor,
            w.model.contact.swept_prediction, fb_kernels,
        )
        if fb_kernels is not None:
            from ._hybrid_dat.force_gap import bind_cloth_plane

            build, predict = self.complete.prediction
            use_surface = bind_cloth_plane(assembly, plane.data.table)
            self.complete.prediction = build, use_surface, predict

        contact.assembly_data = self.assembly.data
        if body is not None:
            contact.body = body.data
        self.dat = DATRefinementAlgo(contact, passes=dat_max_passes,
                                     joint=joint_dat, point_dat=point_dat, spatial_points=spatial_points)
        contact.bind(self.assembly.call_retire, fb_kernels, rigid_schedule=self.dat.schedule)
        from enjade.contact.runtime import ContactRecoveryAlgo
        self.contact_recovery = ContactRecoveryAlgo(contact, self.assembly.data, contact.body, fb_kernels)
        self.contact_trial_pose = contact.trial_pose

    def _bind_finish(self, w, fb_kernels):
        native = programs().solver.dual_state_local_pcg
        integration, assembly, contact = self.integration, self.assembly, self.contact
        local, body = self.local, self.body_transition
        self.outer_finish_call = None
        threads = 1 << (max(32, w.n) - 1).bit_length()
        device = gpu.device_properties(self.integration.positions.device)
        if (
            fb_kernels is None  # Cloth-specific plane completion runs separately.
            # This fused kernel can exceed the block register budget at
            # 1024 threads even on devices advertising that block size.
            # The split finish uses the same recovery and state updates.
            and threads <= min(512, device.max_threads_per_block)
            and 4 * (threads + 1) + 12 * w.n <= device.shared_memory_per_block
        ):
            analytic = bool(local.data.layout[Field.shape_geometry])
            complete = self.complete
            kernel = native.outer_finish(analytic, analytic and body is not None)
            trial_pose = self.contact_trial_pose

            def outer_finish_args():
                return (
                    complete.cursor.as_cute(1),
                    complete.degrees.as_cute(1),
                    complete.local.error.as_cute(0),
                    complete.plane.active.as_cute(2),
                    complete.plane.counts.as_cute(0),
                    complete.plane.depth.as_cute(2),
                    complete.plane.previous_normals.as_cute(2),
                    complete.plane.recovered.as_cute(3),
                    complete.plane.state.as_cute(3),
                    complete.plane.table.as_cute(2),
                    contact.history.control.as_cute(1),
                    contact.history.data.as_cute(2),
                    contact.history.ids.as_cute(2),
                    contact.history.previous.as_cute(1),
                    contact.history.rows.as_cute(1),
                    contact.history.state.as_cute(2),
                    contact.history.weights.as_cute(2),
                    contact.inputs.as_cute(2),
                    integration.displacement.as_cute(2),
                    integration.factors.as_cute(1),
                    integration.integers.as_cute(1),
                    integration.positions.as_cute(2),
                    integration.scalars.as_cute(1),
                    integration.settings.as_cute(1),
                    integration.status.as_cute(1),
                    trial_pose.as_cute(2) if analytic else None,
                    (body.data.prior.as_cute(2) if body is not None else assembly.body.trial.as_cute(2)) if analytic else None, threads,
                )

            self.outer_finish_call = gpu.BoundLaunch.from_arguments(kernel, outer_finish_args)

        if self.outer_finish_call is not None:
            self.before_outer = self.transitions[TransitionPhase.ANCHOR_BIND]
            self.dual_calls = (self.outer_finish_call,)
        else:
            self.before_outer = body.curve_calls if body is not None else ()
            self.dual_calls = (self.plane.data.counts.zero_, self.complete.anchor_complete, contact.finish)

        self.finalizers = ((self.complete.call_health,) if self.integration.positions.numel() else ()) + (
            (self.plane.call_plane_count,)
            if self.plane.planes
            else ()
        )

    def _bind_dat_constraints(self, w, dat_max_passes, joint_dat, point_dat, hybrid_dat):
        body, plane, contact = self.body_transition, self.plane, self.contact
        self.joint_acceptance = None
        if joint_dat:
            from enjade.model.joint_dat import JointBlockStep

            if body is None or body.joint_data is None:
                raise ValueError("Joint DAT requires rigid bodies with joints")
            final_rows = 0
            if hybrid_dat and not w.model.analytic_collision:
                from ._hybrid_dat.spatial import final_row_capacity
                final_rows = final_row_capacity(w.model, self.dat.search_data.capacity)
            self.joint_acceptance = JointBlockStep(
                w.model,
                self.integration,
                body.data,
                body.joint_data.frames,
                self.dat.candidates,
                self.dat.search_data,
                self.dat.iteration,
                plane.data.table,
                contact.mesh_contacts,
                dat_max_passes,
                budget=w.mesh_budget, final_rows=final_rows, defer_binding=hybrid_dat,
            )
            if not hybrid_dat:
                from ._hybrid_dat import bind_local_jacobi
                bind_local_jacobi(self.joint_acceptance, w.model)
        self.point_calls = ()
        if point_dat:
            scratch = self.joint_acceptance.row_storage if self.joint_acceptance is not None else None
            self.point_calls = self.dat.bind_point_motion(w.model, row_storage=scratch)

    def bind_acceptance(self, dat_report, *, use_ccd, record_stats):
        """Keep callbacks and diagnostics on the solver that owns their buffers."""
        self.record_dat_stats = record_stats
        self._dat_binding = self.final_accept, dat_report
        self.report = dat_report
        if use_ccd:
            self.select_ccd(True)

    def select_ccd(self, enabled):
        if enabled:
            from enjade.contact.global_ccd import bind

            self._ccd_accept, self.report = bind(self, self.contact.search_pages.world.model, self.record_dat_stats)
            self.final_accept = self._ccd_accept
        else:
            self._ccd_accept = None
            self.final_accept, self.report = self._dat_binding

    @property
    def overlap_bulk(self):
        return self.assembly_plan.overlap_bulk

    @property
    def parallel_prepare(self):
        return self.assembly_plan.parallel_prepare

    def prepare_outer(self, first):
        self.refresh_outer(first)
        self.assemble_outer(first)

    def refresh_outer(self, first):
        for call in self.assembly_plan.refresh[first]:
            call()

    def assemble_outer(self, first):
        for call in self.assembly_plan.numeric[first]:
            call()

    def _reset_predictor(self, first):
        if self.contact.predictor_flags is not None:
            self.contact.predictor_flags.zero_()
        if first and self.contact.plane_flags is not None:
            self.contact.plane_flags.zero_()

    def bind_anchor_search(self, reset, *, paged_only=False):
        """Search from the accepted anchor without advancing it to the inertial trial."""
        for stage in self.transitions[TransitionPhase.ANCHOR_BIND]:
            stage()
        if self.body_transition is not None:
            start = self.dat.search_data.world.model.soft_vertex_count
            self.integration.displacement[:, start:].copy_(self.dat.body.curve[:, start:, :3])
        if self.joint_acceptance is not None and self.dat.search_data.world.contact_cache is not None:
            # Initialize segment coverage before the first incremental sweep.
            # Do not advance the anchor to the inertial trial.
            self.dat.advance(reset)
            return
        self.dat.search_data.Sizes.zero_()
        self.integration.status[:, :2].zero_()
        if self.dat.search_builder is not None:
            builder = self.dat.search_builder
            phases = builder.scatter_phase if paged_only else builder.broad_phase
            for stage in phases[reset]:
                stage()

    def begin_frame(self):
        self._prepare_frame()
        if self.final_accept is None:
            self.accept(True)
        else:
            self.bind_anchor_search(True)

    def _prepare_frame(self):
        w = self.contact.search_pages.world
        if w.bonds is not None:
            layer = w.bonds
            span = w._command_span("fem")
            layer._previous.copy_(w.force[span])
            layer._device.evaluate(layer.law, w.position_data[span], w.force[span], status=w.count)
        if w.rod is not None:
            w.rod._run(0)
        self._reset_predictor(True)
        if self._mpm is not None:
            for stage in self._mpm.transfer_in:
                stage()
        if self.pcg.history is not None:
            self.pcg.history.zero_()
        self.integration.anchor.copy_(self.integration.positions)
        if self.body_transition is not None:
            self.assembly.data.diagnostic.zero_()
        if self.joint is not None:
            self.joint.begin()
        for stage in self.complete.prediction:
            stage()
        if self.local.call_prior is not None:
            self.local.call_prior()
        if self.body_transition is not None:
            for stage in self.body_transition.trial_calls:
                stage()
        self.plane.data.counts.zero_()
        if self.integration.positions.numel():
            self.complete.prediction_complete()
        self.integration.trial.copy_(self.integration.positions)

    def advance(self, sweeps: int) -> None:
        self.iterations.run(self, sweeps)

    def commit_frame(self):
        for stage in self.transitions[TransitionPhase.COMMIT]:
            stage()
        if self.joint is not None:
            self.joint.commit()
        for stage in self.finalizers:
            stage()
        if self._mpm is not None:
            for stage in self._mpm.transfer_out:
                stage()
        if self.plastic_step is not None:
            self.plastic_step()
        w = self.contact.search_pages.world
        if w.rod is not None:
            w.rod._run(1)
        if w.bonds is not None:
            layer = w.bonds
            span = w._command_span("fem")
            w.force[span].copy_(layer._previous)
            layer._device.evaluate(layer.law, w.position_data[span], status=w.count)

    def _publish_motion(self, reset, transitions):
        if self.point_calls and not reset:
            for stage in self.point_calls:
                stage()
            publish = self.point_publish
        else:
            publish = transitions[TransitionPhase.ANCHOR_ACCEPT]
        for stage in publish:
            stage()

    def _joint_anchor(self, joint, publish):
        # The final and intermediate solvers own different fractions.
        rigid = joint.rigid
        assert rigid.points is not None
        programs().solver.dual_state_local_pcg.joint_anchor(publish)(
            joint.Rows.as_cute(0), rigid.trial.as_cute(2), rigid.factor.as_cute(1),
            joint.JointPrevious.as_cute(1), joint.Path.as_cute(3),
            joint._body_columns.as_cute(0), rigid.anchor.as_cute(2),
            rigid.points.as_cute(2), rigid.motion.as_cute(2), rigid.curve.as_cute(2),
            *self._state_args(), gpu.current_stream().native_handle,
        )

    def accept(self, reset):
        # Hybrid DAT copies the solver before binding its terminal search.
        # Resolve this method on the receiving instance, never on the source.
        if self._ccd_accept is not None:
            return self._ccd_accept(reset)
        if self.section_accept is not None and not reset:
            return self.section_accept(False)
        if self.joint_acceptance is not None:
            joint = self.joint_acceptance
            fused = (joint.round_pairs or joint.mixed) and self._fused_anchor
            if fused:
                self._joint_anchor(joint, False)
            else:
                bind = self.transitions if joint.round_pairs or joint.mixed else self.states
                for stage in bind[TransitionPhase.ANCHOR_BIND]:
                    stage()
                joint.call_path()
            if joint.has_coverage:
                joint.coverage_kernel()
            if joint.has_coverage or joint.round_pairs:
                self.dat.advance(reset)
            joint.rows_kernel()
            joint.solve()
            if joint.has_coverage:
                self._publish_motion(reset, self.states)
            if fused:
                self._joint_anchor(joint, True)
                return
            joint.call_publish()
            if self.body_transition is None:
                raise RuntimeError("Joint acceptance requires body state")
            for stage in self.body_transition.anchor_calls:
                stage()
            for stage in self.states[TransitionPhase.ANCHOR_BIND]:
                stage()
            return
        before = (
            self.transitions[TransitionPhase.ANCHOR_BIND]
            if reset
            else self.before_outer
        )
        for stage in before:
            stage()
        if self.local_grid_accept and not reset:
            for stage in self.local_grid_accept:
                stage()
            return
        if self.grid_limits is None:
            self.dat.advance(reset)
        else:
            self.grid_limits.advance(self.dat, reset)
        self._publish_motion(reset, self.transitions)
        if self.refinement is not None:
            self.refinement.restart_trial()

    def finish_outer(self, accept=None, *, mesh_recovered=False):
        if self.linesearch is not None:
            self.linesearch()
        recovery = self.contact_recovery
        for recover in recovery.plane_calls if mesh_recovered else recovery.calls:
            recover()
        for stage in self.transitions[TransitionPhase.TRIAL]:
            stage()
        if self.joint is not None:
            self.joint.dual()
        for stage in self.dual_calls:
            stage()
        (self.accept if accept is None else accept)(False)
