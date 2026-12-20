"""Runtime solver state and scheduling."""
from __future__ import annotations

import cuda.bindings.driver as cuda

from collections.abc import Callable
from typing import TYPE_CHECKING

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.runtime_dat import DATRefinementAlgo
from enjade.model.data import TransitionPhase
from enjade.model.body_model import BodyMode
from enjade.model.joints import JointKind
from enjade.model.primitive import PrimitiveKind


if TYPE_CHECKING:
    from enjade.assembly.plan import CompactMaterialData
    from enjade.assembly.bsr.step import AssemblyAlgo
    from enjade.model.mpm_step import MPMAssemblyAlgo
    from enjade.assembly.local_step import CompactLocalAlgo, CompactLocalData, PlaneStoreAlgo
    from enjade.assembly.data import PlaneStateData
    from enjade.contact.runtime import ContactAlgo
    from enjade.model.joint_dat import JointBlockStep
    from enjade.model.joint_state import JointAlgo
    from enjade.model.rigid import RigidBodySystemAlgo
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import AssemblyData, IntegrationData
    from enjade.contact.data import ContactHistoryData
    from enjade.model.joint_state import JointData
    from enjade.solver.pcg_step import PCGAlgo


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
    old_q_offset: int
    dt: float
    work: gpu.Tensor
    quadrature: gpu.Tensor
    call_terms: Callable[[], None] | None
    call_finish: Callable[..., None]

    def __init__(self, model, assembly, direction, mesh_contacts=False,
                 integration=None, history=None, inputs=None, plane=None, body=None,
                 joints=None, local=None, dt=None, contact_compliance=None, contact_tangent_compliance=None, contact_area_weight=None, integral=False, concurrent_batches=1):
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
        if model.soft_vertex_count:
            if model.contact.reference_area or self.assembly.is_mpm:
                raise ValueError(
                    "Trial line search does not support reference-area or dependent grid contact"
                )
        elif pure_rigid_mesh:
            if model.contact.reference_area or any(
                b.mode != BodyMode.DYNAMIC for b in model.bodies
            ):
                raise ValueError(
                    "Rigid mesh line search requires dynamic bodies and no reference-area contact"
                )
        elif not self.affine:
            self._validate_rigid(model, mesh_contacts)
        self.dtype = (
            "float32"
            if self.affine or pure_rigid_mesh or not model.soft_vertex_count
            else "float64"
        )
        self.stats = gpu.zeros((self.integration.positions.shape[0], 8), dtype=self.dtype)
        if model.soft_vertex_count or self.affine or pure_rigid_mesh:
            self._local(model, local, dt, pure_rigid_mesh, integral, concurrent_batches)
        else:
            self._rigid()

    def _local(self, model, local, dt, pure_rigid_mesh, integral, concurrent_batches):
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
        from ._schedule.policy import MeshBudget

        contact_blocks = 128
        blocks = (vector_tasks + 127) // 128 + (planes * n + 31) // 32 + contact_blocks
        # Share the device with concurrent worlds. Splitting trades repeated
        # row loads for more parallel evaluation of independent trial lengths.
        budget = MeshBudget.device(gpu.device_properties(self.direction.device), concurrent_batches)
        split = not mixed and not integral and 3 * contact_blocks <= budget.share
        self.work = gpu.empty((blocks, 19 if integral else 10), dtype=self.dtype)
        if integral:
            self.quadrature = gpu.tensor(GAUSS, dtype="float32")
        self.old_q_offset = int(local.layout[Field.old_q])
        has_joints = bool(self.affine and model.joints)
        if dt is None:
            raise ValueError("Local line search requires the initial time step")
        self.dt = float(dt)
        native = programs().solver.soft_linesearch
        dofs = self.assembly.body_dofs if mixed else 6
        assert self.history is not None and self.inputs is not None
        assert self.contact_area_weight is not None and self.contact_compliance is not None
        assert self.contact_tangent_compliance is not None
        assert self.plane.compliance is not None and self.plane.tangent_compliance is not None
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
            self.joint_data.control.as_cute(2) if has_joints and self.joint_data is not None else None,
            self.joint_data.frames.as_cute(3) if has_joints and self.joint_data is not None else None,
            self.joint_data.ids.as_cute(1) if has_joints and self.joint_data is not None else None,
            self.joint_data.params.as_cute(2) if has_joints and self.joint_data is not None else None,
            self.joint_data.response.as_cute(2) if has_joints and self.joint_data is not None else None,
            self.plane.active.as_cute(2),
            self.plane.compliance.as_cute(2),
            self.plane.depth.as_cute(2),
            self.plane.state.as_cute(3),
            self.plane.table.as_cute(2),
            self.plane.tangent_compliance.as_cute(3),
            self.quadrature.as_cute(1) if integral else None,
        )

        def bind(work):
            evaluate = gpu.BoundLaunch(*terms, work.as_cute(1), self.dt)
            finish = gpu.BoundLaunch(
                native.finish(mixed, dofs, pure_rigid_mesh, integral),
                self.assembly.displacement.as_cute(2) if mixed else None,
                self.direction.as_cute(1), self.stats.as_cute(1), work.as_cute(1),
                self.assembly.solver_soft,
            )
            def search():
                evaluate()
                finish()
            return search

        self.call_terms = None
        # Preserve the original quadrature reduction order.
        self.call_finish = bind(self.work) if integral else gpu.by_contact_count(self.integration.status,
            lambda jobs: bind(self.work[:blocks - contact_blocks + jobs]), contact_blocks, rows_per_block=16)

    def _validate_rigid(self, model, mesh_contacts):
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
                or len(b.points) != sum(s.plane_samples() for s in b.primitives)
                for b in model.bodies
            )
            or any(j.kind != JointKind.REVOLUTE or j.parent < 0 for j in model.joints)
            or any(
                s.kind not in (PrimitiveKind.SPHERE, PrimitiveKind.CAPSULE)
                for b in model.bodies
                for s in b.primitives
            )
        ):
            raise ValueError(
                "Rigid line search requires floating bodies with revolute joints, at most 32 bodies/64 analytic plane routes, and no soft, mesh or self contact"
            )

    def _rigid(self):
        self.quadrature = gpu.tensor(GAUSS, dtype="float32")
        self.call_terms = None
        if self.body is None or self.joint_data is None:
            raise ValueError("Rigid line search requires body and joint state")
        native = programs().solver.soft_linesearch

        def finish():
            assert self.body is not None and self.joint_data is not None
            assert self.body.prior is not None
            assert self.plane.compliance is not None and self.plane.tangent_compliance is not None
            native.rigid_linesearch(
                self.assembly.displacement.as_cute(2),
                self.assembly.rhs.as_cute(0),
                self.body.inertia.as_cute(2),
                self.body.params.as_cute(2),
                self.body.prior.as_cute(2),
                self.body.trial.as_cute(2),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.joint_data.control.as_cute(2),
                self.joint_data.frames.as_cute(3),
                self.joint_data.ids.as_cute(1),
                self.joint_data.params.as_cute(2),
                self.joint_data.response.as_cute(2),
                self.plane.active.as_cute(2),
                self.plane.compliance.as_cute(2),
                self.plane.depth.as_cute(2),
                self.plane.state.as_cute(3),
                self.plane.table.as_cute(2),
                self.plane.tangent_compliance.as_cute(3),
                self.quadrature.as_cute(1),
                self.stats.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        self.call_finish = finish

    def __call__(self):
        if self.call_terms is not None:
            self.call_terms()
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


class DualStateSolve:
    integration: IntegrationData[gpu.Tensor]
    plane_table: gpu.Tensor
    plane_count: int
    body_transition: RigidBodySystemAlgo | None
    pcg: PCGAlgo
    assembly: AssemblyAlgo | MPMAssemblyAlgo
    local: CompactLocalAlgo
    plane: PlaneStoreAlgo
    contact: ContactAlgo
    contact_trial_pose: gpu.Tensor
    joint: JointAlgo | None
    complete: VertexCompleteAlgo
    rigid_data: RigidBodyStateData | None
    assembly_body: RigidBodyStateData
    diagnostic: gpu.Tensor
    dat: DATRefinementAlgo
    joint_acceptance: JointBlockStep | None
    linesearch: TrialLineSearchAlgo | None
    parallel_prepare: bool = False
    overlap_bulk: bool = False
    outer_finish_call: Callable[[], object] | None
    states: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    transitions: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    incidence_calls: tuple[Callable[[], object], ...]
    refresh_calls: list[tuple[Callable[[], object], ...]]
    publication: list[tuple[Callable[[], object], ...]]
    before_outer: tuple[Callable[[], object], ...]
    dual_calls: tuple[Callable[[], object], ...]
    finalizers: tuple[Callable[[], object], ...]

    def __init__(
        self,
        integration,
        pcg,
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
        fb_kernels=None,
    ):
        if assembly is None or local is None or plane is None or contact is None:
            raise ValueError("DualStateSolve requires assembly, local, plane and contact state")
        diagnostic = assembly.data.diagnostic
        self.integration = integration
        self.plane_table = plane.data.table
        self.plane_count = plane.planes
        self.refinement = None
        self.parallel_prepare = bool(
            hybrid_dat and joint_dat and joint is not None and body is not None
            and body.body_dofs == 12 and len(body.data.chunks) and not assembly.data.is_mpm
            and contact.search_pages.world.contact_schedule is not None
        )
        self.body_transition = body
        self.pcg = pcg
        self.assembly = assembly
        self.joint = joint
        self.local = local
        self.plane = plane
        self.contact = contact
        self.assembly_body = self.assembly.body
        self.diagnostic = diagnostic
        self.rigid_data = body.data if body is not None else None
        self._sweep_counter = gpu.empty(1, dtype=gpu.int32)
        self._sweep_stream = gpu.Stream()
        self._prepare_stream = gpu.Stream()

        local = self.local
        w = contact.search_pages.world
        self.integration.trial = self.integration.positions.clone()
        self.integration.anchor = self.integration.positions.clone()
        native = programs().solver.dual_state_local_pcg
        state_args = (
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
        self.states = {
            phase: (gpu.BoundLaunch(native.dual_state(phase.value, 128), *state_args),)
            if self.integration.positions.numel()
            else ()
            for phase in TransitionPhase
        }
        self.point_publish = ()
        spatial_points = hybrid_dat and not joint_dat
        if point_dat or spatial_points:
            moving = any(b.mode != "static" for b in w.model.bodies)
            if not w.model.soft_vertex_count or w.model.mpm is not None or (moving and not joint_dat):
                raise ValueError("Point DAT requires mesh points with independent motion or articulated affine bodies")
            if w.model.analytic_collision or w.model.data.dat_group is not None:
                raise ValueError("Point DAT requires ungrouped mesh points")
            # Point projection and the final spatial LP both apply the plane cap.
            self.point_publish = (gpu.BoundLaunch(
                native.dual_state(TransitionPhase.ANCHOR_ACCEPT.value, 128),
                *state_args[:-1], self.plane_table[:, :0].as_cute(2)),)
        self.transitions = dict(self.states)
        if self.body_transition is not None:
            bodies = self.body_transition
            bodies.bind_surfaces()
            threads = 1 << (
                (max(32, (w.n + 31) // 32 * 32 + bodies.count) - 1).bit_length()
            )
            inline_surface = (
                bodies.body_dofs == 6
                and threads
                <= gpu.device_properties(
                    self.integration.positions.device
                ).max_threads_per_block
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
                if inline:
                    assert bodies.data.points is not None
                    return (
                        bodies.assembly.displacement.as_cute(2),
                        bodies.data.anchor.as_cute(2),
                        bodies.data.committed.as_cute(2),
                        bodies.data.curve.as_cute(2),
                        bodies.data.factor.as_cute(1),
                        bodies.data.force.as_cute(2),
                        bodies.data.inertia.as_cute(2),
                        bodies.data.mode.as_cute(0),
                        bodies.data.motion.as_cute(2),
                        bodies.data.params.as_cute(2),
                        bodies.data.points.as_cute(2),
                        bodies.data.prior.as_cute(2),
                        bodies.data.rdot.as_cute(3),
                        bodies.data.target.as_cute(2),
                        bodies.data.trial.as_cute(2),
                        bodies.data.velocity.as_cute(2),
                        *state, threads,
                    )
                else:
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
                        *state,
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
                # The 6D commit kernel exceeds the register limit above 512 threads.
                inline = inline_surface and (mode != TransitionPhase.COMMIT or threads <= 512)
                kernel = native.dual_transition(mode.value) if inline else native.parallel_transition(mode.value, bodies.body_dofs)
                calls = (gpu.BoundLaunch.from_arguments(kernel, lambda inline=inline: transition_args(inline)),)
                if not inline_surface and mode != TransitionPhase.COMMIT:
                    calls += surface_calls
                self.transitions[mode] = calls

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
        contact.bind(self.assembly.call_retire, fb_kernels)
        from enjade.contact.runtime import ContactRecoveryAlgo
        self.contact_recovery = ContactRecoveryAlgo(contact, self.assembly.data, contact.body, fb_kernels)
        self.contact_trial_pose = contact.trial_pose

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
                final_rows=final_rows,
            )
            if not hybrid_dat:
                from ._hybrid_dat import bind_local_jacobi
                bind_local_jacobi(self.joint_acceptance, w.model)
        self.point_calls = ()
        if point_dat:
            scratch = self.joint_acceptance.row_storage if self.joint_acceptance is not None else None
            self.point_calls = self.dat.bind_point_motion(w.model, row_storage=scratch)
        self.linesearch = None

        # The contact list belongs to the accepted geometry. Incidence
        # uses its published IDs while material uses the aligned trial.
        self.incidence_calls = (self.assembly.refresh if contact.mesh_contacts else ()) + (
            (self.contact.area_call,) if self.contact.area_enabled else ()
        )
        self.overlap_bulk = bool(
            self.dat.empty_refresh is None and contact.mesh_contacts
            and self.assembly.data.soft and not self.assembly.data.is_mpm
        )
        self.refresh_calls = []
        self.publication = []
        for first in (0, 1):
            publish = ()
            if self.dat.empty_refresh is not None:
                stages = (self.dat.empty_refresh,)
            else:
                stages = contact.geometry_calls[first]
                publish = contact.publication_calls[first]
                if not self.overlap_bulk:
                    stages += publish
                    publish = ()
            self.refresh_calls.append(stages + self.states[TransitionPhase.TRIAL_BIND])
            self.publication.append(publish)
        self.final_accept = None
        self._first_outer_differs = any(
            calls[0] != calls[1] for calls in (self.refresh_calls, self.publication, contact.response_calls)
        )
        self.before_outer = (
            self.transitions[TransitionPhase.ANCHOR_BIND]
            if self.outer_finish_call is not None
            else self.body_transition.curve_calls
            if self.body_transition is not None
            else ()
        )
        self.dual_calls = (
            (self.outer_finish_call,)
            if self.outer_finish_call is not None
            else (
                self.plane.data.counts.zero_,
                self.complete.anchor_complete,
                self.contact.finish,
            )
        )

        self.finalizers = ((self.complete.call_health,) if self.integration.positions.numel() else ()) + (
            (self.plane.call_plane_count,)
            if self.plane.planes
            else ()
        )

    def prepare_outer(self, first):
        self.refresh_outer(first)
        self.assemble_outer(first)

    def _prepare_affine(self):
        self.joint.prepare()
        self.body_transition.call_bulk()

    def _refresh_contacts(self, first):
        for stage in self.refresh_calls[first]:
            stage()

    def _publish_and_index(self, first):
        if self.overlap_bulk:
            for stage in self.publication[first]:
                stage()
        for stage in self.incidence_calls:
            stage()

    def _initialize_solve(self):
        self.pcg.initialize()
        if self.joint is not None:
            self.joint.prepare()

    def refresh_outer(self, first):
        if self.refinement is not None:
            # Snapshot the complete topology before reusing it.
            self._refresh_contacts(first)
            self._publish_and_index(first)
            return
        if self.parallel_prepare:
            self.pcg.initialize()
            gpu.independent(self._prepare_affine, lambda: self._refresh_contacts(first))
        else:
            self._refresh_contacts(first)

        if self.overlap_bulk:
            if not self.parallel_prepare:
                self._initialize_solve()
            # Publication uses the old frame and cached witnesses. Material
            # terms read the trial. Finish both under the same sweep index.
            gpu.independent(lambda: self._publish_and_index(first), self.assembly.prepare_bulk)

    def assemble_outer(self, first):
        parallel = self.parallel_prepare and self.refinement is None
        if self.refinement is not None:
            self._initialize_solve()
            self.refinement.bulk()
        else:
            if not self.overlap_bulk:
                if not parallel:
                    self._initialize_solve()
                self._publish_and_index(first)
                self.assembly.prepare_bulk()
            if self.body_transition is not None and not parallel:
                self.body_transition.call_bulk()
                if self.assembly.data.is_mpm:
                    from enjade.model.mpm_step import MPMAssemblyAlgo
                    assert isinstance(self.assembly, MPMAssemblyAlgo)
                    self.assembly.compact_body_bulk()

        responses = self.contact.response_calls[first]
        if self.overlap_bulk and (self.body_transition is None or parallel):
            self.assembly(parallel_body=self.body_transition, response_calls=responses)
            return
        for response in responses:
            response()
        if parallel:
            self.assembly(parallel_body=self.body_transition)
        else:
            if self.body_transition is not None:
                self.body_transition.initialize()
            self.assembly()

    def _reset_predictor(self, first):
        if self.contact.predictor_flags is not None:
            self.contact.predictor_flags.zero_()
        if first and self.contact.plane_flags is not None:
            self.contact.plane_flags.zero_()

    def solve_outer(self, accept=None):
        self._reset_predictor(False)
        self.pcg.solve()
        if self.assembly.data.is_mpm:
            from enjade.model.mpm_step import MPMAssemblyAlgo
            if not isinstance(self.assembly, MPMAssemblyAlgo):
                raise RuntimeError("MPM solve requires MPM assembly")
            self.assembly.finish_solve()
        if accept is None:
            self.finish_outer()
        else:
            self.finish_outer(accept)

    def bind_anchor_search(self, reset, *, paged_only=False):
        """Search from the accepted anchor without advancing it to the inertial trial."""
        for stage in self.transitions[TransitionPhase.ANCHOR_BIND]:
            stage()
        if self.body_transition is not None:
            start = self.dat.search_data.world.model.soft_vertex_count
            self.integration.displacement[:, start:].copy_(self.dat.body.curve[:, start:, :3])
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
        self._reset_predictor(True)
        if self.assembly.data.is_mpm:
            from enjade.model.mpm_step import MPMAssemblyAlgo
            if not isinstance(self.assembly, MPMAssemblyAlgo):
                raise RuntimeError("MPM transfer requires MPM assembly")
            for stage in self.assembly.transfer_in:
                stage()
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

    def begin_cloth_training_frame(self, *, search=True):
        """Initialize the cloth frame, optionally building VT/EE coverage."""
        if (self.assembly.data.is_mpm or self.body_transition is not None
                or self.joint is not None or self.refinement is not None
                or self.final_accept is not None or self.linesearch is not None):
            raise ValueError("Direct cloth training requires the cloth-only solver with line search disabled")
        self._prepare_frame()
        if search:
            self.bind_anchor_search(True)

    outer_exit = None

    def advance(self, sweeps):
        if self.outer_exit and sweeps > 2:
            return self.outer_exit(self, sweeps)
        self.begin_frame()
        repeated = sweeps if self.final_accept is None else sweeps - 1
        if self.refinement is not None:
            for outer in range(repeated):
                self.refinement.prepare(outer, int(outer == 0))
                self.solve_outer()
        elif repeated > 2 and gpu.is_current_stream_capturing():
            separate_first = self._first_outer_differs
            # Refresh before the first solve and only between subsequent solves.
            if separate_first:
                self.refresh_outer(1)
            counter = self._sweep_counter.cute_pointer
            fixed_sweeps = programs().solver.run.fixed_sweeps

            def control(count, handle, next_prepare=0):
                fixed_sweeps(counter, count, handle, next_prepare, gpu.current_stream().native_handle)

            with gpu.conditional(
                gpu.ConditionalMode.WHILE, self._sweep_stream,
                lambda handle: control(repeated, handle),
            ) as handle:
                if not separate_first:
                    self.refresh_outer(0)
                self.assemble_outer(0)
                self.solve_outer()
                if separate_first:
                    with gpu.conditional(
                        gpu.ConditionalMode.IF, self._prepare_stream,
                        lambda following: control(0, handle, following),
                    ):
                        self.refresh_outer(0)
                else:
                    control(0, handle)
        else:
            for outer in range(repeated):
                self.prepare_outer(int(outer == 0))
                self.solve_outer()
        if self.final_accept is not None:
            self.prepare_outer(int(repeated == 0))
            self.solve_outer(self.final_accept)
        self.commit_frame()

    def commit_frame(self):
        for stage in self.transitions[TransitionPhase.COMMIT]:
            stage()
        if self.joint is not None:
            self.joint.commit()
        for stage in self.finalizers:
            stage()
        if self.assembly.data.is_mpm:
            from enjade.model.mpm_step import MPMAssemblyAlgo
            if not isinstance(self.assembly, MPMAssemblyAlgo):
                raise RuntimeError("MPM transfer requires MPM assembly")
            for stage in self.assembly.transfer_out:
                stage()

    def accept(self, reset):
        if self.joint_acceptance is not None:
            joint = self.joint_acceptance
            for stage in self.states[TransitionPhase.ANCHOR_BIND]:
                stage()
            joint.call_path()
            if joint.has_coverage:
                joint.coverage_kernel()
                self.dat.advance(reset)
            joint.rows_kernel()
            joint.solve()
            if joint.has_coverage:
                publish = self.states[TransitionPhase.ANCHOR_ACCEPT]
                if self.point_calls and not reset:
                    for stage in self.point_calls:
                        stage()
                    publish = self.point_publish
                for stage in publish:
                    stage()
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
        self.dat.advance(reset)
        publish = self.transitions[TransitionPhase.ANCHOR_ACCEPT]
        if self.point_calls and not reset:
            for stage in self.point_calls:
                stage()
            publish = self.point_publish
        for stage in publish:
            stage()
        if self.refinement is not None:
            self.refinement.restart_trial()

    def finish_outer(self, accept=None):
        if self.linesearch is not None:
            self.linesearch()
        for recover in self.contact_recovery.calls:
            recover()
        for stage in self.transitions[TransitionPhase.TRIAL]:
            stage()
        if self.joint is not None:
            self.joint.dual()
        for stage in self.dual_calls:
            stage()
        (self.accept if accept is None else accept)(False)
