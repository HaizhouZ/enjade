"""Runtime solver state and scheduling."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.runtime_dat import DATRefinementAlgo
from vertex_lab.model.data import TransitionPhase
from vertex_lab.model.body_model import BodyMode
from vertex_lab.model.joints import JointKind
from vertex_lab.model.primitive import PrimitiveKind


if TYPE_CHECKING:
    from tvm.tirx import Buffer, Var
    from vertex_lab.assembly.bsr.step import AssemblyAlgo
    from vertex_lab.assembly.local_step import CompactLocalAlgo, CompactLocalData, PlaneStoreAlgo
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.contact.runtime import ContactAlgo
    from vertex_lab.model.joint_dat import JointBlockStep
    from vertex_lab.model.joint_state import JointAlgo
    from vertex_lab.model.rigid import RigidBodySystemAlgo
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.solver.data import AssemblyData, IntegrationData
    from vertex_lab.contact.data import ContactHistoryData
    from vertex_lab.model.joint_state import JointData
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.pcg_step import PCGAlgo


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
    integration: IntegrationData
    assembly: AssemblyData
    history: ContactHistoryData
    contact_compliance: gpu.Tensor
    contact_tangent_compliance: gpu.Tensor
    contact_area_weight: gpu.Tensor
    inputs: gpu.Tensor
    plane: PlaneStateData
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
    call_finish: Callable[[], None]

    def __init__(self, model, assembly, direction, mesh_contacts=False,
                 integration=None, history=None, inputs=None, plane=None, body=None,
                 joints=None, local=None, dt=None, contact_compliance=None, contact_tangent_compliance=None, contact_area_weight=None):
        self.assembly = assembly
        self.integration = integration
        self.history = history
        self.inputs = inputs
        self.contact_compliance = contact_compliance
        self.contact_tangent_compliance = contact_tangent_compliance
        self.contact_area_weight = contact_area_weight
        self.quadrature = gpu.tensor(GAUSS, dtype="float32")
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
            self._local(model, local, dt, pure_rigid_mesh)
        else:
            self._rigid()

    def _local(self, model, local, dt, pure_rigid_mesh=False):
        n = self.assembly.geometry_n
        nodes = self.assembly.soft + (self.assembly.body_dofs // 3) * self.assembly.bodies
        mixed = bool(model.bodies)
        planes = len(model.planes)
        vector_tasks = (
            max(nodes, len(model.bodies) + len(model.joints))
            if self.affine
            else nodes
        )
        blocks = (vector_tasks + 127) // 128 + (planes * n + 31) // 32 + 128
        self.work = gpu.empty((blocks, 19), dtype=self.dtype)
        self.old_q_offset = int(local.layout[Field.old_q])
        has_joints = bool(self.affine and model.joints)
        if has_joints:
            self.dt = dt
        native = programs().solver.soft_linesearch
        dofs = self.assembly.body_dofs if mixed else 6
        self.call_terms = native.bind_kernel_terms(
            self, mixed, dofs, has_joints, pure_rigid_mesh
        )
        self.call_finish = native.bind_kernel_finish(self, mixed, dofs, pure_rigid_mesh)

    def _validate_rigid(self, model, mesh_contacts):
        count = len(model.bodies)
        if (
            not 2 <= count <= 32
            or len(model.joints) != count - 1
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
                "Rigid line search requires a floating revolute tree, at most 32 bodies/64 analytic plane routes, and no soft, mesh or self contact"
            )
        reached = {0}
        for _ in range(count):
            reached.update(j.child for j in model.joints if j.parent in reached)
        if len(reached) != count or len({j.child for j in model.joints}) != count - 1:
            raise ValueError("Rigid line search requires one tree rooted at body 0")

    def _rigid(self):
        # Compile-time quadrature constants, mapped to [0,1]. No online host work.
        self.call_terms = None
        self.call_finish = (
            programs().solver.soft_linesearch.bind_kernel_rigid_linesearch(self)
        )

    def __call__(self):
        if self.call_terms is not None:
            self.call_terms()
        self.call_finish()


class OuterGateAlgo:
    integration: IntegrationData
    assembly: AssemblyData
    history: ContactHistoryData
    plane: PlaneStateData
    body: RigidBodyStateData | None
    joint_data: JointData | None
    tolerances: tuple[float, float, float]
    state: gpu.Tensor
    metrics: gpu.Tensor
    streams: list[gpu.Stream]
    old_q_offset: int
    units_per_meter: float
    call_outer_control: Callable[..., object]
    call_outer_metrics: Callable[[], object]

    def __init__(self, model: Model, assembly: AssemblyData, force_atol=None, torque_atol=None, gap_atol=None, *, integration=None, history=None, plane=None, body=None, joints=None, local=None):
        self.integration = integration
        self.assembly = assembly
        self.history = history
        self.plane = plane
        self.body = body
        self.joint_data = joints if model.joints else None
        self.tolerances = (force_atol, torque_atol, gap_atol)
        self.state = gpu.zeros(
            4, dtype=gpu.int32, device=self.integration.positions.device
        )
        self.metrics = gpu.zeros(
            (self.integration.positions.shape[0], 4), device=self.integration.positions.device
        )
        self.streams = [
            gpu.Stream(target=self.integration.positions.device)
            for _ in range(2)
        ]
        self.old_q_offset = int(local.layout[Field.old_q])
        self.units_per_meter = model.units_per_meter
        programs().solver.outer_gate.bind_outergatealgo(
            self,
            model.analytic_collision,
            bool(model.bodies),
            self.joint_data is not None,
        )


class VertexCompleteAlgo:
    integration: IntegrationData
    plane: PlaneStateData
    local: CompactLocalData
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    body: RigidBodySystemAlgo | None
    prediction: tuple[Callable[[], None], ...]
    prediction_continue: tuple[Callable[[], None], ...]
    prediction_complete: Callable[[], None]
    prediction_complete_continue: Callable[[], None]
    anchor_complete: Callable[[], None]
    call_health: Callable[[], None]

    def __init__(self, integration, local, plane, body, degrees, cursor, swept_prediction):
        self.integration = integration
        self.plane = plane.data
        self.local = local
        self.degrees = degrees
        self.cursor = cursor
        self.body = body
        stages = programs().solver.vertex
        if self.integration.positions.numel():
            self.call_health = stages.bind_kernel_health(self, 256)
        mode = 0 if self.body is None else (12 if self.body.body_dofs == 12 else 1)
        analytic = bool(self.local.layout[Field.shape_geometry])
        predict = stages.bind_kernel_predict_planes(
            self, int(swept_prediction), 256, mode
        )
        self.prediction = (
            *((plane.call_plane_table,) if plane.planes else ()),
            predict,
        )
        self.prediction_continue = (
            *((plane.call_plane_table,) if plane.planes else ()),
            stages.bind_kernel_predict_planes(self, int(swept_prediction), 256, mode, True),
        )
        self.prediction_complete = stages.bind_kernel_vertex_complete(
            self, True, 128, analytic, mode
        )
        self.prediction_complete_continue = stages.bind_kernel_vertex_complete(
            self, 2, 128, analytic, mode
        )
        self.anchor_complete = stages.bind_kernel_vertex_complete(
            self, False, 128, analytic, mode
        )


class DualStateSolve:
    integration: IntegrationData
    plane_table: gpu.Tensor | Buffer
    plane_count: int | Var
    body_transition: RigidBodySystemAlgo | None
    pcg: PCGAlgo
    assembly: AssemblyAlgo
    local: CompactLocalAlgo
    plane: PlaneStoreAlgo
    contact: ContactAlgo
    contact_trial_pose: gpu.Tensor | Buffer
    joint: JointAlgo | None
    complete: VertexCompleteAlgo
    rigid_data: RigidBodyStateData | None
    assembly_body: RigidBodyStateData
    diagnostic: gpu.Tensor | Buffer
    dat: DATRefinementAlgo
    joint_acceptance: JointBlockStep | None
    linesearch: TrialLineSearchAlgo | None
    outer_gate: OuterGateAlgo | None
    outer_finish_call: Callable[[], object] | None
    states: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    transitions: dict[TransitionPhase, tuple[Callable[[], object], ...]]
    refresh_calls: tuple[tuple[Callable[[], object], ...], ...]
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
        joint_dat=False,
        dat_max_passes=2,
    ):
        self.integration = integration
        self.plane_table = plane.data.table
        self.plane_count = plane.planes
        self.body_transition = body
        self.pcg = pcg
        self.assembly = assembly
        self.joint = joint
        self.local = local
        self.plane = plane
        self.contact = contact
        self.assembly_body = self.assembly.body
        self.diagnostic = self.assembly.data.diagnostic
        self.rigid_data = body.data if body is not None else None
        self.outer_gate = None

        local = self.local
        w = contact.search_pages.world
        self.integration.trial = self.integration.positions.clone()
        self.integration.anchor = self.integration.positions.clone()
        native = programs().solver.dual_state_local_pcg
        self.states = {
            phase: (native.bind_kernel_dual_state(self, phase.value, 128),)
            if self.integration.positions.numel()
            else ()
            for phase in TransitionPhase
        }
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
            for mode, surface_calls in (
                (TransitionPhase.TRIAL, bodies.trial_calls),
                (TransitionPhase.ANCHOR_BIND, bodies.curve_calls),
                (TransitionPhase.ANCHOR_ACCEPT, bodies.anchor_calls),
                (TransitionPhase.COMMIT, ()),
            ):
                if not self.integration.positions.numel():
                    self.transitions[mode] = (bodies.states[mode.value],)
                    continue
                calls = (
                    native.bind_kernel_dual_transition(self, mode.value, threads)
                    if inline_surface
                    else native.bind_kernel_parallel_transition(
                        self, mode.value, bodies.body_dofs
                    ),
                )
                if not inline_surface and mode != TransitionPhase.COMMIT:
                    calls += surface_calls
                self.transitions[mode] = calls
    
        self.complete = VertexCompleteAlgo(
            self.integration, local.data, plane, body,
            self.assembly.vertex_degrees, self.assembly.cursor,
            w.model.contact.swept_prediction,
        )

        contact.assembly_data = self.assembly.data
        if body is not None:
            contact.body = body.data
        self.dat = DATRefinementAlgo(contact, passes=dat_max_passes, joint=joint_dat)
        contact.bind(self.assembly.call_retire)
        from vertex_lab.contact.runtime import ContactRecoveryAlgo
        self.contact_recovery = ContactRecoveryAlgo(contact, self.assembly.data, contact.body)
        self.contact_trial_pose = contact.trial_pose

        self.outer_finish_call = None
        threads = 1 << (max(32, w.n) - 1).bit_length()
        device = gpu.device_properties(self.integration.positions.device)
        if (
            threads <= device.max_threads_per_block
            and 12 * w.n <= device.shared_memory_per_block
        ):
            analytic = bool(local.data.layout[Field.shape_geometry])
            self.outer_finish_call = (
                programs().solver.dual_state_local_pcg.bind_kernel_outer_finish(
                    self,
                    threads,
                    analytic,
                    analytic and self.body_transition is not None,
                )
            )

        self.joint_acceptance = None
        if joint_dat:
            from vertex_lab.model.joint_dat import JointBlockStep

            if body is None or body.joint_data is None:
                raise ValueError("Joint DAT requires rigid bodies with joints")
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
            )
        self.linesearch = None

        self.refresh_calls = tuple(
            (
                (self.dat.empty_refresh,)
                if self.dat.empty_refresh is not None
                else self.contact.refresh_calls[first]
            )
            + (self.assembly.refresh if contact.mesh_contacts else ())
            + (
                (self.contact.area_call,)
                if self.contact.area_enabled
                else ()
            )
            + self.states[TransitionPhase.TRIAL_BIND]
            for first in (0, 1)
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
        for stage in self.refresh_calls[first]:
            stage()
        self.pcg.initialize()
        if self.joint is not None:
            self.joint.prepare()
        if self.assembly.data.normal_form:
            self.assembly.prepare_bulk()
            if self.body_transition is not None:
                self.body_transition.call_bulk()
            for response in self.contact.response_calls[first]:
                response()
        if self.body_transition is not None:
            self.body_transition.initialize()
        self.assembly()

    def solve_outer(self):
        self.pcg.solve()
        if self.assembly.data.is_mpm:
            self.assembly.finish_solve()
        self.finish_outer()

    def remaining_outer(self, maximum):
        gate = self.outer_gate
        if maximum <= 1:
            gate.call_outer_control(0, maximum, 0)
            return
        if not gpu.is_current_stream_capturing():
            gate.call_outer_control(0, maximum, 0)
            for _ in range(1, maximum):
                self.prepare_outer(0)
                gate.call_outer_metrics()
                gate.call_outer_control(1, maximum, 0)
                active = bool(gate.state[0].item())
                if active:
                    self.solve_outer()
                gate.call_outer_control(2, maximum, 0)
                if not active:
                    break
            return
        with gpu.conditional(
            gpu.ConditionalMode.WHILE,
            gate.streams[0],
            lambda h: gate.call_outer_control(0, maximum, h),
        ) as loop:
            self.prepare_outer(0)
            gate.call_outer_metrics()
            with gpu.conditional(
                gpu.ConditionalMode.IF,
                gate.streams[1],
                lambda h: gate.call_outer_control(1, maximum, h),
            ):
                self.solve_outer()
            gate.call_outer_control(2, maximum, loop)

    def advance(self, sweeps, initial_dat=True):
        if self.assembly.data.is_mpm:
            for stage in self.assembly.transfer_in:
                stage()
        if initial_dat:
            self.pcg.history.zero_()
        self.integration.anchor.copy_(self.integration.positions)
        if self.body_transition is not None:
            self.assembly.data.diagnostic.zero_()
        if self.joint is not None:
            (self.joint.begin if initial_dat else self.joint.begin_continue)()
        for stage in (self.complete.prediction if initial_dat else self.complete.prediction_continue):
            stage()
        if self.local.call_prior is not None:
            self.local.call_prior()
        if self.body_transition is not None:
            for stage in self.body_transition.trial_calls:
                stage()
        self.plane.data.counts.zero_()
        if self.integration.positions.numel():
            (self.complete.prediction_complete if initial_dat else self.complete.prediction_complete_continue)()
        if initial_dat:
            self.integration.trial.copy_(self.integration.positions)
        if initial_dat:
            self.accept(True)
        else:
            for stage in self.transitions[TransitionPhase.ANCHOR_BIND]:
                stage()
        if self.outer_gate is not None:
            self.prepare_outer(int(initial_dat))
            self.solve_outer()
            self.remaining_outer(sweeps)
        else:
            for outer in range(sweeps):
                self.prepare_outer(int(initial_dat and outer == 0))
                self.solve_outer()
        for stage in self.transitions[TransitionPhase.COMMIT]:
            stage()
        if self.joint is not None:
            self.joint.commit()
        for stage in self.finalizers:
            stage()
        if self.assembly.data.is_mpm:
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
                for stage in self.states[TransitionPhase.ANCHOR_ACCEPT]:
                    stage()
            joint.call_publish()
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
        for stage in self.transitions[TransitionPhase.ANCHOR_ACCEPT]:
            stage()

    def finish_outer(self):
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
        self.accept(False)
