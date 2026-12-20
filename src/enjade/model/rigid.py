"""Runtime rigid-body algorithms and device state ownership."""
from __future__ import annotations

import numpy as np
import cuda.bindings.driver as cuda
from collections.abc import Callable
from typing import TYPE_CHECKING
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.contact.data import ContactSites
from enjade.model.data import BodyPhase, SurfacePhase
from enjade.model.body_model import BodyMode
from enjade.model.mesh import gather, tensor
from enjade.model.rigid_data import RigidBodyStateData

if TYPE_CHECKING:
    from enjade.model.joint_state import JointData

class RigidBodySystemAlgo:
    call_bulk: Callable[[], None]
    reduce: Callable[[], object]
    body_dofs: int
    data: RigidBodyStateData[gpu.Tensor]
    joint_data: JointData[gpu.Tensor] | None
    def initialize_batch(self, batch):
        self.integration = batch.integration
        self.history = batch.contact_history
        self.contact_inputs = batch.contact_inputs
        self.plane_data = batch.plane_data
        self.world_models = batch.worlds
        self.rigid_geometry_cache = batch.rigid_geometry_cache
        model = batch.worlds[0].model
        self.worlds, self.count = batch.size, len(model.bodies)
        self.soft_n, self.geometry_n = model.soft_vertex_count, len(model.rest)
        self.planes = len(model.planes)
        self.analytic = model.analytic_collision
        mode_ids = {BodyMode.DYNAMIC: 0, BodyMode.KINEMATIC: 1, BodyMode.STATIC: 2}
        self.data.mode = gpu.tensor(
            [mode_ids[body.mode] for body in model.bodies], dtype=gpu.int32
        )
        self.data.force = gpu.zeros((self.worlds, self.count, 3), dtype="float32")
        self.allocate_surface()
        del self.rigid_geometry_cache

    def initial_poses(self):
        bodies = self.world_models[0].model.bodies
        return gpu.tensor(
            [[np.r_[body.translation, body.quaternion] for body in bodies]],
            dtype=gpu.float32,
        )

    def allocate_surface(self):
        model = self.world_models[0].model
        points = tuple(body.points for body in model.bodies)
        key = self.world_models[0].input_key
        cached = None
        if self.worlds == 1 and key in self.rigid_geometry_cache:
            for saved, device_points, device_ranges in self.rigid_geometry_cache[key]:
                if len(saved) == len(points) and all(
                    a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
                    for a, b in zip(saved, points)
                ):
                    cached = device_points, device_ranges
                    break
        if cached is None:
            device_points = gpu.tensor(
                np.stack(
                    [np.concatenate([b.points for b in w.model.bodies]) for w in self.world_models],
                    axis=-1,
                ),
                dtype="float32",
            )
            ranges = [0]
            for body in model.bodies:
                ranges.append(ranges[-1] + len(body.points))
            device_ranges = gpu.tensor(ranges, dtype="int32")
            cached = device_points, device_ranges
            if self.worlds == 1:
                if key not in self.rigid_geometry_cache:
                    self.rigid_geometry_cache[key] = []
                self.rigid_geometry_cache[key].append(
                    (tuple(p.copy() for p in points), device_points, device_ranges)
                )
        self.data.points, self.data.ranges = cached
        chunks = self.geometry_n - self.soft_n
        self.data.chunks = gpu.empty((chunks, 3), dtype="int32")
        allocate = gpu.zeros if self.body_dofs == 6 else gpu.empty
        # Body kernels only write rigid vertices; soft vertices need zero curvature.
        self.data.curve = gpu.zeros((self.worlds, self.geometry_n, 5))
        self.data.plane_tangent = gpu.zeros(
            (
                self.worlds,
                chunks if self.planes else 1,
                6 * max(1, self.planes) if model.analytic_collision else 6,
            )
        )
        self.data.inverse = allocate(
            (self.count, self.body_dofs, self.body_dofs, self.worlds)
        )

    def attach(self):
        sites = ContactSites.shared(self.world_models)
        if sites is not None:
            self.data.chunks = gather(self.data.chunks, sites.slots)
        # Affine systems reduce directly by contact slot. The six-DOF
        # matrix assembly reads partials by the original geometry index.
        if self.body_dofs == 12:
            self.contact_ranges = self.data.ranges if sites is None else sites.ranges
            self.data.partial = gpu.empty((self.worlds, len(self.data.chunks), 90))
        else:
            self.data.partial = gpu.zeros((self.worlds, self.geometry_n - self.soft_n, 27))
        self.joint_data = None
        for index, world in enumerate(self.world_models):
            world.body_dofs = self.body_dofs
            world.body_pose = self.data.committed[index]
            world.body_target = self.data.target[index]
            world.body_trial = self.data.trial[index]
            world.body_anchor = self.data.anchor[index]
            world.body_force = self.data.force[index]
            world.body_velocity = self.data.velocity[index]
            world.body_attached = True
            if self.body_dofs == 6:
                world.body_rotation_rate = self.data.rdot[index]
        del self.world_models

    def bind_assembly(self, assembly):
        self.assembly = assembly
        native = programs().model
        self.states = {}
        data = self.data
        integration = self.integration
        for phase in (
            BodyPhase.BEGIN,
            BodyPhase.TRIAL,
            BodyPhase.MOTION,
            BodyPhase.ANCHOR,
            BodyPhase.COMMIT,
        ):
            if self.body_dofs == 6:
                def invoke(mode=phase.value):
                    d, state = data, integration
                    assert d.prior is not None
                    native.body.body_state(mode)(
                        d.committed.as_cute(2), d.prior.as_cute(2), d.anchor.as_cute(2), d.trial.as_cute(2),
                        d.target.as_cute(2), d.inertia.as_cute(2), d.velocity.as_cute(2), d.force.as_cute(2),
                        d.params.as_cute(2), d.rdot.as_cute(3), d.mode.as_cute(0), d.factor.as_cute(1),
                        d.motion.as_cute(2), state.integers.as_cute(1), state.scalars.as_cute(1),
                        state.status.as_cute(1), state.gravity.as_cute(1), assembly.displacement.as_cute(2),
                        assembly.diagnostic.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                self.states[phase.value] = invoke
            else:
                def invoke_affine(mode=phase.value):
                    d, state = data, integration
                    assert d.prior is not None
                    native.affine.state(mode)(
                        d.committed.as_cute(2),
                        d.prior.as_cute(2),
                        d.anchor.as_cute(2),
                        d.trial.as_cute(2),
                        d.target.as_cute(2),
                        d.velocity.as_cute(2),
                        d.inertia.as_cute(2),
                        d.force.as_cute(2),
                        d.parameters.as_cute(2),
                        d.mode.as_cute(0),
                        d.basis.as_cute(3),
                        d.factor.as_cute(1),
                        d.motion.as_cute(2),
                        state.integers.as_cute(1),
                        state.scalars.as_cute(1),
                        state.status.as_cute(1),
                        state.gravity.as_cute(1),
                        assembly.displacement.as_cute(2),
                        assembly.diagnostic.as_cute(1),
                        cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                self.states[phase.value] = invoke_affine

    def initialize(self):
        if len(self.data.chunks):
            self.assemble_contact()
        self.reduce()

    def bind_surfaces(self):
        native = programs().model
        data = self.data
        integration = self.integration
        history = self.history
        plane_data = self.plane_data
        contact_inputs = self.contact_inputs
        assembly = self.assembly
        analytic = self.analytic
        body_dofs = self.body_dofs
        def contact_args():
            d, state, plane = data, integration, plane_data
            assert d.prior is not None and d.points is not None
            return (
                history.ids.as_cute(2), history.weights.as_cute(2), history.data.as_cute(2),
                contact_inputs.as_cute(2), assembly.contact_sources.as_cute(1),
                state.integers.as_cute(1), state.positions.as_cute(2), d.trial.as_cute(2), d.points.as_cute(2),
                state.scalars.as_cute(1), d.plane_tangent.as_cute(2), d.prior.as_cute(2), plane.table.as_cute(2),
                plane.active.as_cute(2), plane.state.as_cute(3), plane.depth.as_cute(2),
                plane.compliance.as_cute(2), plane.tangent_compliance.as_cute(3), d.chunks.as_cute(1),
                assembly.contact_ends.as_cute(1), d.partial.as_cute(2),
            )
        self.assemble_contact = gpu.BoundLaunch.from_arguments(
            native.body.body_chunks(analytic, body_dofs), contact_args
        )
        if self.geometry_n:
            def surface_call(phase):
                def arguments():
                    assert data.points is not None
                    pose = data.trial if phase == SurfacePhase.TRIAL else data.anchor
                    output = integration.trial if phase == SurfacePhase.TRIAL else integration.anchor
                    return (
                        data.points.as_cute(2), pose.as_cute(2), data.motion.as_cute(2),
                        data.curve.as_cute(2), integration.integers.as_cute(1),
                        integration.positions.as_cute(2), integration.displacement.as_cute(2),
                        integration.aligned.as_cute(2), integration.scalars.as_cute(1),
                        output.as_cute(2),
                    )
                return (gpu.BoundLaunch.from_arguments(native.body.body_points(phase.value, body_dofs), arguments),)

            stages = [surface_call(phase) for phase in
                      (SurfacePhase.TRIAL, SurfacePhase.ANCHOR, SurfacePhase.CURVE)]
            self.trial_calls, self.anchor_calls, self.curve_calls = stages
        else:
            self.trial_calls = self.anchor_calls = self.curve_calls = ()


class RigidBody6DAlgo(RigidBodySystemAlgo):
    body_dofs: int = 6

    def __init__(self, batch=None):
        self.data = RigidBodyStateData()
        if batch is None:
            return
        self.initialize_batch(batch)
        W, B = self.worlds, self.count
        self.data.mass_matrix = gpu.zeros((B, 10, W), device="cuda")

        bodies = batch.worlds[0].model.bodies
        self.data.committed = self.initial_poses()
        self.data.prior = self.data.committed.clone()
        self.data.trial = self.data.committed.clone()
        self.data.anchor = self.data.committed.clone()
        self.data.target = self.data.committed.clone()
        self.data.velocity = gpu.tensor([[body.velocity for body in bodies]])
        self.data.rdot = gpu.empty((W, B, 3, 3))
        self.data.params = gpu.tensor(
            [[np.r_[body.mass, body.inertia.ravel()] for body in bodies]],
            dtype=gpu.float32,
        )
        self.data.inertia = gpu.zeros((W, B, 12), device="cuda")
        self.data.motion = gpu.zeros((W, B, 6), device="cuda")
        self.data.factor = gpu.ones((W, B), device="cuda")
        pose = tensor(self.data.committed, "float32")
        angular = gpu.tensor([[body.angular_velocity for body in bodies]])
        programs().model.body.initialize_6d(
            pose.as_cute(2),
            angular.as_cute(2),
            self.data.rdot.as_cute(3),
            self.data.ranges.as_cute(0),
            self.data.chunks.as_cute(1),
            self.integration.integers.as_cute(1),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        self.attach()

    def bind_assembly(self, assembly):
        super().bind_assembly(assembly)
        native = programs().model.body
        data = self.data
        integration = self.integration
        joint_data = self.joint_data
        def reduce():
            joint = joint_data
            if joint is not None:
                native.body_reduce(True)(
                    integration.scalars.as_cute(1),
                    integration.integers.as_cute(1),
                    data.trial.as_cute(2),
                    data.params.as_cute(2),
                    data.mass_matrix.as_cute(2),
                    data.inertia.as_cute(2),
                    data.ranges.as_cute(0),
                    data.partial.as_cute(2),
                    joint.offsets.as_cute(0),
                    joint.partial.as_cute(2),
                    joint.entries.as_cute(0),
                    assembly.displacement.as_cute(2),
                    data.mode.as_cute(0),
                    assembly.diagnostic.as_cute(1),
                    data.inverse.as_cute(3),
                    assembly.residual.as_cute(2),
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
            else:
                native.body_reduce(False)(
                    integration.scalars.as_cute(1),
                    integration.integers.as_cute(1),
                    data.trial.as_cute(2),
                    data.params.as_cute(2),
                    data.mass_matrix.as_cute(2),
                    data.inertia.as_cute(2),
                    data.ranges.as_cute(0),
                    data.partial.as_cute(2),
                    None, None, None,
                    assembly.displacement.as_cute(2),
                    data.mode.as_cute(0),
                    assembly.diagnostic.as_cute(1),
                    data.inverse.as_cute(3),
                    assembly.residual.as_cute(2),
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
        self.reduce = reduce
        def bulk():
            joint = joint_data
            if joint is not None:
                native.body_bulk(True)(
                    data.mode.as_cute(0),
                    integration.scalars.as_cute(1),
                    integration.integers.as_cute(1),
                    data.trial.as_cute(2),
                    data.params.as_cute(2),
                    data.mass_matrix.as_cute(2),
                    data.inertia.as_cute(2),
                    joint.offsets.as_cute(0),
                    joint.partial.as_cute(2),
                    joint.entries.as_cute(0),
                    assembly.diagnostic.as_cute(1),
                    assembly.bulk_diagonal.as_cute(1),
                    assembly.displacement.as_cute(2),
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
            else:
                native.body_bulk(False)(
                    data.mode.as_cute(0),
                    integration.scalars.as_cute(1),
                    integration.integers.as_cute(1),
                    data.trial.as_cute(2),
                    data.params.as_cute(2),
                    data.mass_matrix.as_cute(2),
                    data.inertia.as_cute(2),
                    None, None, None,
                    assembly.diagnostic.as_cute(1),
                    assembly.bulk_diagonal.as_cute(1),
                    assembly.displacement.as_cute(2),
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
        self.call_bulk = bulk


class AffineBodiesAlgo(RigidBodySystemAlgo):
    body_dofs: int = 12

    def __init__(
        self, batch=None
    ):
        self.data = RigidBodyStateData()
        if batch is None:
            return
        self.initialize_batch(batch)
        worlds, bodies = self.worlds, self.count
        self.data.committed = gpu.empty(
            (worlds, bodies, 12), dtype="float32", device="cuda"
        )
        self.data.prior = gpu.empty_like(self.data.committed)
        self.data.trial = gpu.empty_like(self.data.committed)
        self.data.anchor = gpu.empty_like(self.data.committed)
        self.data.target = gpu.empty_like(self.data.committed)
        self.data.velocity = gpu.empty_like(self.data.committed)
        self.data.inertia = gpu.empty_like(self.data.committed)
        self.data.motion = gpu.empty_like(self.data.committed)
        self.data.factor = gpu.empty((worlds, bodies), dtype="float32", device="cuda")
        self.data.basis = gpu.empty(
            (worlds, bodies, 12, 12), dtype="float32", device="cuda"
        )
        body_models = batch.worlds[0].model.bodies
        self.data.parameters = gpu.tensor(
            [
                [
                    np.r_[b.mass, b.inertia.ravel(), b.orthogonality_energy]
                    for b in body_models
                ]
            ],
            dtype="float32",
        )
        self.data.diagonal = gpu.empty((worlds, bodies, 4, 4, 3, 3))
        self.data.rhs = gpu.empty((worlds, bodies, 12))
        self.data.direction = gpu.zeros((worlds, bodies, 12))
        self.data.initial_pose = self.initial_poses()
        self.data.initial_twist = gpu.tensor(
            [[np.r_[b.velocity, b.angular_velocity] for b in body_models]],
            dtype="float32",
        )
        d = self.data
        assert d.prior is not None
        programs().model.affine.initialize_affine(
            d.initial_pose.as_cute(2),
            d.initial_twist.as_cute(2),
            d.committed.as_cute(2),
            d.prior.as_cute(2),
            d.trial.as_cute(2),
            d.anchor.as_cute(2),
            d.target.as_cute(2),
            d.inertia.as_cute(2),
            d.motion.as_cute(2),
            d.velocity.as_cute(2),
            d.basis.as_cute(3),
            d.factor.as_cute(1),
            d.ranges.as_cute(0),
            d.chunks.as_cute(1),
            self.integration.integers.as_cute(1),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        self.attach()
        del self.data.initial_pose, self.data.initial_twist

    def bind_assembly(self, assembly):
        super().bind_assembly(assembly)
        native = programs().assembly.bsr.affine
        data = self.data
        integration = self.integration
        joint_data = self.joint_data
        def complete_args():
            return (
                data.mode.as_cute(0), data.basis.as_cute(3), data.rhs.as_cute(2),
                data.diagonal.as_cute(5), data.inverse.as_cute(3), self.contact_ranges.as_cute(0),
                data.partial.as_cute(2), assembly.diagnostic.as_cute(1),
            )

        def assembly_args():
            return (
                data.trial.as_cute(2), data.parameters.as_cute(2), data.inertia.as_cute(2),
                data.mode.as_cute(0), data.basis.as_cute(3), data.rhs.as_cute(2),
                data.diagonal.as_cute(5), data.inverse.as_cute(3), self.contact_ranges.as_cute(0),
                data.partial.as_cute(2), integration.integers.as_cute(1), integration.scalars.as_cute(1),
                assembly.diagnostic.as_cute(1), assembly.displacement.as_cute(2),
                joint_data.offsets.as_cute(0) if joint_data is not None else None,
                joint_data.entries.as_cute(0) if joint_data is not None else None,
                joint_data.partial.as_cute(2) if joint_data is not None else None,
            )

        self.call_bulk = gpu.BoundLaunch.from_arguments(native.bulk(joint_data is not None),
            lambda: (*assembly_args(), assembly.bulk_diagonal.as_cute(1)))
        self.reduce = gpu.BoundLaunch.from_arguments(native.complete, complete_args)
