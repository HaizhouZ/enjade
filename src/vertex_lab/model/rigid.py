"""Runtime rigid-body algorithms and device state ownership."""
from __future__ import annotations

import numpy as np
from collections.abc import Callable
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.data import BodyPhase, SurfacePhase
from vertex_lab.model.body_model import BodyMode
from vertex_lab.model.mesh import tensor
from vertex_lab.model.rigid_data import RigidBodyStateData

class RigidBodySystemAlgo:
    call_bulk: Callable[[], None]
    def initialize_batch(self, batch):
        self.integration = batch.integration
        self.history = batch.contact_history
        self.contact_inputs = batch.contact_inputs
        self.plane_data = batch.plane_data
        self.world_models = batch.worlds
        self.rigid_geometry_cache = batch.rigid_geometry_cache
        self.data.rdot = None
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
        self.data.partial = allocate(
            (self.worlds, chunks, self.body_dofs * (self.body_dofs + 3) // 2)
        )
        self.data.curve = allocate((self.worlds, self.geometry_n, 5))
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
                assert self.data.rdot is not None
                world.body_rotation_rate = self.data.rdot[index]
        del self.world_models

    def bind_assembly(self, assembly):
        self.assembly = assembly
        native = programs().model
        self.states = {}
        for phase in (
            BodyPhase.BEGIN,
            BodyPhase.TRIAL,
            BodyPhase.MOTION,
            BodyPhase.ANCHOR,
            BodyPhase.COMMIT,
        ):
            if self.body_dofs == 6:
                self.states[phase.value] = native.body.bind_kernel_body_state(
                    self, phase.value
                )
            else:
                self.states[phase.value] = native.affine.bind_kernel_state(
                    self, phase.value
                )

    def initialize(self):
        if len(self.data.chunks):
            self.assemble_contact()
        self.reduce()

    def bind_surfaces(self):
        native = programs().model
        self.assemble_contact = native.body.bind_kernel_body_chunks(
            self, self.analytic, self.body_dofs
        )
        if self.geometry_n:
            stages = []
            for phase in (SurfacePhase.TRIAL, SurfacePhase.ANCHOR, SurfacePhase.CURVE):
                stages.append(
                    (
                        native.body.bind_kernel_body_points(
                            self, phase.value, self.body_dofs
                        ),
                    )
                )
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
        programs().model.body.bind_kernel_initialize_6d(self)(
            tensor(self.data.committed, "float32"),
            gpu.tensor([[body.angular_velocity for body in bodies]]),
        )
        self.attach()

    def bind_assembly(self, assembly):
        super().bind_assembly(assembly)
        self.reduce = programs().model.body.bind_kernel_body_reduce(
            self, self.joint_data is not None
        )
        if assembly.normal_form:
            self.call_bulk = programs().model.body.bind_kernel_body_bulk(self, self.joint_data is not None)


class AffineBodiesAlgo(RigidBodySystemAlgo):
    body_dofs: int = 12

    def __init__(
        self, batch=None, *, native_worlds=None, native_bodies=None, native_chunks=None
    ):
        self.data = RigidBodyStateData()
        if batch is None and native_worlds is None:
            return
        if native_worlds is not None:
            import tilelang.language as T

            self.data.trial = T.Tensor((native_worlds, native_bodies, 12), "float32")
            self.data.inertia = T.Tensor((native_worlds, native_bodies, 12), "float32")
            self.data.parameters = T.Tensor(
                (native_worlds, native_bodies, 11), "float32"
            )
            self.data.mode = T.Tensor((native_bodies,), "int32")
            self.data.diagonal = T.Tensor(
                (native_worlds, native_bodies, 4, 4, 3, 3), "float32"
            )
            self.data.rhs = T.Tensor((native_worlds, native_bodies, 12), "float32")
            self.data.inverse = T.Tensor(
                (native_bodies, 12, 12, native_worlds), "float32"
            )
            self.data.basis = T.Tensor(
                (native_worlds, native_bodies, 12, 12), "float32"
            )
            self.data.ranges = T.Tensor((native_bodies + 1,), "int32")
            self.data.partial = T.Tensor((native_worlds, native_chunks, 90), "float32")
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
        programs().model.affine.bind_kernel_initialize_affine(self)()
        self.attach()
        del self.data.initial_pose, self.data.initial_twist

    def bind_assembly(self, assembly):
        super().bind_assembly(assembly)
        native = programs().assembly.bsr.affine
        if assembly.normal_form:
            self.call_bulk = native.bind_kernel_bulk(self, self.joint_data is not None)
            self.reduce = native.bind_kernel_complete(self)
        else:
            self.reduce = native.bind_kernel_assemble(self, self.joint_data is not None)
