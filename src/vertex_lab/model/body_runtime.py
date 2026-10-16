"""Rigid state and force/inverse assembly shared by BSR and dual-state transitions."""

import numpy as np
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.model.data import BODY_UPDATE_NAMES, BodyState, RigidSystem
from vertex_lab.model.preparation import body_initialization, tensor


class RigidBodies:
    def __init__(self, batch):
        self.batch = batch
        self.local_owner = local = batch.compact_local
        self.worlds = W = batch.size
        model = batch.worlds[0].model
        self.count = B = len(model.bodies)
        self.soft_n = model.soft_vertex_count
        self.geometry_n = n = len(model.rest)
        self.layout = local.layout
        self.inverse = gpu.zeros((B, 6, 6, W), device="cuda")
        self.mass_matrix = gpu.zeros((B, 10, W), device="cuda")

        def device(values, dtype=None):
            return gpu.tensor(np.asarray(values), dtype=dtype, device="cuda")

        self.mode = device(
            [{"dynamic": 0, "kinematic": 1, "static": 2}[b.mode] for b in model.bodies],
            gpu.int32,
        )
        self.committed = device(
            [
                [np.r_[b.translation, b.quaternion] for b in w.model.bodies]
                for w in batch.worlds
            ]
        )
        self.prior = self.committed.clone()
        self.trial = self.committed.clone()
        self.anchor = self.committed.clone()
        self.target = self.committed.clone()
        self.velocity = device(
            [[b.velocity for b in w.model.bodies] for w in batch.worlds]
        )
        self.rdot = gpu.empty((W, B, 3, 3))
        self.params = device(
            [
                [np.r_[b.mass, b.inertia.ravel()] for b in w.model.bodies]
                for w in batch.worlds
            ],
            gpu.float32,
        )
        self.force = gpu.zeros((W, B, 3), device="cuda")
        self.inertia = gpu.zeros((W, B, 12), device="cuda")
        self.motion = gpu.zeros((W, B, 6), device="cuda")
        self.factor = gpu.ones((W, B), device="cuda")
        self.curve = gpu.zeros((W, n, 5), device="cuda")
        self.points = device(
            np.stack(
                [
                    np.concatenate([b.points for b in w.model.bodies])
                    for w in batch.worlds
                ],
                axis=-1,
            )
        )
        # Sizes are allocation metadata, not per-vertex host work.
        ranges = [0]
        for body in model.bodies:
            ranges.append(ranges[-1] + len(body.points))
        chunks = n - self.soft_n
        self.chunks = gpu.empty((chunks, 3), dtype=gpu.int32)
        self.ranges = device(ranges, gpu.int32)
        body_initialization(
            self,
            device(
                [[b.angular_velocity for b in w.model.bodies] for w in batch.worlds]
            ),
            tensor(self.committed, "float64"),
        )
        self.partial = gpu.zeros((W, chunks, 27), device="cuda")
        self.plane_tangent = gpu.zeros(
            (
                W,
                chunks if len(model.planes) else 1,
                6 * max(1, len(model.planes)) if model.analytic_collision else 6,
            ),
            device="cuda",
        )
        self.system = RigidSystem.from_owner(self, pose=self.trial)
        local.values.update(self.system.named_values())
        self.joints = None
        if model.joints:
            from vertex_lab.model.joint_runtime import Joints

            self.joints = Joints(self)
        else:
            local.values.update(
                JointIds=gpu.zeros((1, 3), device="cuda", dtype=gpu.int32),
                JointCross=gpu.zeros((W, 1, 6, 6), device="cuda"),
                JointPartial=gpu.zeros((W, 1, 27), device="cuda"),
                JointOffsets=gpu.zeros((B + 1,), device="cuda", dtype=gpu.int32),
                JointEntries=gpu.zeros((1,), device="cuda", dtype=gpu.int32),
            )
        self.planes = len(model.planes)
        local._register(
            "body_chunks_init",
            bind(
                load_kernel(
                    "model.body_local.body_chunks_program",
                    bool(local.layout[Field.shape_geometry]),
                ),
                scalars=(self.planes, self.soft_n),
            ),
        )
        for index, w in enumerate(batch.worlds):
            w.body_pose = self.committed[index]
            w.body_target = self.target[index]
            w.body_trial = self.trial[index]
            w.body_anchor = self.anchor[index]
            w.body_force = self.force[index]
            w.body_velocity = self.velocity[index]
            w.body_rotation_rate = self.rdot[index]
        for name, value in vars(self).items():
            if isinstance(value, gpu.Tensor):
                batch.storage["dual_state_body_" + name] = value

    def bind_pcg(self, pcg):
        self.pcg = pcg
        if self.joints is not None:
            self.joints.bind_pcg(pcg)
        self.local_owner.values["offset"] = pcg.body_product_offset
        self.local_owner._register(
            "body_reduce_init",
            load_kernel("model.body_local.body_reduce_program"),
        )
        self.states = {
            mode: bind(
                load_kernel("model.body_state.body_state_program", mode),
                scalars=(self.layout[Field.dt],),
            )
            for mode in ("begin", "trial", "motion", "anchor", "commit")
        }
        self.point_kernels = {
            mode: load_kernel("model.body_state.body_points_program", mode)
            for mode in ("publish", "curve")
        }
        self.lifecycle = BodyState.from_owner(
            self, gravity=self.batch.storage["gravity"]
        )
        self.state_args = arguments_for(
            self.states["begin"],
            self.lifecycle,
            dict(
                F=self.local_owner.values["AllF"],
                Displacement=pcg.displacement,
                Status=self.batch.storage["count"],
                Diagnostic=pcg.diagnostic,
            ),
        )

    def update_values(self):
        values = self.lifecycle.named_values(BODY_UPDATE_NAMES)
        values.update(
            Displacement=self.pcg.displacement,
            Status=self.batch.storage["count"],
            Diagnostic=self.pcg.diagnostic,
        )
        return values

    def initialize(self):
        """Shared rigid force/inverse assembly; no rigid PCG action backend."""
        if self.joints is not None:
            self.joints.state("prepare")
        if len(self.chunks):
            self.local_owner._run("body_chunks_init")
        self.local_owner._run("body_reduce_init")

    def state(self, mode):
        with gpu.trace("stage/dual_state/body_" + mode):
            self.states[mode](*self.state_args)

    def publish(self, pose, surface, curve=False):
        if not self.geometry_n:
            return
        b, local = self.batch, self.local_owner
        with gpu.trace("stage/body/curve" if curve else "stage/body/publish"):
            self.point_kernels["curve" if curve else "publish"](
                local.values["AllI"],
                local.values["AllF"],
                pose,
                self.points,
                self.motion,
                self.curve,
                b.args[2].view(self.worlds, self.geometry_n, 3),
                local.values["Q32"],
                b.args[3].view(self.worlds, self.geometry_n, 3),
                surface,
            )
