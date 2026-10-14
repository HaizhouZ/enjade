"""Joint state and bindings owned by the existing rigid/dual-state runtime."""

import numpy as np
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.model.data import JointState, JointSystem
from vertex_lab.model.joint_model import KINDS
from vertex_lab.model.preparation import joint_initialization, tensor


class Joints:
    def __init__(self, bodies):
        self.bodies = bodies
        batch = bodies.batch
        self.count = count = len(batch.worlds[0].model.joints)
        self.worlds = W = batch.size

        def device(value, dtype=gpu.float32):
            return gpu.tensor(np.asarray(value), dtype=dtype, device="cuda")

        model = batch.worlds[0].model
        self.ids = device(
            [[j.parent, j.child, KINDS[j.kind]] for j in model.joints], gpu.int32
        )
        raw_frames = device(
            [
                [
                    [
                        np.r_[j.parent_position, j.parent_quaternion],
                        np.r_[j.child_position, j.child_quaternion],
                    ]
                    for j in w.model.joints
                ]
                for w in batch.worlds
            ],
            "float64",
        )
        self.frames = tensor(raw_frames, gpu.float32)
        self.params = device(
            [
                [[j.length_scale, j.stiffness, j.warmstart] for j in w.model.joints]
                for w in batch.worlds
            ]
        )
        self.control = device(
            [
                [
                    [j.target, j.target_velocity, j.effort, j.kp, j.kd]
                    for j in w.model.joints
                ]
                for w in batch.worlds
            ]
        )
        self.values = gpu.empty((W, count, 3))
        joint_initialization(self, tensor(bodies.committed, "float64"), raw_frames)
        self.multiplier = gpu.zeros((W, count, 12), device="cuda")
        self.jacobian = gpu.zeros((W, count, 13, 12), device="cuda")
        self.weight = gpu.zeros((W, count, 13), device="cuda")
        self.response = gpu.zeros_like(self.weight)
        self.error = gpu.zeros_like(self.multiplier)
        self.partial = gpu.zeros((W, 2 * count, 27), device="cuda")
        self.system = JointSystem.from_owner(
            self,
            (
                "ids",
                "jacobian",
                "weight",
                "partial",
                "offsets",
                "entries",
            ),
        )
        bodies.local_owner.values.update(self.system.named_values())
        self.states = {
            mode: bind(
                load_kernel("model.joint.joint_state_program", mode),
                scalars=(bodies.layout[Field.dt],),
            )
            for mode in ("begin", "prepare", "dual", "commit")
        }
        self.contribute = bind(
            load_kernel("model.joint.joint_contribute_program", "init"),
            scalars=(bodies.soft_n,),
        )
        for wi, w in enumerate(batch.worlds):
            w.joint_control = self.control[wi]
            w.joint_state = self.values[wi]
            w.joint_multiplier = self.multiplier[wi]
            w.joint_error = self.error[wi]
        for name, value in vars(self).items():
            if isinstance(value, gpu.Tensor):
                batch.storage["dual_state_joint_" + name] = value

    def bind_pcg(self, pcg):
        body = self.bodies
        self.lifecycle = JointState.from_owner(self)
        self.state_args = {
            mode: arguments_for(
                kernel,
                self.lifecycle,
                dict(
                    Pose=body.committed
                    if mode == "begin"
                    else body.anchor
                    if mode == "commit"
                    else body.trial,
                    F=body.local_owner.values["AllF"],
                    Diagnostic=pcg.diagnostic,
                    Status=body.batch.storage["count"],
                ),
            )
            for mode, kernel in self.states.items()
        }
        self.contribution_args = arguments_for(
            self.contribute, self.lifecycle, dict(Direction=pcg.direction)
        )

    def state(self, mode):
        with gpu.trace("stage/joint/" + mode):
            self.states[mode](*self.state_args[mode])

    def initialize(self):
        self.state("prepare")
        with gpu.trace("stage/joint/init"):
            self.contribute(*self.contribution_args)
