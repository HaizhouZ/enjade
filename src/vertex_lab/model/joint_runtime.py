"""Joint state and bindings owned by the existing rigid/dual-state runtime."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import numpy as np
import torch
from vertex_lab.model.joint_model import KINDS, joint_geometry


class Joints:
    def __init__(self, bodies):
        self.bodies = bodies
        batch = bodies.batch
        self.count = count = len(batch.worlds[0].model.joints)
        self.worlds = W = batch.size

        def device(value, dtype=torch.float32):
            return torch.as_tensor(np.asarray(value), dtype=dtype, device="cuda")

        model = batch.worlds[0].model
        self.ids = device(
            [[j.parent, j.child, KINDS[j.kind]] for j in model.joints], torch.int32
        )
        self.frames = device(
            [
                [
                    [
                        np.r_[j.parent_position, j.parent_quaternion],
                        np.r_[j.child_position, j.child_quaternion],
                    ]
                    for j in w.model.joints
                ]
                for w in batch.worlds
            ]
        )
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
        state = np.zeros((W, count, 3), np.float32)
        for wi, w in enumerate(batch.worlds):
            pose = np.array(
                [np.r_[b.translation, b.quaternion] for b in w.model.bodies]
            )
            for ji, j in enumerate(w.model.joints):
                state[wi, ji, :2] = joint_geometry(j, pose)[2]
        self.values = device(state)
        self.multiplier = torch.zeros((W, count, 12), device="cuda")
        self.jacobian = torch.zeros((W, count, 13, 12), device="cuda")
        self.weight = torch.zeros((W, count, 13), device="cuda")
        self.response = torch.zeros_like(self.weight)
        self.error = torch.zeros_like(self.multiplier)
        self.partial = torch.zeros((W, 2 * count, 27), device="cuda")
        entries, offsets = [], [0]
        for bi in range(bodies.count):
            for ji, j in enumerate(model.joints):
                for side, owner in enumerate((j.parent, j.child)):
                    if bi == owner:
                        entries.append(2 * ji + side)
            offsets.append(len(entries))
        self.offsets = device(offsets, torch.int32)
        self.entries = device(entries, torch.int32)
        bodies.local_owner.values.update(
            JointIds=self.ids,
            JointJacobian=self.jacobian,
            JointWeight=self.weight,
            JointPartial=self.partial,
            JointOffsets=self.offsets,
            JointEntries=self.entries,
        )
        self.states = {
            mode: bind(
                load_kernel("model.joint.joint_state_program", mode),
                scalars=(bodies.layout[Field.dt],),
            )
            for mode in ("begin", "prepare", "dual", "commit")
        }
        self.contributions = {
            mode: bind(
                load_kernel("model.joint.joint_contribute_program", mode),
                scalars=(bodies.soft_n,),
            )
            for mode in ("init", "action")
        }
        for wi, w in enumerate(batch.worlds):
            w.joint_control = self.control[wi]
            w.joint_state = self.values[wi]
            w.joint_multiplier = self.multiplier[wi]
            w.joint_error = self.error[wi]
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                batch.storage["dual_state_joint_" + name] = value

    def state(self, mode):
        body = self.bodies
        pose = (
            body.committed
            if mode == "begin"
            else (body.anchor if mode == "commit" else body.trial)
        )
        with torch.cuda.nvtx.range("stage/joint/" + mode):
            self.states[mode](
                pose,
                self.ids,
                self.frames,
                self.params,
                self.control,
                self.values,
                self.multiplier,
                self.jacobian,
                self.weight,
                self.response,
                self.error,
                body.local_owner.values["AllF"],
                body.pcg.diagnostic,
                body.batch.storage["count"],
            )

    def local(self, mode):
        if mode == "init":
            self.state("prepare")
        with torch.cuda.nvtx.range("stage/joint/" + mode):
            self.contributions[mode](
                self.ids,
                self.jacobian,
                self.weight,
                self.response,
                self.bodies.local_owner.values["PcgDirection"],
                self.partial,
            )
