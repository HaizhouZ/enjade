"""Rigid buffers and bindings owned by the existing LocalPCG/dual-state runtime."""

import numpy as np
import torch
from .body_model import rotation
from vertex_lab.kernel_api import make_body_chunks, make_body_reduce
from vertex_lab.kernel_api import make_body_action
from vertex_lab.kernel_api import make_body_state, make_body_points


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
        self.inverse = torch.zeros((B, 6, 6, W), device="cuda")
        self.mass_matrix = torch.zeros((B, 10, W), device="cuda")

        def device(values, dtype=None):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device="cuda")

        self.mode = device(
            [{"dynamic": 0, "kinematic": 1, "static": 2}[b.mode] for b in model.bodies],
            torch.int32,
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
        rdots = []
        for world in batch.worlds:
            rows = []
            for b in world.model.bodies:
                x, y, z = b.angular_velocity
                rows.append(
                    np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    @ rotation(b.quaternion)
                )
            rdots.append(rows)
        self.rdot = device(rdots, torch.float32)
        self.params = device(
            [
                [np.r_[b.mass, b.inertia.ravel()] for b in w.model.bodies]
                for w in batch.worlds
            ],
            torch.float32,
        )
        self.force = torch.zeros((W, B, 3), device="cuda")
        self.inertia = torch.zeros((W, B, 12), device="cuda")
        self.motion = torch.zeros((W, B, 6), device="cuda")
        self.factor = torch.ones((W, B), device="cuda")
        self.curve = torch.zeros((W, n, 5), device="cuda")
        self.points = device(
            np.stack(
                [
                    np.concatenate([b.points for b in w.model.bodies])
                    for w in batch.worlds
                ],
                axis=-1,
            )
        )
        chunks, ranges, start = [], [0], self.soft_n
        for body, b in enumerate(model.bodies):
            end = start + len(b.points)
            chunks.extend((body, v, v + 1) for v in range(start, end))
            ranges.append(len(chunks))
            start = end
        self.chunks = device(chunks, torch.int32)
        self.ranges = device(ranges, torch.int32)
        self.partial = torch.zeros((W, len(chunks), 27), device="cuda")
        self.plane_tangent = torch.zeros(
            (W, len(chunks) if len(model.planes) else 1, 6), device="cuda"
        )
        local.values.update(
            BodyPose=self.trial,
            BodyParams=self.params,
            BodyMode=self.mode,
            BodyChunks=self.chunks,
            BodyRanges=self.ranges,
            BodyPartial=self.partial,
            BodyPlaneTangent=self.plane_tangent,
            BodyTargetInertia=self.inertia,
            BodyInverse=self.inverse,
            BodyMassMatrix=self.mass_matrix,
        )
        self.joints = None
        if model.joints:
            from .joint_runtime import Joints

            self.joints = Joints(self)
        else:
            local.values.update(
                JointIds=torch.zeros((1, 3), device="cuda", dtype=torch.int32),
                JointJacobian=torch.zeros((W, 1, 13, 12), device="cuda"),
                JointWeight=torch.zeros((W, 1, 13), device="cuda"),
                JointPartial=torch.zeros((W, 1, 27), device="cuda"),
                JointOffsets=torch.zeros((B + 1,), device="cuda", dtype=torch.int32),
                JointEntries=torch.zeros((1,), device="cuda", dtype=torch.int32),
            )
        self.planes = len(model.planes)
        self.config = dict(
            worlds=W,
            n=n,
            soft_n=self.soft_n,
            bodies=B,
            ni=local.ni,
            nf=local.nf,
            cap=local.cap,
            layout=local.layout,
            chunks=len(chunks),
            planes=self.planes,
        )
        local._register(
            "body_chunks_init", make_body_chunks(**self.config, mode="init")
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
            if isinstance(value, torch.Tensor):
                batch.storage["dual_state_body_" + name] = value

    def bind_pcg(self, pcg):
        self.pcg = pcg
        self.local_owner.values["offset"] = pcg.body_product_offset
        self.reduce_config = dict(
            worlds=self.worlds,
            bodies=self.count,
            soft_n=self.soft_n,
            chunks=len(self.chunks),
            nf=self.local_owner.nf,
            layout=self.layout,
            products=pcg.products_count,
            offset=pcg.body_product_offset,
            joints=self.joints.count if self.joints else 0,
            joint_entries=len(self.joints.entries) if self.joints else 1,
        )
        self.local_owner._register(
            "body_reduce_init", make_body_reduce(**self.reduce_config, mode="init")
        )
        self.action_config = self.config | dict(
            products=pcg.products_count,
            offset=pcg.body_product_offset,
            joints=self.joints.count if self.joints else 0,
            joint_entries=len(self.joints.entries) if self.joints else 1,
            cached=pcg.cached_contacts,
        )
        self.local_owner._register(
            "body_action", make_body_action(**self.action_config)
        )
        config = dict(
            worlds=self.worlds,
            bodies=self.count,
            soft_n=self.soft_n,
            nf=self.local_owner.nf,
            layout=self.layout,
        )
        self.states = {
            mode: make_body_state(**config, mode=mode)
            for mode in ("begin", "trial", "motion", "anchor", "commit")
        }
        self.point_kernels = {
            mode: make_body_points(
                **config, n=self.geometry_n, ni=self.local_owner.ni, mode=mode
            )
            for mode in ("publish", "curve")
        }
        self.state_args = (
            self.local_owner.values["AllF"],
            self.mode,
            self.committed,
            self.prior,
            self.trial,
            self.anchor,
            self.target,
            self.velocity,
            self.rdot,
            self.inertia,
            self.motion,
            self.factor,
            self.batch.storage["gravity"],
            self.force,
            self.params,
            pcg.displacement,
            self.batch.storage["count"],
            pcg.diagnostic,
        )

    def bind_rf(self, rf):
        dummy = {
            name: self.local_owner.values[name]
            for name in ("RFHistory", "RFImage", "RFSeed")
        }
        self.local_owner.bindings["body_reduce_init"] = dummy
        self.local_owner.bindings["body_action"] = dummy
        self.local_owner._register(
            "body_rf_reduce_init",
            make_body_reduce(**self.reduce_config, mode="init", rf=True),
        )
        self.local_owner._register(
            "body_rf_action", make_body_action(**self.action_config, rf=True)
        )

    def local(self, mode, rf=False, contact_prepared=False):
        if mode == "action" and not contact_prepared:
            self.pcg.prepare_contact_action()
        with torch.cuda.nvtx.range("stage/local_pcg/body_" + mode):
            if mode == "action":
                self.local_owner._run("body_rf_action" if rf else "body_action")
                return
            if self.joints is not None:
                self.joints.local(mode)
            with torch.cuda.nvtx.range("stage/body/chunks_" + mode):
                self.local_owner._run("body_chunks_" + mode)
            with torch.cuda.nvtx.range("stage/body/reduce_" + mode):
                self.local_owner._run(
                    ("body_rf_reduce_" if rf else "body_reduce_") + mode
                )

    def state(self, mode):
        with torch.cuda.nvtx.range("stage/dual_state/body_" + mode):
            self.states[mode](*self.state_args)

    def publish(self, pose, surface, curve=False):
        b, local = self.batch, self.local_owner
        with torch.cuda.nvtx.range(
            "stage/body/curve" if curve else "stage/body/publish"
        ):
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
