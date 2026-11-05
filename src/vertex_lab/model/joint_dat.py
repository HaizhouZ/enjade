"""Runtime joint block scheduling within DAT."""
from __future__ import annotations

from contextlib import ExitStack
import numpy as np
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.primitive import PrimitiveKind

class JointBlockStep:
    def initialize_propagation(self, passes):
        worlds, nq, rows = self.Local.shape
        self.jobs = min(
            128,
            max(1, gpu.device_properties().multi_processor_count // worlds),
            max(1, (rows + 1023) // 1024),
        )
        self.JointPrevious = gpu.zeros((worlds, nq))
        self.JointNext = gpu.zeros((worlds, nq))
        self.running0 = gpu.zeros((worlds,), dtype="int32")
        self.running1 = gpu.zeros((worlds,), dtype="int32")
        self.Basis = gpu.zeros((worlds, nq), dtype="int32")
        self.BasisInverse = gpu.zeros((worlds, nq, nq))
        self.BasisBudget = gpu.zeros((worlds, nq))
        self.soft0 = gpu.zeros((worlds, self.soft_count))
        self.soft1 = gpu.zeros_like(self.soft0)
        kernels = programs().model.joint_block
        iterations = []
        for parity in (0, 1):
            iterations.append(
                (
                    kernels.bind_kernel_propagate(
                        self, nq, self.soft0.shape[1] != 0, parity
                    ),
                    kernels.bind_kernel_finish(self, nq, parity),
                )
            )
        self.iterations = tuple(iterations)
        self.call_publish = kernels.bind_kernel_publish(self)
        self.call_path = kernels.bind_kernel_path(self)
        self.rounds = min(passes, 1) if self.soft0.shape[1] == 0 else passes
        self.streams = [gpu.Stream() for _ in range(2, self.rounds, 2)]

    def solve(self):
        with ExitStack() as scopes:
            for iteration in range(self.rounds):
                propagate, finish = self.iterations[iteration % 2]
                if (
                    iteration
                    and iteration % 2 == 0
                    and gpu.is_current_stream_capturing()
                ):
                    scopes.enter_context(
                        gpu.conditional(
                            gpu.ConditionalMode.IF,
                            self.streams[iteration // 2 - 1],
                            propagate,
                        )
                    )
                else:
                    propagate(0)
                finish()

    def __init__(
        self,
        model=None,
        integration=None,
        rigid=None,
        joint_frames=None,
        candidates=None,
        search_data=None,
        iteration=None,
        plane_table=None,
        mesh_contacts=False,
        passes=1,
    ):
        if model is None:
            return
        analytic = model.analytic_collision
        if analytic and (
            mesh_contacts
            or model.soft_vertex_count
            or any(
                body.convex_parts
                or any(
                    shape.kind not in (PrimitiveKind.SPHERE, PrimitiveKind.CAPSULE)
                    for shape in body.primitives
                )
                or len(body.collision_surface)
                for body in model.bodies
            )
        ):
            raise ValueError(
                "Joint block primitive DAT requires sphere/capsule plane contacts; "
                "dynamic surface contacts are not yet supported"
            )
        if model.data.dat_group is not None:
            raise ValueError("Joint block DAT does not support dependent MPM surfaces")
        bodies = rigid
        count = len(model.bodies)
        world_root = any(j.parent == -1 and j.child == 0 for j in model.joints)
        if (
            bodies is None
            or not 2 <= count <= 30
            or len(model.joints) != count - 1 + int(world_root)
            or not model.contact.rigid_dat
            or any(b.mode != "dynamic" for b in model.bodies[1:])
            or (model.bodies[0].mode not in ("static", "dynamic"))
            or (world_root and model.bodies[0].mode != "dynamic")
            or any(
                j.kind not in ("revolute", "prismatic")
                or (j.parent < 0 and not (j.parent == -1 and j.child == 0))
                for j in model.joints
            )
        ):
            raise ValueError(
                "Joint DAT requires one 2–30-body revolute/prismatic tree, a static or dynamic root, dynamic children and rigid DAT enabled"
            )
        parents = [-1] * count
        joints = [-1] * count
        for i, joint in enumerate(model.joints):
            if joints[joint.child] >= 0:
                raise ValueError("Joint DAT requires a tree")
            parents[joint.child] = joint.parent
            joints[joint.child] = i
        if parents[0] != -1 or any(p < 0 for p in parents[1:]):
            raise ValueError("Joint DAT requires one root at body 0")
        order = [0]
        while len(order) < count:
            ready = [b for b in range(count) if b not in order and parents[b] in order]
            if not ready:
                raise ValueError("Joint DAT does not support closed loops")
            order.extend(ready)
        if bodies.anchor.shape[2] != 12:
            raise ValueError(
                "Joint block DAT requires affine_bodies=True; the 6D rigid LP was removed"
            )
        self.integration, self.rigid = integration, rigid
        self.joint_frames, self.candidates = joint_frames, candidates
        self.search_data, self.iteration, self.plane_table = (
            search_data,
            iteration,
            plane_table,
        )
        self.soft_count = model.soft_vertex_count
        worlds, count, n = (
            integration.positions.shape[0],
            count,
            integration.positions.shape[1],
        )
        offset = 1 if world_root else 2 if model.bodies[0].mode == "static" else 0
        nq = count + 1 - offset
        self.PrimitiveCount = sum(len(body.primitives) for body in model.bodies)
        rows = (
            2 * self.PrimitiveCount * len(model.planes)
            if analytic
            else 4 * search_data.capacity + n * len(model.planes)
        )
        rows = max(1, rows)
        self.Tree = gpu.tensor(np.array([parents, joints, order], np.int32).T.copy())
        root_kind = (
            (2 if model.joints[joints[0]].kind == "prismatic" else 1)
            if world_root else (-1 if offset else -2)
        )
        self.Kinds = gpu.tensor(
            np.array(
                [root_kind]
                + [
                    2 if model.joints[joints[b]].kind == "prismatic" else 1
                    for b in range(1, count)
                ],
                np.int32,
            )
        )
        self.ColumnOffset = offset
        self.Path = gpu.zeros((worlds, count, nq, 12))
        self.Local = gpu.zeros((worlds, nq, rows))
        self.Raw = gpu.zeros((worlds, nq, rows))
        self.Bound = gpu.zeros((worlds, rows))
        self.Budget = gpu.zeros((worlds, rows))
        self.SoftId = gpu.zeros((worlds, rows, 2), dtype="int32")
        self.Soft = gpu.zeros((worlds, rows, 2))
        self.Scale = gpu.zeros((worlds, rows, 2))
        self.Rows = gpu.zeros((worlds,), dtype="int32")
        self.Work = gpu.zeros((worlds, 4), dtype="int32")
        self.initialize_propagation(passes)
        kernels = programs().model.joint_block
        self.has_coverage = not analytic
        if analytic:
            self.rows_kernel = kernels.bind_kernel_primitive(self)
        else:
            self.coverage_kernel = kernels.bind_kernel_coverage(self)
            self.rows_kernel = kernels.bind_kernel_rows(self)
