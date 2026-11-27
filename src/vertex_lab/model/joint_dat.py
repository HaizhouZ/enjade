"""Runtime joint block scheduling within DAT."""
from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING
import numpy as np
import cuda.bindings.driver as cuda
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.primitive import PrimitiveKind

if TYPE_CHECKING:
    from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, SearchData
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.solver.data import IntegrationData



class JointBlockStep:
    def _call_publish(self):
        kernels = programs().model.joint_block
        kernels.publish(
            self.JointPrevious.as_cute(1),
            self.Path.as_cute(3),
            self.integration.status.as_cute(1),
            self.rigid.anchor.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_path(self):
        kernels = programs().model.joint_block
        kernels.path(
            self.Kinds.as_cute(0),
            self.Path.as_cute(3),
            self.Rows.as_cute(0),
            self.Tree.as_cute(1),
            self.integration.status.as_cute(1),
            self.joint_frames.as_cute(3),
            self.rigid.anchor.as_cute(2),
            self.rigid.trial.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_rows(self):
        assert self.rigid.points is not None
        kernels = programs().model.joint_block
        kernels.rows(
            self.Bound.as_cute(1),
            self.Budget.as_cute(1),
            self.JointNext.as_cute(1),
            self.JointPrevious.as_cute(1),
            self.Local.as_cute(2),
            self.Path.as_cute(3),
            self.Raw.as_cute(2),
            self.Rows.as_cute(0),
            self.Scale.as_cute(2),
            self.Soft.as_cute(2),
            self.SoftId.as_cute(2),
            self.Work.as_cute(1),
            self.candidates.Coefficients.as_cute(2),
            self.candidates.Geometry.as_cute(2),
            self.candidates.I.as_cute(1),
            self.integration.displacement.as_cute(2),
            self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.iteration.Caps.as_cute(1),
            self.plane_table.as_cute(2),
            self.rigid.points.as_cute(2),
            self.running0.as_cute(0),
            self.running1.as_cute(0),
            self.soft0.as_cute(1),
            self.soft1.as_cute(1),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_primitive(self):
        kernels = programs().model.joint_block
        kernels.primitive(
            self.Bound.as_cute(1),
            self.Budget.as_cute(1),
            self.JointNext.as_cute(1),
            self.JointPrevious.as_cute(1),
            self.Local.as_cute(2),
            self.Path.as_cute(3),
            self.Raw.as_cute(2),
            self.Rows.as_cute(0),
            self.Scale.as_cute(2),
            self.Soft.as_cute(2),
            self.SoftId.as_cute(2),
            self.Work.as_cute(1),
            self.candidates.I.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.plane_table.as_cute(2),
            self.rigid.anchor.as_cute(2),
            self.running0.as_cute(0),
            self.running1.as_cute(0),
            self.PrimitiveCount,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_coverage(self):
        assert self.rigid.points is not None
        assert self.search_data is not None
        kernels = programs().model.joint_block
        kernels.coverage(
            self.Path.as_cute(3),
            self.integration.displacement.as_cute(2),
            self.integration.integers.as_cute(1),
            self.rigid.curve.as_cute(2),
            self.rigid.points.as_cute(2),
            self.search_data.coverage.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _propagate_arguments(self, running, next_running, accepted_soft, factors, nq, save_basis, jobs):
        return (
            self.Basis.as_cute(1),
            self.BasisBudget.as_cute(1),
            self.BasisInverse.as_cute(2),
            self.Bound.as_cute(1),
            self.Budget.as_cute(1),
            self.JointNext.as_cute(1),
            self.JointPrevious.as_cute(1),
            self.Local.as_cute(2),
            self.Raw.as_cute(2),
            self.Rows.as_cute(0),
            self.Scale.as_cute(2),
            self.Soft.as_cute(2),
            self.SoftId.as_cute(2),
            self.Work.as_cute(1),
            self.candidates.Active.as_cute(1),
            self.candidates.ActiveCount.as_cute(0),
            self.candidates.Coefficients.as_cute(2),
            self.candidates.I.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            running.as_cute(0),
            next_running.as_cute(0),
            accepted_soft.as_cute(1),
            factors.as_cute(1),
            nq,
            save_basis,
            jobs,
        )

    def _call_propagate(self, running, next_running, accepted_soft, factors, nq, save_basis, jobs, handle):
        args = self._propagate_arguments(running, next_running, accepted_soft, factors, nq, save_basis, jobs)
        return programs().model.joint_block.propagate(*args, handle, cuda.CUstream(gpu.current_stream().cuda_stream))

    def _finish_arguments(self, running, next_running, accepted_soft, factors, nq, jobs):
        return (
            self.Bound.as_cute(1),
            self.Budget.as_cute(1),
            self.JointNext.as_cute(1),
            self.JointPrevious.as_cute(1),
            self.Raw.as_cute(2),
            self.Rows.as_cute(0),
            self.Scale.as_cute(2),
            self.Soft.as_cute(2),
            self.SoftId.as_cute(2),
            self.Work.as_cute(1),
            self.candidates.I.as_cute(1),
            self.integration.factors.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.iteration.Caps.as_cute(1),
            running.as_cute(0),
            next_running.as_cute(0),
            accepted_soft.as_cute(1),
            factors.as_cute(1),
            nq,
            jobs,
        )

    def _call_finish(self, running, next_running, accepted_soft, factors, nq, jobs):
        args = self._finish_arguments(running, next_running, accepted_soft, factors, nq, jobs)
        return programs().model.joint_block.finish(*args, cuda.CUstream(gpu.current_stream().cuda_stream))

    call_publish = _call_publish
    call_path = _call_path
    coverage_kernel = _call_coverage

    @property
    def rows_kernel(self):
        return self._call_rows if self.has_coverage else self._call_primitive

    def bind_iterations(self, nq, soft_count):
        """Bind the alternating buffers for both propagation rounds."""
        kernels = programs().model.joint_block
        iterations = []
        for running, next_running, accepted_soft, factors in (
            (self.running0, self.running1, self.soft0, self.soft1),
            (self.running1, self.running0, self.soft1, self.soft0),
        ):
            arguments = self._propagate_arguments(
                running, next_running, accepted_soft, factors, nq, soft_count != 0, self.jobs)
            propagate = gpu.BoundLaunch(kernels.propagate, *arguments, 0).with_handle
            finish_arguments = self._finish_arguments(
                running, next_running, accepted_soft, factors, nq, self.jobs)
            finish = gpu.BoundLaunch(kernels.finish, *finish_arguments)
            iterations.append((propagate, finish))
        return tuple(iterations)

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
        self.iterations = self.bind_iterations(nq, self.soft0.shape[1])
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
        integration: IntegrationData[gpu.Tensor] | None = None,
        rigid: RigidBodyStateData[gpu.Tensor] | None = None,
        joint_frames: gpu.Tensor | None = None,
        candidates: ContactCandidatesData[gpu.Tensor] | None = None,
        search_data: SearchData[gpu.Tensor] | None = None,
        iteration: DATIterationData[gpu.Tensor] | None = None,
        plane_table: gpu.Tensor | None = None,
        mesh_contacts=False,
        passes=1,
    ):
        if model is None:
            return
        if integration is None or rigid is None:
            raise ValueError("Joint block requires integration and rigid state")
        if joint_frames is None or candidates is None or iteration is None or plane_table is None:
            raise ValueError("Joint block requires frames, candidates, iteration and plane data")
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
        if analytic:
            rows = 2 * self.PrimitiveCount * len(model.planes)
        else:
            if search_data is None:
                raise ValueError("Joint block mesh contacts require search data")
            rows = 4 * search_data.capacity + n * len(model.planes)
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
        self.has_coverage = not analytic
