"""Runtime joint block scheduling within DAT."""
from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING
import numpy as np
import cuda.bindings.driver as cuda
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.solver._schedule.policy import MeshBudget

if TYPE_CHECKING:
    from enjade.contact.data import ContactCandidatesData, DATIterationData, SearchData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import IntegrationData


# Signed inequalities per joint (scalar, spatial). A ball fixes the
# attachment, a hinge adds its axis and a weld fixes all three axes.
JOINT_ROWS = {"ball": (6, 6), "revolute": (12, 12), "fixed": (24, 24), "prismatic": (22, 42)}


class JointBlockStep:
    def bind_maximal_path(self, model):
        moving = [i for i, body in enumerate(model.bodies) if body.mode != "static"]
        if len(moving) != self.row_shape[1]:
            raise ValueError("Maximal DAT requires one column per moving body")
        columns = np.full(len(model.bodies), -1, dtype=np.int32)
        columns[moving] = np.arange(len(moving), dtype=np.int32)
        self._body_columns = gpu.tensor(columns)
        self.call_path = gpu.BoundLaunch(programs().model.joint_block.maximal_path,
                                         self.rigid.motion.as_cute(2), self.Rows.as_cute(0),
                                         self.rigid.anchor.as_cute(2), self.rigid.trial.as_cute(2))

    def call_publish(self):
        kernels = programs().model.joint_block
        kernels.publish(
            self.JointPrevious.as_cute(1),
            self.rigid.motion.as_cute(2),
            self._body_columns.as_cute(0),
            self.integration.status.as_cute(1),
            self.rigid.anchor.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _bounds_arguments(self):
        return (
            self.Bound.as_cute(1),
            self.Budget.as_cute(1),
            self.JointNext.as_cute(1),
            self.JointPrevious.as_cute(1),
        )

    def _constraint_arguments(self):
        return (
            self.Raw.as_cute(2),
            self.Rows.as_cute(0),
            self.Scale.as_cute(2),
            self.Soft.as_cute(2),
            self.SoftId.as_cute(2),
            self.Work.as_cute(1),
        )

    def _row_arguments(self):
        return (
            *self._bounds_arguments(),
            self.Local.as_cute(2),
            self.rigid.motion.as_cute(2),
            *self._constraint_arguments(),
        )

    def _call_rows(self):
        assert self.rigid.points is not None
        kernels = programs().model.joint_block
        kernels.rows(
            *self._row_arguments(),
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
            self._body_columns.as_cute(0), self.row_workers,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_candidates(self):
        programs().model.joint_block.candidate_rows(
            *self._bounds_arguments(), self.Local.as_cute(2), *self._constraint_arguments(),
            self.candidates.Coefficients.as_cute(2), self.candidates.I.as_cute(1),
            self.integration.scalars.as_cute(1), self.integration.status.as_cute(1),
            self.iteration.Caps.as_cute(1), self._body_columns.as_cute(0),
            self.running0.as_cute(0), self.running1.as_cute(0),
            self.soft0.as_cute(1), self.soft1.as_cute(1), int(self.terminal), self.row_workers,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _call_primitive(self):
        kernels = programs().model.joint_block
        kernels.primitive(self.round_pairs)(
            *self._row_arguments(),
            self.candidates.I.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            self.plane_table.as_cute(2),
            self.rigid.anchor.as_cute(2),
            self.running0.as_cute(0),
            self.running1.as_cute(0),
            self.candidates.Coefficients.as_cute(2),
            self._body_columns.as_cute(0),
            self.PrimitiveCount, 2 if self.terminal else 0,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def coverage_kernel(self):
        assert self.rigid.points is not None
        assert self.search_data is not None
        kernels = programs().model.joint_block
        kernels.coverage(
            self.rigid.motion.as_cute(2), self._body_columns.as_cute(0),
            self.integration.displacement.as_cute(2),
            self.integration.integers.as_cute(1),
            self.rigid.curve.as_cute(2),
            self.rigid.points.as_cute(2),
            self.search_data.coverage.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _propagate_arguments(self, running, next_running, accepted_soft, factors, nq, jobs):
        return (
            *self._bounds_arguments(),
            self.Local.as_cute(2),
            *self._constraint_arguments(),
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
            jobs,
        )

    def _finish_arguments(self, running, next_running, accepted_soft, factors, nq, jobs, caps):
        return (
            *self._bounds_arguments(),
            *self._constraint_arguments(),
            self.candidates.I.as_cute(1),
            self.integration.factors.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.integration.status.as_cute(1),
            caps.as_cute(1),
            running.as_cute(0),
            next_running.as_cute(0),
            accepted_soft.as_cute(1),
            factors.as_cute(1),
            nq,
            jobs,
        )

    @property
    def rows_kernel(self):
        if self.candidate_rows:
            return self._call_candidates
        return self._call_rows if self.has_coverage else self._call_primitive

    def bind_iterations(self, nq, caps, *, primal=False, point_jobs=None):
        """Bind the alternating buffers for both propagation rounds."""
        kernels = programs().model.joint_block
        if primal:
            worlds = self.row_shape[0]
            self.basis = gpu.zeros((worlds, nq), dtype="int32")
            self.basis_budget = gpu.zeros((worlds, nq))
            self.basis_inverse = gpu.zeros((worlds, nq, nq))
        iterations = []
        for running, next_running, accepted_soft, factors in (
            (self.running0, self.running1, self.soft0, self.soft1),
            (self.running1, self.running0, self.soft1, self.soft0),
        ):
            arguments = self._propagate_arguments(
                running, next_running, accepted_soft, factors, nq, point_jobs or self.jobs)
            if primal:
                propagate = gpu.BoundLaunch(
                    kernels.primal_propagate, self.basis.as_cute(1), self.basis_budget.as_cute(1),
                    self.basis_inverse.as_cute(2), *arguments[:-1], True, self.jobs, 0,
                ).with_handle
            else:
                propagate = gpu.BoundLaunch(kernels.propagate, *arguments, 0).with_handle
            finish_arguments = self._finish_arguments(
                running, next_running, accepted_soft, factors, nq, self.jobs, caps)
            finish = gpu.BoundLaunch(kernels.finish, *finish_arguments)
            iterations.append((propagate, finish))
        return tuple(iterations)

    def schedule_propagation(self, passes, *, primal=False):
        props = gpu.device_properties()
        jobs = self.launch_budget.joint_resident(
            passes, primal, props.max_threads_per_block, worlds=self.row_shape[0])
        self.initialize_propagation(passes, defer_binding=bool(jobs), primal=primal)
        if jobs:
            self.bind_resident(jobs)

    def initialize_propagation(self, passes, *, defer_binding=False, primal=False):
        worlds, nq, rows = self.row_shape
        self.JointPrevious = gpu.zeros((worlds, nq))
        self.JointNext = gpu.zeros((worlds, nq))
        self.running0 = gpu.zeros((worlds,), dtype="int32")
        self.running1 = gpu.zeros((worlds,), dtype="int32")
        self.soft0 = gpu.zeros((worlds, self.soft_count))
        self.soft1 = gpu.zeros_like(self.soft0)
        self.rounds = passes
        if defer_binding:
            return
        self.jobs = self.launch_budget.joint_workers(rows)
        self.iterations = self.bind_iterations(nq, self.iteration.Caps, primal=primal)
        self.streams = [gpu.conditional_stream() for _ in range(2, self.rounds, 2)]

        self.dispatch = lambda: self._sweep(self.iterations)
        if self.soft_count and self.jobs > 1 and not primal:
            def bind(jobs):
                steps = self.bind_iterations(nq, self.iteration.Caps, point_jobs=jobs)
                return lambda: self._sweep(steps)
            self.dispatch = gpu.by_contact_count(
                self.candidates.ActiveCount, bind, self.jobs, rows_per_block=1024)

    def bind_resident(self, jobs):
        width = self.row_shape[1]
        # Size the first wave by point count. Folded meshes can need more
        # workers for active pairs even when very few joint rows are present.
        minimum = min(jobs, (self.soft_count + 1023) // 1024)

        def bind(waves, threads=1024):
            args = self._propagate_arguments(
                self.running0, self.running1, self.soft0, self.soft1, width, min(jobs, minimum * waves))
            return gpu.BoundLaunch(
                programs().model.joint_block.resident(threads), *args,
                self.integration.factors.as_cute(1), self.iteration.Caps.as_cute(1), self.rounds)

        # A work list of length zero needs only the propagation block.
        if minimum == 0:
            # One lane per live constraint up to 1024. Never bind an
            # unreachable width when even the logical capacity is smaller.
            rows = self.row_shape[2]
            maximum = min(8, 1 << ((rows - 1) // 128).bit_length())
            if not self.has_coverage and not self.round_pairs:
                # The fixed plane/joint table already bounds the launch.
                # Avoid a per-sweep SWITCH on the plane-only path.
                self.dispatch = bind(0, 128 * maximum)
            else:
                self.dispatch = gpu.by_contact_count(
                    self.Rows, lambda blocks: bind(0, 128 * blocks), maximum, rows_per_block=128)
            return
        self.dispatch = gpu.by_contact_count(
            self.candidates.ActiveCount, bind, (jobs + minimum - 1) // minimum,
            rows_per_block=1024 * minimum, other=self.Rows)

    def solve(self):
        self.dispatch()

    def _sweep(self, iterations):
        with ExitStack() as scopes:
            for iteration in range(self.rounds):
                propagate, finish = iterations[iteration % 2]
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
        candidates: ContactCandidatesData[gpu.Tensor] | None = None,
        search_data: SearchData[gpu.Tensor] | None = None,
        iteration: DATIterationData[gpu.Tensor] | None = None,
        plane_table: gpu.Tensor | None = None,
        mesh_contacts=False,
        passes=1,
        *, budget: MeshBudget, final_rows=0, defer_binding=False,
    ):
        if model is None:
            return
        if integration is None or rigid is None:
            raise ValueError("Joint block requires integration and rigid state")
        if candidates is None or iteration is None or plane_table is None:
            raise ValueError("Joint block requires candidates, iteration and plane data")
        analytic = model.analytic_collision
        spatial = mesh_contacts and not analytic and not (
            any(edge.parent < 0 for edge in model.joints)
            or model.planes.tolist() != [[0., 0., 1., 0.]]
        )
        self.candidate_rows = not spatial and (not analytic or bool(
            model.soft_vertex_count
            or any(body.has_nonround_geometry for body in model.bodies)
        ))
        self.terminal = False
        if model.data.dat_group is not None:
            raise ValueError("Joint block DAT does not support dependent MPM surfaces")
        bodies = rigid
        count = len(model.bodies)
        # The state and motion columns belong to bodies. Constraints are
        # indexed by edges and may share either endpoint, including a cycle.
        if (
            not 1 <= count <= 30
            or not model.contact.rigid_dat
            or any(b.mode not in ("static", "dynamic", "kinematic") for b in model.bodies)
            or (not model.soft_vertex_count and all(b.mode == "static" for b in model.bodies))
            or any(j.kind not in JOINT_ROWS for j in model.joints)
        ):
            raise ValueError(
                "Joint DAT requires a 1–30-body system with static, kinematic or dynamic bodies, "
                "moving bodies or soft points and rigid DAT enabled"
            )
        if bodies.anchor.shape[2] != 12:
            raise ValueError(
                "Joint block DAT requires affine_bodies=True; the 6D rigid LP was removed"
            )
        self.integration, self.rigid = integration, rigid
        self.candidates = candidates
        self.search_data, self.iteration, self.plane_table = (
            search_data,
            iteration,
            plane_table,
        )
        self.soft_count = model.soft_vertex_count
        worlds, n = integration.positions.shape[:2]
        nq = sum(body.mode != "static" for body in model.bodies)
        self.PrimitiveCount = sum(len(body.primitives) for body in model.bodies)
        self.has_coverage = not analytic or self.candidate_rows
        self.round_pairs = analytic and not self.candidate_rows and mesh_contacts
        if self.candidate_rows:
            # One plane cap per body and at most four endpoint rows per pair.
            rows = count + (4 * candidates.Coefficients.shape[1] if mesh_contacts else 0)
        elif analytic:
            rows = 2 * self.PrimitiveCount * len(model.planes)
            if self.round_pairs:
                # Each unordered primitive pair owns at most one candidate.
                pair_limit = self.PrimitiveCount * (self.PrimitiveCount - 1) // 2
                rows += min(pair_limit, candidates.Coefficients.shape[1])
        else:
            if search_data is None:
                raise ValueError("Joint block mesh contacts require search data")
            rows = 4 * search_data.capacity + n * len(model.planes)
        rows = max(1, rows + sum(JOINT_ROWS[j.kind][0] for j in model.joints))
        # Local Jacobi and final simplex materialize rows in disjoint phases.
        # Each phase writes all live rows before reading them.
        # Each warp stores two contiguous spans of endpoint values. Keep the
        # logical row limit exact, including a partial last tile.
        self.launch_budget = budget
        self.row_workers = budget.workers(max(rows, self.soft_count))
        self.row_shape = (worlds, nq, rows)
        tiles = (rows + 31) // 32
        local_slots = worlds * (tiles * 32 * 4 + rows * 8)
        # Each final row has 14 double coefficients (28 float slots).
        if final_rows or (self.candidate_rows and local_slots >= 1 << 18):
            self.row_storage = gpu.empty(max(local_slots, 28 * final_rows), sparse=True)
        else:
            self.row_storage = gpu.zeros(local_slots)
        offset = 0

        def take(*shape):
            nonlocal offset
            size = worlds * int(np.prod(shape))
            start, offset = offset, offset + size
            return self.row_storage[start:offset].view(worlds, *shape)

        self.Local, self.Raw = take(tiles, 64), take(tiles, 64)
        self.Bound, self.Budget = take(rows), take(rows)
        self.SoftId = take(rows, 2).view("int32")
        self.Soft, self.Scale = take(rows, 2), take(rows, 2)
        self.Rows = gpu.zeros((worlds,), dtype="int32")
        self.Work = gpu.zeros((worlds, 4), dtype="int32")
        if final_rows or defer_binding:
            self.initialize_propagation(passes, defer_binding=True)
        else:
            self.schedule_propagation(passes)
        self.bind_maximal_path(model)
