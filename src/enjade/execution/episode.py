"""In-place resets for fixed-topology environments. No solver or graph rebuild."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeGuard

import numpy as np
from numpy.typing import ArrayLike, NDArray

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import control_kernels, execution_kernels
from enjade.core.fields.spec import Field

if TYPE_CHECKING:
    from enjade.execution.device_run import JointBuffers, RunRecordingAlgo

if TYPE_CHECKING:
    from enjade.core.budget import MeshBudget
    from enjade.core.data import IntegrationData
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.contact_data import ContactHistoryData
    from enjade.core.layout.joint_data import JointData
    from enjade.core.layout.joints import JointModel
    from enjade.core.layout.rigid_data import RigidBodyStateData
    from enjade.execution.dual_state_step import DualStateSolve
    from enjade.execution.scheduler.execution import Execution

    class _Particles(Protocol):
        centers: gpu.Tensor
        status: gpu.Tensor

        def reset_pairs(self) -> Iterator[tuple[gpu.Tensor, gpu.Tensor]]: ...

    class _Rod(Protocol):
        nodes: gpu.Tensor
        initial: gpu.Tensor
        rest: gpu.Tensor
        original: gpu.Tensor
        status: gpu.Tensor
        load: gpu.Tensor
        command_buffer: gpu.Tensor
        gravity_load: gpu.Tensor

    class _Flow(Protocol):
        def reset_plan(self, plan: _Segments, /) -> None: ...

    from enjade.core.domain import MotionSamples
    from enjade.core.entity import Entity
    from enjade.core.layout.assembly_data import PlaneStateData

    class _DomainSamples(Protocol):
        @property
        def fields(self) -> Mapping[str, MotionSamples]: ...
        @property
        def entities(self) -> tuple[Entity, ...]: ...

    class _Geometry(Protocol):
        @property
        def joint_names(self) -> tuple[str, ...]: ...
        def material_slice(self, material: str) -> slice: ...
        @property
        def mpm(self) -> _Particles | None: ...
        @property
        def body_names(self) -> tuple[str, ...]: ...
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def soft_vertex_count(self) -> int: ...
        @property
        def joints(self) -> Sequence[JointModel]: ...

    class EpisodeWorld(Protocol):
        body_pose: gpu.Tensor

        @property
        def domains(self) -> Sequence[_DomainSamples]: ...
        def motion_field(self, kind: str) -> MotionSamples: ...

        initial: tuple[gpu.Tensor, gpu.Tensor]
        header: NDArray[np.int32]
        scalars: gpu.Tensor
        integers: gpu.Tensor
        cursor: gpu.Tensor
        degrees: gpu.Tensor
        initial_control: gpu.Tensor
        joint_control: gpu.Tensor
        joint_state: gpu.Tensor
        gravity: gpu.Tensor
        count: gpu.Tensor
        mesh_budget: MeshBudget | None
        contact_history: ContactHistoryData[gpu.Tensor] | None
        n: int
        body_dofs: int

        @property
        def has_solid(self) -> bool: ...
        @property
        def model(self) -> _Geometry: ...
        @property
        def rod(self) -> _Rod | None: ...
        @property
        def flow(self) -> _Flow | None: ...

    class EpisodeBatch(Protocol):
        contact_history: ContactHistoryData[gpu.Tensor]
        plane_data: PlaneStateData[gpu.Tensor]
        size: int
        integration: IntegrationData[gpu.Tensor]
        rigid_data: RigidBodyStateData[gpu.Tensor] | None
        joint_data: JointData[gpu.Tensor] | None

        @property
        def worlds(self) -> Sequence[EpisodeWorld]: ...

    class _Session(Protocol):
        execution: Execution
        warning_reset: gpu.Tensor | None

        @property
        def worlds(self) -> Sequence[EpisodeWorld]: ...
        @property
        def runtime_batches(self) -> Sequence[EpisodeBatch]: ...
        @property
        def num_envs(self) -> int: ...

    class _Run(Protocol):
        joint_io: JointBuffers | None
        independent: bool
        state: gpu.Tensor
        articulation_reset: ArticulationReset | None

        @property
        def simulation(self) -> _Session: ...
        @property
        def records(self) -> Sequence[RunRecordingAlgo]: ...
        @property
        def controller(self) -> object: ...
        @property
        def reset_mask(self) -> gpu.Tensor: ...
        def check_current(self) -> None: ...
        def reset(self, *, mask: gpu.Tensor) -> object: ...


@dataclass(frozen=True)
class InitialMotion:
    """Only the state with no existing immutable device copy needs a snapshot."""

    pose: gpu.Tensor | None
    velocity: gpu.Tensor | None
    rotation: gpu.Tensor | None
    joint: gpu.Tensor | None

    @classmethod
    def bind(
        cls,
        body: RigidBodyStateData[gpu.Tensor] | None,
        joint: JointData[gpu.Tensor] | None,
        body_dofs: int,
    ) -> InitialMotion:
        return cls(
            body.committed.clone() if body else None,
            body.velocity.clone() if body else None,
            body.rdot.clone() if body and body_dofs == 6 else None,
            joint.values.clone() if joint else None,
        )


def _id_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, (tuple, list))


def _validate_ids(entries: Sequence[object]) -> None:
    if any(isinstance(i, (bool, np.bool_)) for i in entries) and not all(
        isinstance(i, (bool, np.bool_)) for i in entries
    ):
        raise ValueError("Do not mix boolean masks and environment IDs")


def selection(
    n: int,
    device: gpu.Device,
    env_ids: ArrayLike | gpu.Tensor | None,
    mask: ArrayLike | gpu.Tensor | None,
) -> gpu.Tensor | NDArray[np.bool_]:
    """IDs are a host index set. CUDA callers supply a fixed-width dense mask."""
    if mask is not None and env_ids is not None:
        raise ValueError("Provide either env_ids or mask")
    if isinstance(env_ids, gpu.Tensor):
        if env_ids.dtype != "bool":
            raise ValueError("Use mask= for a CUDA int32 or uint8 reset mask")
        mask = env_ids
    if isinstance(mask, gpu.Tensor):
        if (
            mask.device != device
            or mask.shape != (n,)
            or mask.dtype not in ("bool", "int32", "uint8")
            or not mask.is_contiguous()
        ):
            raise ValueError(
                "Expected a contiguous CUDA bool, uint8 or int32 mask of length num_envs"
            )
        return mask
    if mask is not None:
        a = np.asarray(mask)
        if a.shape != (n,) or a.dtype.kind not in "biu":
            raise ValueError("Expected a boolean or integer mask of length num_envs")
        return a != 0
    if env_ids is None:
        return np.ones(n, dtype=bool)
    if _id_sequence(env_ids):
        _validate_ids(env_ids)
    ids = np.asarray(env_ids)
    if ids.dtype.kind == "b":
        if ids.shape != (n,):
            raise ValueError("Expected a boolean mask of length num_envs")
        return ids
    if ids.ndim > 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("Expected a vector of integer environment IDs")
    if np.any(ids < 0) or np.any(ids >= n):
        raise IndexError("Environment ID out of bounds")
    selected = np.zeros(n, dtype=bool)
    if ids.size:
        selected[ids] = True
    return selected


def _apply(table: gpu.Tensor, mask: gpu.Tensor, workers: int) -> None:
    byte = mask.element_size() == 1
    ops = execution_kernels().segments.kernel
    kernel = ops.restore_bytes if byte else ops.restore
    kernel(
        table.cute_flat,
        mask.view("uint8").cute_flat if byte else mask.cute_flat,
        len(table),
        min(len(table), workers),
        gpu.current_stream().native_handle,
    )


class _Segments:
    """Build the segment table once per binding. All counts are in 32-bit words."""

    def __init__(self):
        self.rows: list[tuple[int, ...]] = []
        self.world = 0

    def write(
        self,
        dst: gpu.Tensor,
        src: gpu.Tensor | None = None,
        *,
        first: int = 0,
        increment: int = 0,
    ) -> None:
        if not dst.numel():
            return
        stride = 1
        if not dst.is_contiguous():
            if dst.ndim != 1 or dst.element_size() != 4:
                raise ValueError("Unsupported episode reset layout")
            stride = dst.strides[0]
        size = dst.numel() * dst.element_size()
        if size % 4 or dst.data_ptr() % 4:
            raise ValueError("Unaligned episode reset buffer")
        if src is not None and (
            src.data_ptr() % 4
            or not src.is_contiguous()
            or src.dtype != dst.dtype
            or src.numel() != dst.numel()
            or src.device != dst.device
        ):
            raise ValueError("Incompatible episode reset source")
        # Split long rows so a single contact-heavy world can use multiple SMs.
        words = size // 4
        for start in range(0, words, 4096):
            self.rows.append(
                (
                    dst.data_ptr() + 4 * start * stride,
                    src.data_ptr() + 4 * start if src is not None else 0,
                    min(4096, words - start),
                    self.world,
                    first + increment * start,
                    increment,
                    stride,
                )
            )

    def zero(self, *buffers: gpu.Tensor) -> None:
        for buf in buffers:
            self.write(buf)

    def ones(self, buf: gpu.Tensor) -> None:
        self.write(buf, first=0x3F800000)  # float32 1

    def mesh_history(
        self, h: ContactHistoryData[gpu.Tensor], *, snapshot: bool = False
    ) -> None:
        cap = len(h.free)
        self.zero(
            h.control, h.seen, h.state, h.previous, h.numeric_counts, h.corner_masks
        )
        for buf in (h.ids, h.rows, h.order_rank, h.response_heads[: 3 * cap]):
            self.write(buf, first=-1)
        self.write(h.free_count, first=cap)
        self.write(h.free, first=cap - 1, increment=-1)
        self.write(h.response_heads[3 * cap : 4 * cap], increment=1)
        self.zero(h.response_heads[4 * cap :])
        if snapshot:
            # A replay can reuse live contact slots. Preserve their payload,
            # including the geometry referenced by response_heads.
            self.zero(h.keys, h.weights, h.data, h.response_geometry)
            return
        for col in (8, 9):
            self.write(h.response_geometry[:, col], first=-1)

    def contacts(
        self,
        history: ContactHistoryData[gpu.Tensor],
        vertices: int,
        solver: DualStateSolve,
        *,
        snapshot: bool = False,
    ) -> None:
        self.mesh_history(history, snapshot=snapshot)
        p = solver.plane.data
        assert p.compliance is not None and p.tangent_compliance is not None
        self.zero(
            p.active,
            p.state,
            p.previous_normals,
            p.counts,
            p.recovered,
            p.compliance,
            p.tangent_compliance,
            solver.contact.compliance,
            solver.contact.tangent_compliance,
        )
        if snapshot:
            return
        # Restore the original intervals and allocator together. Static BSR
        # rows are preassembled once, and dense rows never change capacity.
        a = solver.assembly
        data, reserve = a.data, a.initial_reserve
        starts = solver.local.data.contact_offsets[0]
        self.write(*a.initial_arena)
        self.write(data.reserve[:vertices], first=reserve)
        self.write(starts[:-1], increment=reserve)
        self.write(data.contact_ends, increment=reserve)
        self.zero(starts[-1:], data.reserve[vertices:])
        if a.initial_bounds is not None:
            self.write(data.bounds, a.initial_bounds)
        if not data.is_mpm and a.dynamic_pattern and not a.dense_rows:
            self.zero(data.rows)
        self.invalidate_search(solver)

    def invalidate_caches(self, solver: DualStateSolve) -> None:
        # Trial rollback keeps live reservations within the same episode.
        starts = solver.local.data.contact_offsets[0]
        self.write(solver.assembly.data.contact_ends, starts[:-1])
        self.zero(starts[-1:])
        self.invalidate_search(solver)

    def invalidate_search(self, solver: DualStateSolve) -> None:
        pages = solver.dat.search_data
        self.zero(pages.Sizes)
        if solver.dat.search_builder is not None:
            self.write(pages.Heads, first=-1)
            self.zero(
                pages.Lengths,
                pages.Mask,
                pages.Changed,
                pages.DependencyMask,
                pages.State,
                pages.control,
                pages.saved_settings,
                pages.anchor,
                pages.point_motion,
                pages.search_motion,
                pages.cache_motion,
                pages.node_dirty,
                pages.vertex_dirty,
                pages.query_sizes,
            )

    def motion(
        self,
        w: EpisodeWorld,
        batch: EpisodeBatch,
        solver: DualStateSolve,
        io: JointBuffers | None = None,
    ):
        for dst, initial in solver.plastic_reset:
            self.write(dst, initial)
        position, velocity = w.initial
        x = batch.integration
        for dest in (x.positions, x.trial, x.anchor, x.target):
            self.write(dest, position)
        for field in (Field.old_q, Field.inertia, Field.reference):
            start = int(w.header[field])
            self.write(w.scalars[start : start + position.numel()], position)
        self.write(x.velocity, velocity)
        self.zero(
            x.force,
            x.displacement,
            x.status,
            w.cursor,
            w.degrees,
            solver.assembly.data.diagnostic,
        )
        if solver.pcg.history is not None:
            self.zero(solver.pcg.history)
        self.ones(x.factors)
        self.zero(
            w.integers[Field.candidate_count : Field.contact_count + 1],
            w.integers[Field.dat_vertex_count : Field.dat_vertex_count + 1],
        )
        initial_motion = solver.initial_motion
        body = batch.rigid_data
        if body is not None:
            for dest in (
                body.committed,
                body.prior,
                body.trial,
                body.anchor,
                body.target,
            ):
                self.write(dest, initial_motion.pose)
            self.write(body.velocity, initial_motion.velocity)
            if initial_motion.rotation is not None:
                self.write(body.rdot, initial_motion.rotation)
            self.zero(body.force, body.motion, body.curve, body.plane_tangent)
            self.ones(body.factor)
        joint = batch.joint_data
        if joint is not None:
            self.write(joint.values, initial_motion.joint)
            if io is None:
                self.write(joint.control, w.initial_control)
            else:
                self.write(joint.control, io.controls[self.world])
                for field in range(3):
                    self.write(
                        io.planes[field, self.world], io.initial[field, self.world]
                    )
            self.zero(joint.multiplier, joint.error, joint.response)
        if w.rod is not None:
            self.write(w.rod.nodes, w.rod.initial)
            self.write(w.rod.rest, w.rod.original)
            self.zero(w.rod.status)
        mpm = w.model.mpm
        if mpm is not None:
            for dst, src in mpm.reset_pairs():
                self.write(dst, src)
            self.zero(mpm.centers, mpm.status)

    def recording(
        self,
        w: EpisodeWorld,
        start: InitialMotion | None,
        record: RunRecordingAlgo,
        io: JointBuffers | None = None,
    ):
        # Only the prefix through the device clock is valid. Row zero starts
        # the new episode, subsequent launches overwrite the old suffix.
        for dst, src in record.origins.values():
            self.write(dst, src)
        if start is None:
            return
        self.write(record.positions[0], w.initial[0])
        if start.pose is not None:
            self.write(record.poses[0], start.pose)
        if start.joint is not None:
            self.write(
                record.controls[0],
                w.initial_control if io is None else io.controls[self.world],
            )
            self.write(record.joint_states[0], start.joint)
        self.zero(
            record.joint_errors[0],
            record.body_loads[0],
            record.body_forces[0],
            record.body_contacts[0],
            record.reactions[0],
            record.plane_load[0],
        )


def clear_mesh_history(history: ContactHistoryData[gpu.Tensor]) -> None:
    plan = _Segments()
    plan.mesh_history(history)
    table = gpu.tensor(np.asarray(plan.rows, dtype=np.int64))
    _apply(table, gpu.ones(1, dtype="uint8"), len(table))


class StepCheckpoint:
    """Snapshot a coupled world between fixed-point trials, without host transfers."""

    def __init__(self, sim: _Session, *extra: gpu.Tensor | None, index: int = 0):
        budget = sim.worlds[index].mesh_budget
        assert budget is not None
        self.workers = budget.share
        solver = sim.execution.solvers[index]
        plan = _Segments()
        plan.motion(sim.worlds[index], sim.runtime_batches[index], solver)
        world = sim.worlds[index]
        assert world.contact_history is not None
        plan.contacts(world.contact_history, world.n, solver, snapshot=True)
        plan.zero(sim.execution.counters[index], *(x for x in extra if x is not None))
        self.count = len(plan.rows)
        # Restore live state and invalidate overwritten search pages in one launch.
        plan.invalidate_caches(solver)
        rows = np.asarray(plan.rows, np.int64)
        live = rows[: self.count]
        words = live[:, 2]
        self.data = gpu.empty(int(words.sum()), dtype="int32")
        live[:, 1] = self.data.data_ptr() + 4 * (np.cumsum(words) - words)
        self.table = gpu.tensor(rows)
        self.mask = gpu.ones(1, dtype="int32")
        self.save_kernel = gpu.BoundLaunch(
            execution_kernels().segments.kernel.save,
            self.table.cute_flat,
            self.mask.cute_flat,
            self.count,
            min(self.count, self.workers),
        )

    def save(self):
        self.save_kernel()

    def restore(self):
        _apply(self.table, self.mask, self.workers)


class EpisodeReset:
    """The table borrows pointers from one solver generation and optional run."""

    def __init__(self, sim: _Session, run: _Run | None):
        plan = _Segments()
        budget = sim.worlds[0].mesh_budget
        assert budget is not None
        self.workers = budget.blocks
        for i, w in enumerate(sim.worlds):
            plan.world = i
            if sim.warning_reset is not None:
                plan.write(sim.warning_reset[i : i + 1], first=1)
            motion = None
            if w.has_solid:
                solver = sim.execution.solvers[i]
                motion = solver.initial_motion
                plan.motion(
                    w,
                    sim.runtime_batches[i],
                    solver,
                    run.joint_io if run is not None else None,
                )
                if w.rod is not None:
                    plan.zero(w.rod.command_buffer)
                    plan.write(w.rod.load, w.rod.gravity_load)
                assert w.contact_history is not None
                plan.contacts(w.contact_history, w.n, solver)
                plan.zero(
                    sim.execution.counters[i],
                    *solver.dat_counters,
                    *solver.ccd_counters,
                )
            else:
                plan.zero(w.count)
            if w.flow is not None:
                w.flow.reset_plan(plan)
            if run is not None:
                if run.independent or i == 0:
                    plan.zero(run.state[i])
                if run.records:
                    plan.recording(
                        w,
                        motion,
                        run.records[i],
                        run.joint_io,
                    )
        self.table = gpu.tensor(np.asarray(plan.rows, dtype=np.int64))
        self._host_mask = gpu.empty(sim.num_envs, dtype="uint8")
        self.done = gpu.zeros(sim.num_envs, dtype="bool")

    def launch(self, selected: ArrayLike | gpu.Tensor, run: _Run | None = None):
        if isinstance(selected, gpu.Tensor):
            mask = selected
        else:
            mask = self._host_mask.copy_(selected)
        _apply(self.table, mask, self.workers)
        if run is not None and run.articulation_reset is not None:
            run.articulation_reset.restore_defaults(mask)


class ArticulationReset:
    """Scatter staged rigid poses, rates and surface samples after an episode reset.

    Callers provide mutually consistent full-width tables in model order. Only
    selected rows are consumed. The immutable model, solver graph and initial
    cloth configuration survive writes. No CPU copies or pointer rebinding.
    """

    def __init__(self, run: _Run):
        sim = run.simulation
        if run.joint_io is None or run.records or run.controller is not None:
            raise ValueError(
                "Articulation reset requires joint_io without recording or controllers"
            )
        first = sim.worlds[0]
        budget = first.mesh_budget
        assert budget is not None
        self.workers = budget.blocks
        if any(
            w.body_dofs != 6
            or w.model.mpm is not None
            or w.n != first.n
            or len(w.model.bodies) != len(first.model.bodies)
            or w.model.body_names != first.model.body_names
            or w.model.soft_vertex_count != first.model.soft_vertex_count
            for w in sim.worlds
        ):
            raise ValueError("Expected matching 6D articulations without particles")
        self.run = run
        n, b, j = sim.num_envs, len(first.model.bodies), len(first.model.joints)
        soft = first.model.soft_vertex_count
        self.pose = gpu.empty((n, b, 7))
        self.velocity = gpu.empty((n, b, 3))
        self.rdot = gpu.empty((n, b, 3, 3))
        self.positions = gpu.empty((n, first.n - soft, 3))
        self.speeds = gpu.empty((n, first.n - soft, 3))
        self.qpos = gpu.empty((n, j))
        self.qvel = gpu.empty((n, j))
        self.gains = gpu.empty((n, 2, j))
        self.gravity = gpu.empty((n, 3))
        self.mass = gpu.empty((n, b))
        self._gravity0 = gpu.empty_like(self.gravity)
        self._mass0 = gpu.empty_like(self.mass)
        plan, defaults = _Segments(), _Segments()
        for i, (w, batch) in enumerate(
            zip(sim.worlds, sim.runtime_batches, strict=True)
        ):
            plan.world = defaults.world = i
            body = batch.rigid_data
            assert body is not None
            x = batch.integration
            self.pose[i].copy_(body.committed[0])
            self.velocity[i].zero_()
            for dest in (
                body.committed,
                body.prior,
                body.anchor,
                body.trial,
                body.target,
            ):
                plan.write(dest, self.pose[i])
            plan.write(body.velocity, self.velocity[i])
            plan.write(body.rdot, self.rdot[i])
            for dest in (x.positions, x.trial, x.anchor, x.target):
                plan.write(dest[0, soft:], self.positions[i])
            plan.write(x.velocity[0, soft:], self.speeds[i])
            for field in (Field.old_q, Field.inertia, Field.reference):
                start = int(w.header[field]) + 3 * soft
                plan.write(
                    w.scalars[start : start + self.positions[i].numel()],
                    self.positions[i],
                )
            for k, src in enumerate((self.qpos[i], self.qpos[i], self.qvel[i])):
                plan.write(w.joint_state[:, k], src)
            plan.write(run.joint_io.qpos[i], self.qpos[i])
            plan.write(run.joint_io.qvel[i], self.qvel[i])
            for k in range(2):
                plan.write(w.joint_control[:, 3 + k], self.gains[i, k])
            self._gravity0[i].copy_(w.gravity)
            self._mass0[i].copy_(body.params[0, :, 0])
            defaults.write(w.gravity, self._gravity0[i])
            defaults.write(body.params[0, :, 0], self._mass0[i])
            plan.write(w.gravity, self.gravity[i])
            plan.write(body.params[0, :, 0], self.mass[i])
        self.table = gpu.tensor(np.asarray(plan.rows, dtype=np.int64))
        self.defaults = gpu.tensor(np.asarray(defaults.rows, dtype=np.int64))
        self.mask = run.reset_mask
        self.angular = gpu.zeros((n, b, 3))
        self._projection: gpu.Graph | None = None

    def _bind_projection(self) -> gpu.Graph:
        """Bind the native joint frames and surface point tables of each world."""
        kernels = control_kernels().kernel
        self._orders: list[gpu.Tensor] = []
        calls: list[gpu.BoundLaunch] = []
        for i, batch in enumerate(self.run.simulation.runtime_batches):
            model = batch.worlds[0].model
            joints = model.joints
            if (
                len(joints) != self.qpos.shape[1]
                or any(j.kind not in ("revolute", "prismatic") for j in joints)
                or len({j.child for j in joints}) != len(joints)
            ):
                raise ValueError("Expected a tree of scalar joints")
            pending = set(range(len(joints)))
            ready = {-1} | (set(range(len(model.bodies))) - {j.child for j in joints})
            order: list[int] = []
            while pending:
                level = sorted(k for k in pending if joints[k].parent in ready)
                if not level:
                    raise ValueError("Cyclic joint tree")
                order.extend(level)
                ready.update(joints[k].child for k in level)
                pending.difference_update(level)
            self._orders.append(gpu.tensor(np.asarray(order, dtype=np.int32)))
            jd = batch.joint_data
            assert jd is not None and batch.rigid_data is not None
            row = slice(i, i + 1)
            joint_args = (
                self.pose[row],
                jd.ids,
                jd.frames,
                self._orders[-1],
                self.qpos[row],
                self.qvel[row],
                self.velocity[row],
                self.angular[row],
                self.rdot[row],
            )
            calls.append(
                gpu.BoundLaunch(
                    kernels.reset_joints, *(x.as_cute() for x in joint_args)
                )
            )
            if self.positions.shape[1]:
                # Model.load may leave vertex_body on the host. The world already
                # owns its device copy for the lifetime of this captured graph.
                world = batch.worlds[0]
                start = int(world.header[Field.vertex_body]) + model.soft_vertex_count
                owners = world.integers[start : start + self.positions.shape[1]]
                surface_args = (
                    self.pose[row],
                    self.velocity[row],
                    self.rdot[row],
                    batch.rigid_data.points,
                    owners,
                    self.positions[row],
                    self.speeds[row],
                )
                calls.append(
                    gpu.BoundLaunch(
                        kernels.reset_surface, *(x.as_cute() for x in surface_args)
                    )
                )
        graph = gpu.Graph()

        def record_commands():
            for call in calls:
                call()

        graph.capture(record_commands)
        return graph

    def commit_joints(self):
        """Expand staged joint coordinates and root COM pose/world twist before commit."""
        self.run.check_current()
        if self._projection is None:
            self._projection = self._bind_projection()
        self._projection.replay()
        self.commit()

    def restore_defaults(self, mask: gpu.Tensor):
        _apply(self.defaults, mask, self.workers)

    def commit(self):
        """Submit the staged state on the current stream using the full boolean mask."""
        self.run.reset(mask=self.mask)
        _apply(self.table, self.mask, self.workers)
