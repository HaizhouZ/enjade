"""In-place resets for fixed-topology environments. No solver or graph rebuild."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field


@dataclass(frozen=True)
class InitialMotion:
    """Only the state with no existing immutable device copy needs a snapshot."""

    pose: gpu.Tensor | None
    velocity: gpu.Tensor | None
    rotation: gpu.Tensor | None
    joint: gpu.Tensor | None

    @classmethod
    def bind(cls, batch):
        body = batch.rigid_data
        joint = batch.joint_data
        return cls(
            body.committed.clone() if body else None,
            body.velocity.clone() if body else None,
            body.rdot.clone() if body and batch.worlds[0].body_dofs == 6 else None,
            joint.values.clone() if joint else None,
        )


def selection(sim, env_ids, mask):
    """IDs are a host index set. CUDA callers supply a fixed-width dense mask."""
    n = sim.num_envs
    if mask is not None and env_ids is not None:
        raise ValueError("Provide either env_ids or mask")
    if isinstance(env_ids, gpu.Tensor):
        if env_ids.dtype != "bool":
            raise ValueError("Use mask= for a CUDA int32 or uint8 reset mask")
        mask = env_ids
    if isinstance(mask, gpu.Tensor):
        if (mask.device != sim._status.device or mask.shape != (n,) or
                mask.dtype not in ("bool", "int32", "uint8") or not mask.is_contiguous()):
            raise ValueError("Expected a contiguous CUDA bool, uint8 or int32 mask of length num_envs")
        return mask
    if mask is not None:
        a = np.asarray(mask)
        if a.shape != (n,) or a.dtype.kind not in "biu":
            raise ValueError("Expected a boolean or integer mask of length num_envs")
        return a != 0
    if env_ids is None:
        return np.ones(n, dtype=bool)
    if isinstance(env_ids, (tuple, list)) and any(isinstance(i, (bool, np.bool_)) for i in env_ids):
        if not all(isinstance(i, (bool, np.bool_)) for i in env_ids):
            raise ValueError("Do not mix boolean masks and environment IDs")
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


def _apply(table, mask, workers):
    byte = mask.element_size() == 1
    kernel = programs().solver.segments.segments(False, byte)
    kernel(table.cute_flat, mask.view("uint8").cute_flat if byte else mask.cute_flat,
           len(table), min(len(table), workers), gpu.current_stream().native_handle)


class _Segments:
    """Build the segment table once per binding. All counts are in 32-bit words."""

    def __init__(self):
        self.rows: list[tuple[int, ...]] = []
        self.world = 0

    def write(self, dst, src=None, *, first=0, increment=0):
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
        if src is not None and (src.data_ptr() % 4 or not src.is_contiguous() or src.dtype != dst.dtype
                                or src.numel() != dst.numel() or src.device != dst.device):
            raise ValueError("Incompatible episode reset source")
        # Split long rows so a single contact-heavy world can use multiple SMs.
        words = size // 4
        for start in range(0, words, 4096):
            self.rows.append((dst.data_ptr() + 4 * start * stride,
                              src.data_ptr() + 4 * start if src is not None else 0,
                              min(4096, words - start), self.world,
                              first + increment * start, increment, stride))

    def zero(self, *buffers):
        for buf in buffers:
            self.write(buf)

    def ones(self, buf):
        self.write(buf, first=0x3f800000)  # float32 1

    def contacts(self, w, solver, *, snapshot=False):
        h, p = w.contact_history, solver.plane.data
        cap = w.cap
        self.zero(h.control, h.seen, h.state, h.previous, h.numeric_counts, h.corner_masks,
                  p.active, p.state, p.depth, p.previous_normals, p.counts, p.recovered,
                  p.compliance, p.tangent_compliance, solver.contact.compliance,
                  solver.contact.tangent_compliance)
        for buf in (h.ids, h.rows, h.order_rank, h.response_heads[:3 * cap]):
            self.write(buf, first=-1)
        self.write(h.free_count, first=cap)
        self.write(h.free, first=cap - 1, increment=-1)
        self.write(h.response_heads[3 * cap:4 * cap], increment=1)
        self.zero(h.response_heads[4 * cap:])
        if snapshot:
            # A replay can reuse live contact slots. Preserve their payload,
            # including the geometry referenced by response_heads.
            self.zero(h.keys, h.weights, h.data, h.response_geometry)
            return
        for col in (8, 9):
            self.write(h.response_geometry[:, col], first=-1)

        # Restore the original intervals and allocator together. Static BSR
        # rows are preassembled once, and dense rows never change capacity.
        a = solver.assembly
        data, reserve = a.data, a.initial_reserve
        starts = solver.local.data.contact_offsets[0]
        self.write(*a.initial_arena)
        self.write(data.reserve[:w.n], first=reserve)
        self.write(starts[:-1], increment=reserve)
        self.write(data.contact_ends, increment=reserve)
        self.zero(starts[-1:], data.reserve[w.n:])
        if a.initial_bounds is not None:
            self.write(data.bounds, a.initial_bounds)
        if not data.is_mpm and a.dynamic_pattern and not a.dense_rows:
            self.zero(data.rows)
        self.invalidate_search(solver)

    def invalidate_caches(self, solver):
        # Trial rollback keeps live reservations within the same episode.
        starts = solver.local.data.contact_offsets[0]
        self.write(solver.assembly.data.contact_ends, starts[:-1])
        self.zero(starts[-1:])
        self.invalidate_search(solver)

    def invalidate_search(self, solver):
        pages = solver.dat.search_data
        self.zero(pages.Sizes)
        if solver.dat.search_builder is not None:
            self.write(pages.Heads, first=-1)
            self.zero(pages.Lengths, pages.Mask, pages.Changed, pages.DependencyMask,
                      pages.State, pages.control, pages.saved_settings, pages.anchor,
                      pages.point_motion, pages.search_motion, pages.cache_motion,
                      pages.node_dirty, pages.vertex_dirty, pages.query_sizes)

    def motion(self, w, batch, solver, io=None):
        for dst, initial in solver.plastic_reset:
            self.write(dst, initial)
        position, velocity = w.initial
        x = batch.integration
        for dest in (x.positions, x.trial, x.anchor, x.target):
            self.write(dest, position)
        for field in (Field.old_q, Field.inertia, Field.reference):
            start = int(w.header[field])
            self.write(w.scalars[start:start + position.numel()], position)
        self.write(x.velocity, velocity)
        self.zero(x.force, x.displacement, x.status, w.cursor, w.degrees,
                  solver.assembly.data.diagnostic)
        if solver.pcg.history is not None:
            self.zero(solver.pcg.history)
        self.ones(x.factors)
        self.zero(w.integers[Field.candidate_count:Field.contact_count + 1],
                  w.integers[Field.dat_vertex_count:Field.dat_vertex_count + 1])
        start = solver.initial_motion
        body = batch.rigid_data
        if body is not None:
            for dest in (body.committed, body.prior, body.trial, body.anchor, body.target):
                self.write(dest, start.pose)
            self.write(body.velocity, start.velocity)
            if start.rotation is not None:
                self.write(body.rdot, start.rotation)
            self.zero(body.force, body.motion, body.curve, body.plane_tangent)
            self.ones(body.factor)
        joint = batch.joint_data
        if joint is not None:
            self.write(joint.values, start.joint)
            if io is None:
                self.write(joint.control, w.initial_control)
            else:
                self.write(joint.control, io.controls[self.world])
                for field in range(3):
                    self.write(io.planes[field, self.world], io.initial[field, self.world])
            self.zero(joint.multiplier, joint.error, joint.response)
        if w.rod is not None:
            self.write(w.rod.nodes, w.rod.initial)
            self.write(w.rod.rest, w.rod.original)
            self.zero(w.rod.status)
        if w.bonds is not None:
            self.zero(w.bonds._device.peak, w.bonds._device.error)
        mpm = w.model.mpm
        if mpm is not None:
            for dst, src in mpm.reset_pairs():
                self.write(dst, src)
            self.zero(mpm.centers, mpm.status)

    def recording(self, w, start, record, io=None):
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
            self.write(record.controls[0], w.initial_control if io is None else io.controls[self.world])
            self.write(record.joint_states[0], start.joint)
        self.zero(record.joint_errors[0], record.body_loads[0], record.body_forces[0],
                  record.body_contacts[0], record.reactions[0], record.plane_load[0])


class StepCheckpoint:
    """Snapshot a coupled world between fixed-point trials, without host transfers."""

    def __init__(self, sim, *extra, index=0):
        self.workers = sim.worlds[index].mesh_budget.share
        solver = sim._solvers[index]
        plan = _Segments()
        plan.motion(sim.worlds[index], sim.runtime_batches[index], solver)
        plan.contacts(sim.worlds[index], solver, snapshot=True)
        plan.zero(sim._execution.counters[index], *(x for x in extra if x is not None))
        self.count = len(plan.rows)
        # Restore live state and invalidate overwritten search pages in one launch.
        plan.invalidate_caches(solver)
        rows = np.asarray(plan.rows, np.int64)
        live = rows[:self.count]
        words = live[:, 2]
        self.data = gpu.empty(int(words.sum()), dtype="int32")
        live[:, 1] = self.data.data_ptr() + 4 * (np.cumsum(words) - words)
        self.table = gpu.tensor(rows)
        self.mask = gpu.ones(1, dtype="int32")
        self.save_kernel = gpu.BoundLaunch(
            programs().solver.segments.segments(True, False), self.table.cute_flat,
            self.mask.cute_flat, self.count, min(self.count, self.workers),
        )

    def save(self):
        self.save_kernel()

    def restore(self):
        _apply(self.table, self.mask, self.workers)


class EpisodeReset:
    """The table borrows pointers from one solver generation and optional run."""

    def __init__(self, sim, run):
        plan = _Segments()
        self.workers = sim.worlds[0].mesh_budget.blocks
        for i, w in enumerate(sim.worlds):
            plan.world = i
            if sim._warning_reset is not None:
                plan.write(sim._warning_reset[i:i+1], first=1)
            if w.has_solid:
                solver = sim._solvers[i]
                plan.motion(w, sim.runtime_batches[i], solver, run.joint_io if run is not None else None)
                if w.rod is not None:
                    plan.zero(w.rod._commands)
                    plan.write(w.rod.load, w.rod._gravity_load)
                if w.fem_topology is not None:
                    state = w.fem_topology
                    for dst, src in state.initial:
                        plan.write(dst, src)
                plan.contacts(w, solver)
                plan.zero(sim._execution.counters[i], *solver.dat_counters, *solver.ccd_counters)
            else:
                plan.zero(w.count)
            if w.flow is not None:
                w.flow._reset_plan(plan)
            if run is not None:
                if run.independent or i == 0:
                    plan.zero(run.state[i])
                if run.records:
                    plan.recording(w, solver.initial_motion if w.has_solid else None, run.records[i], run.joint_io)
        self.table = gpu.tensor(np.asarray(plan.rows, dtype=np.int64))
        self._host_mask = gpu.empty(sim.num_envs, dtype="uint8")
        self.done = gpu.zeros(sim.num_envs, dtype="bool")

    def launch(self, selected, run=None):
        if isinstance(selected, gpu.Tensor):
            mask = selected
        else:
            mask = self._host_mask.copy_(selected)
        _apply(self.table, mask, self.workers)
        if run is not None and run._articulation_reset is not None:
            run._articulation_reset.restore_defaults(mask)


class ArticulationReset:
    """Scatter staged rigid poses, rates and surface samples after an episode reset.

    Callers provide mutually consistent full-width tables in model order. Only
    selected rows are consumed. The immutable model, solver graph and initial
    cloth configuration survive writes. No CPU copies or pointer rebinding.
    """

    def __init__(self, run):
        sim = run.simulation
        if run.joint_io is None or run.records or run.controller is not None:
            raise ValueError("Articulation reset requires joint_io without recording or controllers")
        first = sim.worlds[0]
        self.workers = first.mesh_budget.blocks
        if any(w.body_dofs != 6 or w.model.mpm is not None or w.n != first.n or
               w.model.body_names != first.model.body_names or
               w.model.soft_vertex_count != first.model.soft_vertex_count for w in sim.worlds):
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
        for i, (w, batch) in enumerate(zip(sim.worlds, sim.runtime_batches, strict=True)):
            plan.world = defaults.world = i
            body = batch.rigid_data
            x = batch.integration
            self.pose[i].copy_(body.committed[0])
            self.velocity[i].zero_()
            for dest in (body.committed, body.prior, body.anchor, body.trial, body.target):
                plan.write(dest, self.pose[i])
            plan.write(body.velocity, self.velocity[i])
            plan.write(body.rdot, self.rdot[i])
            for dest in (x.positions, x.trial, x.anchor, x.target):
                plan.write(dest[0, soft:], self.positions[i])
            plan.write(x.velocity[0, soft:], self.speeds[i])
            for field in (Field.old_q, Field.inertia, Field.reference):
                start = int(w.header[field]) + 3 * soft
                plan.write(w.scalars[start:start + self.positions[i].numel()], self.positions[i])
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
        kernels = programs().model.control
        self._orders = []
        calls = []
        for i, batch in enumerate(self.run.simulation.runtime_batches):
            model = batch.worlds[0].model
            joints = model.joints
            if (len(joints) != self.qpos.shape[1]
                    or any(j.kind not in ("revolute", "prismatic") for j in joints)
                    or len({j.child for j in joints}) != len(joints)):
                raise ValueError("Expected a tree of scalar joints")
            pending = set(range(len(joints)))
            ready = {-1} | (set(range(len(model.bodies))) - {j.child for j in joints})
            order = []
            while pending:
                level = sorted(k for k in pending if joints[k].parent in ready)
                if not level:
                    raise ValueError("Cyclic joint tree")
                order.extend(level)
                ready.update(joints[k].child for k in level)
                pending.difference_update(level)
            self._orders.append(gpu.tensor(np.asarray(order, dtype=np.int32)))
            jd = batch.joint_data
            row = slice(i, i + 1)
            joint_args = (
                self.pose[row], jd.ids, jd.frames, self._orders[-1], self.qpos[row],
                self.qvel[row], self.velocity[row], self.angular[row], self.rdot[row],
            )
            calls.append(gpu.BoundLaunch(kernels.reset_joints, *(x.as_cute() for x in joint_args)))
            if self.positions.shape[1]:
                # Model.load may leave vertex_body on the host. The world already
                # owns its device copy for the lifetime of this captured graph.
                world = batch.worlds[0]
                start = int(world.header[Field.vertex_body]) + model.soft_vertex_count
                owners = world.integers[start:start + self.positions.shape[1]]
                surface_args = (
                    self.pose[row], self.velocity[row], self.rdot[row], batch.rigid_data.points,
                    owners, self.positions[row], self.speeds[row],
                )
                calls.append(gpu.BoundLaunch(kernels.reset_surface, *(x.as_cute() for x in surface_args)))
        graph = gpu.Graph()
        with graph.capture():
            for call in calls:
                call()
        return graph

    def commit_joints(self):
        """Expand staged joint coordinates and root COM pose/world twist before commit."""
        self.run._check_current()
        if self._projection is None:
            self._projection = self._bind_projection()
        self._projection.replay()
        self.commit()

    def restore_defaults(self, mask):
        _apply(self.defaults, mask, self.workers)

    def commit(self):
        """Submit the staged state on the current stream using the full boolean mask."""
        self.run.reset(mask=self.mask)
        _apply(self.table, self.mask, self.workers)
