"""In-place resets for fixed-topology environments. No solver or graph rebuild."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from enjade.aot.library import load_runtime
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


@lru_cache(maxsize=1)
def _kernel():
    fn = load_runtime()[0].vertex_reset_episodes
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = (ptr, integer, ptr, integer, ptr)
    fn.restype = integer
    return fn


class _Segments:
    """Build the reset.cu table once per binding. All counts are in 32-bit words."""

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

    def contacts(self, w, solver):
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
        for col in (8, 9):
            self.write(h.response_geometry[:, col], first=-1)

        # Keep the arena reservations. Empty every incident range, then epoch
        # one rebuilds the active sparsity pattern from the next contact set.
        starts = solver.local.data.contact_offsets[0]
        self.write(solver.assembly.data.contact_ends, starts[:-1])
        self.zero(starts[-1:])
        pages = solver.dat.search_data
        self.zero(pages.Sizes)
        if solver.dat.search_builder is not None:
            self.write(pages.Heads, first=-1)
            self.zero(pages.Lengths, pages.Mask, pages.Changed, pages.DependencyMask,
                      pages.State, pages.control, pages.saved_settings, pages.anchor,
                      pages.point_motion, pages.search_motion, pages.cache_motion,
                      pages.node_dirty, pages.vertex_dirty, pages.query_sizes)

    def motion(self, w, batch, solver):
        position, velocity = w.initial
        x = batch.integration
        for dest in (x.positions, x.trial, x.anchor, x.target):
            self.write(dest, position)
        for field in (Field.old_q, Field.inertia, Field.reference):
            start = int(w.header[field])
            self.write(w.scalars[start:start + position.numel()], position)
        self.write(x.velocity, velocity)
        self.zero(x.force, x.displacement, x.status, w.cursor, w.degrees,
                  solver.assembly.data.diagnostic, solver.pcg.history)
        self.ones(x.factors)
        self.write(x.keys, first=-1)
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
            self.write(joint.control, w.initial_control)
            self.zero(joint.multiplier, joint.error, joint.response)
        mpm = w.model.mpm
        if mpm is not None:
            self.write(mpm.x, mpm.initial_x)
            self.write(mpm.v, mpm.initial_v)
            self.write(mpm.F, mpm.initial_F)
            self.write(mpm.G, mpm.initial_G)
            if mpm.is_plastic:
                self.write(mpm.plastic_volume, mpm.initial_plastic_volume)
            self.zero(mpm.centers, mpm.status)

    def recording(self, w, start, record):
        # Only the prefix through the device clock is valid. Row zero starts
        # the new episode, subsequent launches overwrite the old suffix.
        self.write(record.positions[0], w.initial[0])
        if start.pose is not None:
            self.write(record.poses[0], start.pose)
        if start.joint is not None:
            self.write(record.controls[0], w.initial_control)
            self.write(record.joint_states[0], start.joint)
        self.zero(record.joint_errors[0], record.body_loads[0], record.body_forces[0],
                  record.body_contacts[0], record.reactions[0], record.plane_load[0])


class EpisodeReset:
    """The table borrows pointers from one solver generation and optional run."""

    def __init__(self, sim, run):
        plan = _Segments()
        for i, (w, batch, solver) in enumerate(zip(sim.worlds, sim.runtime_batches, sim._solvers, strict=True)):
            plan.world = i
            plan.motion(w, batch, solver)
            plan.contacts(w, solver)
            plan.zero(sim._execution.counters[i])
            if run is not None:
                if run.independent or i == 0:
                    plan.zero(run.state[i])
                if run.records:
                    plan.recording(w, solver.initial_motion, run.records[i])
        self.table = gpu.tensor(np.asarray(plan.rows, dtype=np.int64))
        self._host_mask = gpu.empty(sim.num_envs, dtype="uint8")
        self.done = gpu.zeros(sim.num_envs, dtype="bool")
        self.kernel = _kernel()

    def launch(self, selected):
        if isinstance(selected, gpu.Tensor):
            mask = selected
        else:
            mask = self._host_mask.copy_(selected)
        code = self.kernel(self.table.data_ptr(), len(self.table), mask.data_ptr(),
                           mask.element_size(), gpu.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"CUDA episode reset failed ({code})")
