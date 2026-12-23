"""Approximate reverse steps for mesh FEM and 12-coordinate affine bodies.

Importing this optional module requires CUDA PyTorch and Triton. Call after a
successful forward step, before advancing or resetting. The live view borrows
the final BSR assembly. Save a compact copy per step to reverse a trajectory.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from typing import NamedTuple

import torch

from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.solver.adjoint_kernels import contact_vjp, pack_contacts, pack_rows
from enjade.solver.pcg_step import PCGAlgo


class StepGradients(NamedTuple):
    position: torch.Tensor
    velocity: torch.Tensor
    force: torch.Tensor
    target: torch.Tensor


def _view(tensor):
    return torch.from_dlpack(tensor)


class MeshAdjoint:
    """One frozen linearization, with an independent, zero-start PCG workspace.

    Coordinates are [soft vertices, (p, A[:,0], A[:,1], A[:,2]) per body]
    in solver order, all in triples. Freeze geometry, multiplier updates,
    line search and DAT. Prior-state terms cover inertia, velocity commit
    and mesh tangential slip. Target terms cover separate prescribed
    colliders, not elastic attachments, joints or moving planes.
    """

    def __init__(self, sim, *, world=0, inner=5):
        if type(inner) is not int or inner < 1:
            raise ValueError("inner must be a positive integer")
        if type(world) is not int or not 0 <= world < sim.num_envs:
            raise ValueError("Expected a valid world index")
        self.sim = sim
        self.index = world
        self.solver = sim._solvers[world]
        self._live = None
        w = sim.worlds[world]
        source = self.solver.pcg.assembly
        if source.is_mpm or (source.bodies and source.body_dofs != 12) or w.model.analytic_collision:
            raise ValueError("Mesh adjoint requires mesh FEM or mesh ABD")
        self.device = torch.device("cuda", source.rhs.device.index)
        self.dt = sim.dt
        self.soft = source.soft
        self.bodies = source.bodies
        self.shape = (self.soft + 4 * self.bodies, 3)
        with self._stream():
            # PCG writes all these buffers, including the published physical step.
            data = copy(source)
            for name in ("rhs", "solution", "residual", "soft_result", "diagnostic"):
                setattr(data, name, gpu.empty_like(getattr(source, name)))
            if self.bodies:
                data.body_direction = gpu.empty_like(source.body_direction)
            self.pcg = PCGAlgo(data, inner, residual_forwarding=False)
            self.pcg.initialize()
            self._bind()
            self.mass = _view(w.scalars)[w.header[Field.particle_mass] :][: self.soft, None]
            flags = _view(w.integers)[w.header[Field.particle_flags] :][: self.soft, None]
            self.free = ((flags & 1) != 0) & (self.mass > 0)
            self.prescribed = ~self.free
            self.mass_h2 = self.mass / self.dt**2
            batch = sim.runtime_batches[world]
            history = w.contact_history
            self.contacts = (
                _view(history.rows),
                _view(history.control),
                _view(batch.contact_inputs)[0],
                _view(history.state),
            )
            if self.bodies:
                body = batch.rigid_data
                modes = _view(body.mode).repeat_interleave(4)[:, None]
                self.free = torch.cat((self.free, modes == 0))
                self.prescribed = torch.cat((self.prescribed, modes == 1))
                self.owner = _view(w.integers)[w.header[Field.vertex_body] :][self.soft : w.n].long()
                points = _view(body.points)[:, :, 0]
                self.weights = torch.cat((torch.ones_like(points[:, :1]), points), dim=1)
                parameters = _view(body.parameters)[0]
                inertia = parameters[:, 1:10].reshape(-1, 3, 3)
                trace = inertia.diagonal(dim1=1, dim2=2).sum(1)
                eye = torch.eye(3, device=self.device)
                self.moment = (0.5 * trace[:, None, None] * eye - inertia) / self.dt**2
                self.body_mass = parameters[:, :1] / self.dt**2

    @contextmanager
    def _stream(self):
        if self.sim._solvers[self.index] is not self.solver:
            raise RuntimeError("Rebind the adjoint after a solver rebuild")
        self.sim._check_ready()
        # EnJade and PyTorch must submit to the same stream, including capture.
        handle = torch.cuda.current_stream(self.device).cuda_stream
        last = self.sim._access.stream
        with gpu.stream(last if last.cuda_stream == handle else gpu.Stream(handle=handle)):
            self.sim._access.acquire()
            yield

    def _check_frame(self):
        if self._live is None and self.sim.time == 0:
            raise RuntimeError("Complete a step or call run.result() before reading the last assembly")

    def _bind(self):
        data = self.pcg.assembly
        self.rhs = _view(data.rhs).view(self.shape)
        self.solution = _view(data.solution).view(self.shape)
        self.residual = _view(data.residual).view(self.shape)
        self.diagnostic = _view(data.diagnostic)
        self._matrix = (_view(data.rows), _view(data.metadata), _view(data.coefficients))
        if self.bodies:
            self.basis = _view(data.body_basis)[0]
            self.direction = _view(data.body_direction)[0].reshape(-1, 3)

    def _offsets(self):
        rows = self._matrix[0]
        sizes = rows[1::4] - rows[:-1:4]
        return torch.cat((sizes.new_zeros(1), sizes.cumsum(0, dtype=torch.int32)))

    @torch.no_grad()
    def snapshot(self, *, capacity=None):
        """Save the final matrix and contact packets for sequential reverse use.

        Omit capacity to synchronize once for exact sizes, or pass a reserved
        (BSR block count, mesh row count) pair. Refill with refresh(). Check
        the shared diagnostic at window boundaries using check().
        """
        self._check_frame()
        if self._live is not None:
            raise RuntimeError("Record from the live adjoint")
        with self._stream():
            offsets = self._offsets()
            if capacity is None:
                capacity = torch.stack((offsets[-1], self.contacts[1][1])).tolist()
            n, count = capacity
            if type(n) is not int or type(count) is not int or min(n, count) < 0:
                raise ValueError("Expected nonnegative BSR and contact capacities")
            if n >= (1 << 29) // 9:
                raise ValueError("Packed BSR exceeds reference range")
            result = copy(self)
            result._live = self
            result._block_capacity = n
            result.pcg = copy(self.pcg)
            # The live solver's solve attribute is a bound method. Copying
            # it verbatim would accidentally launch on the newest assembly.
            result.pcg.solve = result.pcg._solve
            result.pcg._submit_solve = None
            src = self.pcg.assembly
            dst = result.pcg.assembly = copy(src)
            dst.rows = gpu.zeros_like(src.rows)
            dst.metadata = gpu.empty((max(n, 1), 2), dtype=gpu.int32)
            dst.coefficients = gpu.empty(max(9 * n, 1))
            dst.inverse = gpu.empty_like(src.inverse)
            if self.bodies:
                dst.body_basis = gpu.empty_like(src.body_basis)
            slots, control, packets, state = self.contacts
            result.contacts = (
                slots.new_empty(count),
                torch.zeros_like(control),
                packets.new_empty((count, 20)),
                state.new_empty((count, 8)),
            )
            result._bind()
            result._record(offsets)
            return result

    def _record(self, offsets):
        src = self._live.pcg.assembly
        dst = self.pcg.assembly
        pack_rows[(len(offsets) - 1,)](
            *self._live._matrix, offsets, *self._matrix, self._block_capacity, self.diagnostic, 32
        )
        dst.inverse.copy_(src.inverse)
        if self.bodies:
            dst.body_basis.copy_(src.body_basis)
        capacity = len(self.contacts[0])
        pack_contacts[(max(1, (capacity + 127) // 128),)](
            *self._live.contacts, *self.contacts, capacity, self.diagnostic, 128
        )

    @torch.no_grad()
    def refresh(self):
        """Overwrite this slot asynchronously from the latest forward assembly."""
        if self._live is None:
            raise RuntimeError("Only a saved frame can be refreshed")
        self._live._check_frame()
        with self._stream():
            self._record(self._live._offsets())

    def check(self):
        """Synchronize once per window, before consuming any results."""
        with self._stream():
            status = self.diagnostic.flatten().tolist()
        if any(status):
            raise RuntimeError(f"Adjoint PCG or recording capacity failure {status}")

    def _points(self, q):
        if not self.bodies:
            return q
        affine = q[self.soft :].view(-1, 4, 3).index_select(0, self.owner)
        return torch.cat((q[: self.soft], (self.weights[:, :, None] * affine).sum(1)))

    def _scatter(self, points):
        if not self.bodies:
            return points
        body = points.new_zeros((self.bodies, 4, 3))
        body.index_add_(0, self.owner, self.weights[:, :, None] * points[self.soft :, None, :])
        return torch.cat((points[: self.soft], body.view(-1, 3)))

    @torch.no_grad()
    def vjp(self, position, velocity=None):
        """Return approximate input cotangents. Seeds are CUDA float32 tensors.

        The force output uses only soft rows and body translation rows.
        Check diagnostic after a reverse window. A nonzero code invalidates it.
        """
        self._check_frame()
        for seed in (position,) if velocity is None else (position, velocity):
            if seed.shape != self.shape or seed.device != self.device or seed.dtype != torch.float32:
                raise ValueError(f"Expected {self.shape} float32 on {self.device}")
        with self._stream():
            dv = 0.0 if velocity is None else velocity / self.dt
            g = position + dv
            self.rhs.copy_(g * self.free)
            if self.bodies:
                gb = self.rhs[self.soft :].view(-1, 12, 1)
                gb.copy_(torch.bmm(self.basis.transpose(1, 2), gb))
            self.pcg.history.zero_()
            self.pcg.solve()
            adj = self.solution.clone()
            if self.bodies:
                adj[self.soft :].copy_(self.direction)
            inertia = adj[: self.soft] * self.mass_h2
            if self.bodies:
                a = adj[self.soft :].view(-1, 4, 3)
                body = torch.cat(
                    ((self.body_mass * a[:, 0])[:, None], torch.bmm(self.moment, a[:, 1:])), dim=1
                )
                inertia = torch.cat((inertia, body.view(-1, 3)))
            points = self._points(adj)
            reaction = torch.zeros_like(points)
            previous = torch.zeros_like(points)
            capacity = len(self.contacts[0])
            if capacity:
                contact_vjp[((capacity + 127) // 128,)](*self.contacts, points, reaction, previous, 128)
            target = (g + self._scatter(reaction)) * self.prescribed
            prior = inertia - dv + self._scatter(previous)
            if self.bodies:
                adj[self.soft :].view(-1, 4, 3)[:, 1:] = 0
            return StepGradients(prior, self.dt * inertia, adj, target)
