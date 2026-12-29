# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Bind the per-world mesh schedule to the existing Hybrid DAT solver lifetime."""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Callable, Iterable
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.aot.library import load_runtime
from enjade.common import runtime as gpu
from enjade.common.state import BindingOwner

from ..settings import world_settings
from .policy import MeshBudget

if TYPE_CHECKING:
    from ..dual_state_step import DualStateSolve


@lru_cache(maxsize=1)
def runtime():
    lib = load_runtime()
    ptr, i32, f32 = ct.c_void_p, ct.c_int, ct.c_float
    lib.vertex_schedule_prepare.argtypes = [ptr] * 4 + [i32] * 4 + [f32, ptr, i32]
    lib.vertex_schedule_cell.argtypes = [ptr, i32, i32, ptr, i32]
    lib.vertex_schedule_cell.restype = f32
    return lib


# CUDA kernels write directly into their own aligned fields. Use the same
# layout to decode one host snapshot, including both VT and EE audit lanes.
_COUNTERS = np.dtype(
    [
        ("inner", np.int32, 3),
        ("outer", np.int32, 3),
        ("cache", np.int32, (1, 3)),
        ("anchor", np.int32, 4),
        ("terminal", np.int32, 4),
        ("anchor_keys", np.int32, (2, 3)),
        ("terminal_keys", np.int32, (2, 3)),
        ("incremental_keys", np.int32, (2, 2, 3)),
        ("anchor_local", np.int64, (2, 3)),
        ("terminal_local", np.int64, (2, 3)),
        ("incremental_local", np.int64, (2, 3)),
    ],
    align=True,
)


def _counter_views(row):
    fields = {}
    assert _COUNTERS.fields is not None
    for name, definition in _COUNTERS.fields.items():
        field, offset = definition[:2]
        assert field.subdtype is not None
        dtype, shape = field.subdtype
        fields[name] = row[offset : offset + field.itemsize].view(dtype.name).view(shape)
    return fields


def _mesh_schedule(world, options):
    """Check search and early-exit eligibility against this world's resolved route."""
    model = world.model
    hybrid = options.hybrid_dat_coordinates is not None
    ccd = options.comparison.global_ccd
    eligible = not options.refinement
    mesh = (eligible and (hybrid or ccd) and not model.analytic_collision
            and world.has_mesh_contact_pairs())
    if options.audit_contact_queues and not mesh:
        raise ValueError("Queue audits require mesh Hybrid DAT or global CCD")
    if model.mpm is not None and not options.outer_speed:
        return mesh
    if options.inner_rtol or options.outer_speed:
        analytic = (eligible and options.hybrid_dat_coordinates == "unit" and options.joint_dat
                    and model.analytic_collision and not model.soft_vertex_count)
        if (ccd or not (mesh or analytic) or options.coarse_modes or not options.residual_forwarding
                or (model.bodies and not options.affine_bodies)):
            raise ValueError(
                "Adaptive exits require mesh or analytic rigid Hybrid DAT, RF-PCG and affine or soft DOFs"
            )
    return mesh


def _round_rigid(world, options):
    """Eligibility for shared rigid preparation, independent of self-contact."""
    model = world.model
    return (
        model.analytic_collision and not model.soft_vertex_count
        and model.mpm is None and not options.comparison.global_ccd
        and (not options.hybrid_dat_coordinates or options.joint_dat)
        and not options.refinement and not options.pdas and not options.point_dat
        and not model.contact.reference_area
        and not any(b.has_nonround_geometry for b in model.bodies)
    )


@disjoint_base
class Execution(BindingOwner):
    def validate_bindings(self) -> None:
        if len(self.frames) != len(self.worlds) or not all(map(callable, self.frames)):
            raise RuntimeError("Missing world frame schedule")
        if tuple(self.settings) != self.worlds or len(self.counters) != len(self.worlds):
            raise RuntimeError("Execution settings and counters must follow world order")

    def __init__(self, simulation, common, previous=None, edited=None):
        from .search import MeshSearch, PageCache

        self.worlds = tuple(simulation.worlds)
        self.settings = {w: world_settings(w, common) for w in self.worlds}
        self.frames: tuple[Callable[[], None], ...] = ()
        self.pending = set()
        self.counters = (previous.counters if previous is not None else
                         gpu.zeros((len(self.worlds), _COUNTERS.itemsize), dtype=gpu.int8))
        self.stats = {}
        self.mpm = {}
        self.dt = simulation.dt
        self.width = len(self.worlds) if simulation.batch_execution == "concurrent" else 1
        budget = MeshBudget.device(gpu.device_properties(), self.width)
        connections = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "")
        queues = int(connections) if connections.isdecimal() and len(connections) <= 2 else 8
        self.capture_span = budget.capture_span(queues if 1 <= queues <= 32 else 8)
        for index, w in enumerate(self.worlds):
            if previous is not None and index != edited and w in previous.settings:
                if w in previous.mpm:
                    self.mpm[w] = previous.mpm[w]
                if w in previous.stats:
                    self.stats[w] = previous.stats[w]
                if w.contact_schedule and w in previous.pending:
                    self.pending.add(w)
                continue
            options = self.settings[w]
            w.mesh_budget = budget
            w.contact_grid = w.contact_schedule = w.contact_cache = None
            if not w.has_solid:
                continue
            rigid = _round_rigid(w, options)
            # Plane-only Joint DAT can share scheduling but must retain
            # its original matrix and recovery path.
            dynamic = rigid and w.has_mesh_contact_pairs()
            w.rigid_batch = rigid and budget.batch_rigid(options, dynamic=dynamic)
            w.analytic_refresh = rigid and (not options.joint_dat or dynamic)
            mesh = _mesh_schedule(w, options)
            if mesh or options.inner_rtol or options.outer_speed:
                self.stats[w] = _counter_views(self.counters[index])
            # Grid embedding coverage is published before the shared swept query.
            if mesh or w.model.mpm is not None or (self.width > 1 and dynamic):
                w.contact_grid = budget.contact_grid(w)
            if mesh:
                self.pending.add(w)
                w.contact_schedule = MeshSearch(options.audit_contact_queues, budget, self.stats[w], w.contact_grid)
            elif self.width > 1 and dynamic:
                self.stats[w] = _counter_views(self.counters[index])
                w.contact_cache = PageCache(budget, self.stats[w], w.contact_grid)

    def bind(self, owner, w):
        options = self.settings[w]
        if owner._mpm is not None:
            # Record the actual bound kernels, including replacements. Reports
            # must not recalculate a policy from mutable material settings.
            budget = w.mesh_budget
            record = dict(share=budget.share, concurrent=budget.concurrent,
                          response_grid=w.response_grid, numeric_grid=owner._mpm.numeric_workers,
                          continuous_embedding=owner._mpm.continuous_embedding,
                          dat_coordinates=options.hybrid_dat_coordinates)
            grid = owner._mpm.solid_grid
            record.update(support_grid=grid.args.support_grid, product_grid=owner.pcg.blocks,
                          occupied_bins=owner._mpm.mpm.occupied_bins, sorted_transfer=grid.sorted_transfer)
            if owner.grid_limits is not None and owner.grid_limits.spatial:
                record.update(owner.grid_limits.row_schedule)
            self.mpm[w] = record
        if w.contact_schedule:
            w.contact_schedule.validate(global_ccd=options.comparison.global_ccd)
        if options.inner_rtol:
            owner.pcg.configure_exit(options.inner_rtol, self.stats[w]["inner"])
        if options.outer_speed:
            record = self.stats[w]["outer"]
            radius = 0.0
            if w.model.bodies:
                # Plane slots only locate axes. Bound rotation over the whole solid.
                radius = max(
                    max(float(np.abs(body.points).sum(1).max(initial=0)),
                        max((float(s.radius_from_body_origin()) for s in body.primitives), default=0.0))
                    for body in w.model.bodies
                )
            owner.iterations.exit_test = OuterExit(w.mesh_budget, record, options.outer_speed * self.dt, radius)

    def bind_frames(self, simulation, solvers: Iterable[DualStateSolve | None], edited=None) -> None:
        from weakref import proxy

        from .materials import advance_frame

        sim = proxy(simulation)

        def frame(i, w, solver):
            if edited is not None and i != edited:
                return simulation._execution.frames[i]
            return partial(advance_frame, sim, w, solver)

        self.frames = tuple(frame(i, w, solver) for i, (w, solver) in
                            enumerate(zip(self.worlds, solvers, strict=True)))
        self.validate_bindings()

    def prepare(self):
        if self.pending:
            from .search import prepare_tables

            prepare_tables([w.contact_schedule for w in self.worlds if w in self.pending])
            self.pending.clear()

    def report(self, solvers):
        reports = []
        snapshot = self.counters.numpy().view(_COUNTERS).reshape(-1) if self.stats else None
        for index, w in enumerate(self.worlds):
            options = self.settings[w]
            info = dict(grid=w.contact_grid, share=w.mesh_budget.share, concurrent=self.width)
            if w.has_solid:
                solver = solvers[index]
                pcg = solver.pcg
                info["pcg"] = dict(workers=pcg.blocks, resident=True,
                                   inner=pcg.inner, residual_forwarding=pcg.residual_forwarding,
                                   matrix_free=solver.assembly.data.is_mpm,
                                   preconditioners=pcg.preconditioners,
                                   parallel_preconditioning=bool(pcg.split),
                                   coarse=pcg.correction is not None)
                span = w.model.material_slice("fem")
                if span.stop > span.start:
                    info["fem"] = dict(vertices=span.stop - span.start,
                                       overlap=solver.assembly_plan.overlap_bulk)
                if w.model.bodies:
                    info["rigid"] = dict(bodies=len(w.model.bodies), dofs=solver.assembly.data.body_dofs)
                if w.bonds is not None:
                    interface = w.bonds._device
                    info["fem"].update(interfaces=len(interface.pairs), patch_workers=interface.patch_workers,
                                       gather_workers=interface.gather_workers)
            if w.flow is not None:
                info["fluid"] = dict(particles=len(w.flow.x), links=w.flow.args.cap,
                                     grid_workers=w.flow.args.grid_workers,
                                     pressure_workers=w.flow.args.pressure_workers, resident=True,
                                     preconditioners=("polynomial" if w.flow.args.poly_pcg else "jacobi",),
                                     parallel_preconditioning=False,
                                     concurrent=self.width, share=w.mesh_budget.share)
            if w.rod is not None:
                info["rod"] = dict(strands=len(w.rod.rods), sections=w.rod.n,
                                   workers=w.rod.chain.workers, assembly_workers=w.rod.chain.assembly_workers,
                                   cached=bool(w.rod.chain.cached))
            if w in self.mpm:
                info["mpm"] = self.mpm[w].copy()
            if w.contact_schedule:
                assert snapshot is not None
                info.update(w.contact_schedule.report(snapshot[index]))
            elif w.contact_cache is not None:
                assert snapshot is not None
                info["cache"] = snapshot[index]["cache"][0, :2].tolist()
            for key, enabled in (("inner", options.inner_rtol), ("outer", options.outer_speed)):
                if enabled and w.has_solid:
                    assert snapshot is not None
                    calls, updates, early = snapshot[index][key].tolist()
                    info[key] = dict(calls=calls, updates=updates, early=early)
            reports.append(info)
        return reports


class OuterExit:
    def __init__(self, budget, stats, eps, radius):
        self.stats, self.eps, self.radius = stats, eps, radius
        self.count = gpu.zeros(2, dtype=gpu.int32)
        self.maxima = gpu.empty(min(256, budget.share), dtype=gpu.float32)

    def decide(self, pcg, budget, repeat, middle):
        a = pcg.assembly
        kernels = programs().solver._schedule.control
        stream = gpu.current_stream().native_handle
        # Grid lift includes embedded samples between the grid prefix and FEM.
        values, n = pcg.soft_result.cute_flat, 3 * a.soft
        if n > 1024:
            blocks = min(len(self.maxima), (n + 255) // 256)
            kernels.maxima(values, n, self.maxima.cute_flat, blocks, stream)
            values, n = self.maxima.cute_flat, blocks
        kernels.decide(values, n, a.body_direction.cute_flat if a.bodies else values, a.bodies,
                       self.radius, self.count.cute_flat, self.stats.cute_flat, budget,
                       self.eps, repeat, middle, stream)
