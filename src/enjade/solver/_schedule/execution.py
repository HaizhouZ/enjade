# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Bind the per-world mesh schedule to the existing Hybrid DAT solver lifetime."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np

from enjade.aot.library import load_runtime
from enjade.common import runtime as gpu
from enjade.common.state import BindingOwner

from ..settings import world_settings
from .policy import MeshBudget


@lru_cache(maxsize=1)
def runtime():
    lib = load_runtime()[0]
    ptr, i32, f32, handle = ct.c_void_p, ct.c_int, ct.c_float, ct.c_ulonglong
    lib.vertex_schedule_prepare.argtypes = [ptr] * 4 + [i32] * 4 + [f32, ptr, i32]
    lib.vertex_schedule_cell.argtypes = [ptr, i32, i32, ptr, i32]
    lib.vertex_schedule_cell.restype = f32
    lib.vertex_schedule_grid.argtypes = [ptr, ptr, ptr, i32, f32, i32, i32, i32, ptr, ptr, ptr]
    lib.vertex_schedule_pages.argtypes = [ptr, i32, ptr]
    lib.vertex_schedule_guard_tiles.argtypes = [ptr, ptr, i32, ptr, f32, f32, i32, handle, ptr]
    lib.vertex_schedule_local.argtypes = [ptr, i32, i32, ptr]
    lib.vertex_schedule_incremental.argtypes = [ptr, i32, ptr, ptr, ptr]
    lib.vertex_schedule_query.argtypes = [ptr, ptr, i32, i32, f32, i32, i32, ptr]
    lib.vertex_schedule_visit_pairs.argtypes = [ptr, ptr, i32, ptr, ptr, i32, ptr]
    lib.vertex_schedule_exit_test.argtypes = [
        ptr,
        i32,
        ptr,
        i32,
        f32,
        ptr,
        ptr,
        ptr,
        i32,
        f32,
        handle,
        handle,
        ptr,
    ]
    return lib


def submit(fn, *args):
    code = fn(*args, gpu.current_stream().cuda_stream)
    if code:
        gpu.raise_cuda_error(fn.__name__, code)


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
    eligible = not options.refinement and model.mpm is None
    mesh = (eligible and (hybrid or ccd) and not model.analytic_collision
            and world.has_mesh_contact_pairs())
    if options.audit_contact_queues and not mesh:
        raise ValueError("Queue audits require mesh Hybrid DAT or global CCD")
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
    from enjade.model.primitive import PrimitiveKind

    model = world.model
    return (
        model.analytic_collision and not model.soft_vertex_count
        and model.mpm is None and not options.comparison.global_ccd
        and (not options.hybrid_dat_coordinates or options.joint_dat)
        and not options.refinement and not options.pdas and not options.point_dat
        and not options.linesearch and not model.contact.reference_area
        and all(not b.convex_parts and not len(b.collision_surface) for b in model.bodies)
        and all(
            p.kind in (PrimitiveKind.SPHERE, PrimitiveKind.CAPSULE)
            for b in model.bodies for p in b.primitives
        )
    )


class Execution(BindingOwner):
    def validate_bindings(self) -> None:
        if tuple(self.settings) != self.worlds or len(self.counters) != len(self.worlds):
            raise RuntimeError("Execution settings and counters must follow world order")

    def __init__(self, simulation, common, previous=None):
        from .search import MeshSearch, PageCache

        self.worlds = tuple(simulation.worlds)
        self.settings = {w: world_settings(w.model, common) for w in self.worlds}
        self.pending = set()
        self.counters = (previous.counters if previous is not None else
                         gpu.zeros((len(self.worlds), _COUNTERS.itemsize), dtype=gpu.int8))
        self.stats = {}
        self.mpm = {}
        self.dt = simulation.dt
        self.width = len(self.worlds) if simulation.batch_execution == "concurrent" else 1
        budget = MeshBudget.device(gpu.device_properties(), self.width)
        for index, w in enumerate(self.worlds):
            if previous is not None and w in previous.settings:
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
            rigid = _round_rigid(w, options)
            # Plane-only Joint DAT can share scheduling but must retain
            # its original matrix and recovery path.
            dynamic = rigid and w.has_mesh_contact_pairs()
            w.rigid_batch = rigid and budget.batch_rigid(options, dynamic=dynamic)
            w.analytic_refresh = rigid and (not options.joint_dat or dynamic)
            mesh = _mesh_schedule(w, options)
            if mesh or options.inner_rtol or options.outer_speed:
                self.stats[w] = _counter_views(self.counters[index])
            # A launch budget is independent of eligibility for the mesh
            # search cache. MPM keeps its own swept embedding coverage.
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
                          response_grid=w.response_grid,
                          continuous_embedding=owner._mpm.continuous_embedding,
                          dat_coordinates=options.hybrid_dat_coordinates)
            grid = owner._mpm.solid_grid
            record.update(support_grid=grid.args.support_grid, product_grid=grid.args.product_grid,
                          sorted_transfer=grid.sorted_transfer)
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
            owner.iterations.exit_test = OuterExit(record, options.outer_speed * self.dt, radius)

    def prepare(self):
        if self.pending:
            from .search import prepare_tables

            prepare_tables([w.contact_schedule for w in self.worlds if w in self.pending])
            self.pending.clear()

    def report(self):
        reports = []
        snapshot = self.counters.numpy().view(_COUNTERS).reshape(-1) if self.stats else None
        for index, w in enumerate(self.worlds):
            options = self.settings[w]
            info = dict(grid=w.contact_grid)
            if w in self.mpm:
                info["mpm"] = self.mpm[w].copy()
            if w.contact_schedule:
                assert snapshot is not None
                info.update(w.contact_schedule.report(snapshot[index]))
            elif w.contact_cache is not None:
                assert snapshot is not None
                info["cache"] = snapshot[index]["cache"][0, :2].tolist()
            for key, enabled in (("inner", options.inner_rtol), ("outer", options.outer_speed)):
                if enabled:
                    assert snapshot is not None
                    calls, updates, early = snapshot[index][key].tolist()
                    info[key] = dict(calls=calls, updates=updates, early=early)
            reports.append(info)
        return reports


class OuterExit:
    def __init__(self, stats, eps, radius):
        self.stats, self.eps, self.radius = stats, eps, radius
        self.count = gpu.zeros(2, dtype=gpu.int32)
        self.maxima = gpu.empty(256, dtype=gpu.float32)
        self.check = runtime().vertex_schedule_exit_test

    def decide(self, pcg, budget, repeat, middle):
        a = pcg.assembly
        submit(
            self.check,
            pcg.soft_result.data_ptr(),
            3 * a.solver_soft,
            a.body_direction.data_ptr() if a.bodies else None,
            a.bodies,
            self.radius,
            self.maxima.data_ptr(),
            self.count.data_ptr(),
            self.stats.data_ptr(),
            budget,
            self.eps,
            repeat,
            middle,
        )
