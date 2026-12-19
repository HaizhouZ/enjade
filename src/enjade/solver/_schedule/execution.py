# SPDX-License-Identifier: Apache-2.0
"""Bind the per-world mesh schedule to the existing Hybrid DAT solver lifetime."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np

from enjade.aot.dispatch import programs
from enjade.aot.library import load_runtime
from enjade.common import runtime as gpu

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
        raise RuntimeError(f"{fn.__name__} failed with CUDA error {code}")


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
    for name, (field, offset) in _COUNTERS.fields.items():
        dtype, shape = field.subdtype
        fields[name] = row[offset : offset + field.itemsize].view(dtype.name).view(shape)
    return fields


class Execution:
    def __init__(self, simulation, options):
        from .search import MeshSearch

        self.options = options
        self.worlds = simulation.worlds
        self.ready = False
        self.counters = gpu.zeros((len(self.worlds), _COUNTERS.itemsize), dtype=gpu.int8)
        self.stats = {}
        self.dt = simulation.dt
        width = len(self.worlds) if simulation.batch_execution == "concurrent" else 1
        budget = MeshBudget.device(gpu.device_properties(), width)
        for index, w in enumerate(self.worlds):
            w.contact_grid = w.contact_schedule = None
            mesh = (
                (options.hybrid_dat_coordinates or options.comparison.global_ccd)
                and not options.refinement
                and not w.model.analytic_collision
                and w.model.mpm is None
                and w.has_mesh_contact_pairs()
            )
            if options.audit_contact_queues and not mesh:
                raise ValueError("Queue audits require mesh Hybrid DAT or global CCD")
            analytic = (
                options.hybrid_dat_coordinates == "unit"
                and options.joint_dat
                and w.model.analytic_collision
                and not options.refinement
                and not options.comparison.global_ccd
                and not w.model.soft_vertex_count
                and w.model.mpm is None
            )
            if (options.inner_rtol or options.outer_speed) and (
                not ((mesh and not options.comparison.global_ccd) or analytic)
                or options.coarse_modes
                or not options.residual_forwarding
                or (w.model.bodies and not options.affine_bodies)
            ):
                raise ValueError(
                    "Adaptive exits require mesh or analytic rigid Hybrid DAT, RF-PCG and affine or soft DOFs"
                )
            if mesh or options.inner_rtol or options.outer_speed:
                self.stats[w] = _counter_views(self.counters[index])
            if mesh:
                w.contact_grid = budget.contact_grid(w)
                w.contact_schedule = MeshSearch(options.audit_contact_queues, budget, self.stats[w], w.contact_grid)

    def bind(self, owner, w):
        if w.contact_schedule:
            w.contact_schedule.validate(global_ccd=self.options.comparison.global_ccd)
        if self.options.inner_rtol:
            owner.pcg.configure_exit(self.options.inner_rtol, self.stats[w]["inner"])
        if self.options.outer_speed:
            record = self.stats[w]["outer"]
            radius = 0.0
            if w.model.bodies:
                # These are the host inputs to the float32 rigid surface upload.
                radius = max(
                    float(np.abs(np.asarray(body.points, dtype=np.float32)).sum(1).max(initial=0))
                    for body in w.model.bodies
                )
            owner.outer_exit = OuterExit(record, self.options.outer_speed * self.dt, radius)

    def prepare(self):
        if not self.ready:
            from .search import prepare_tables

            prepare_tables([w.contact_schedule for w in self.worlds if w.contact_schedule])
            self.ready = True

    def report(self):
        reports = []
        snapshot = self.counters.numpy().view(_COUNTERS).reshape(-1) if self.stats else None
        for index, w in enumerate(self.worlds):
            info = dict(grid=w.contact_grid)
            if w.contact_schedule:
                info.update(w.contact_schedule.report(snapshot[index]))
            for key, enabled in (("inner", self.options.inner_rtol), ("outer", self.options.outer_speed)):
                if enabled:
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

    def __call__(self, o, budget):
        if not gpu.is_current_stream_capturing():
            raise RuntimeError("Outer exit needs enable_graph or capture_run")
        o.begin_frame()
        o.prepare_outer(1)
        o.solve_outer()

        def start(h):
            programs().solver.run.fixed_sweeps(
                self.count.cute_pointer, budget - 1, h, 0, gpu.current_stream().native_handle
            )

        with gpu.conditional(gpu.ConditionalMode.WHILE, o._sweep_stream, start) as repeat:
            o.prepare_outer(0)
            o._reset_predictor(False)
            o.pcg.solve()
            a = o.pcg.assembly

            def decide(middle):
                submit(
                    self.check,
                    o.pcg.soft_result.data_ptr(),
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

            with gpu.conditional(gpu.ConditionalMode.IF, o._prepare_stream, decide):
                o.finish_outer()
        # Exactly one terminal trial, multiplier recovery and combined spatial solve.
        o.finish_outer(o.final_accept)
        o.commit_frame()
