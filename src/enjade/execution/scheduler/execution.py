# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Bind the per-world mesh schedule to the existing Hybrid DAT solver lifetime."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypedDict

import numpy as np
from kCuteDSL.core import allow_host_comm
from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import execution_kernels
from enjade.core.budget import MeshBudget
from enjade.core.search import SearchReport
from enjade.core.state import BindingOwner
from enjade.execution.settings import world_settings

if TYPE_CHECKING:
    from enjade.core.capabilities import FluidMotion
    from enjade.execution.settings import SolverSettings

if TYPE_CHECKING:
    from enjade.core.data import AssemblyData
    from enjade.core.search import MeshSearch, PageCache
    from enjade.execution.settings import SolverWorld

    class _ScheduledMaterial(Protocol):
        def schedule_report(self) -> dict[str, object]: ...

    class ScheduledWorld(SolverWorld, Protocol):
        @property
        def contact_schedule(self) -> MeshSearch | None: ...
        @contact_schedule.setter
        def contact_schedule(self, value: MeshSearch | None) -> None: ...
        @property
        def contact_cache(self) -> PageCache | None: ...
        @contact_cache.setter
        def contact_cache(self, value: PageCache | None) -> None: ...
        @property
        def flow(self) -> FluidMotion | None: ...
        @property
        def rod(self) -> _ScheduledMaterial | None: ...

    class ExecutionSession(Protocol):
        @property
        def sweeps(self) -> int: ...
        @property
        def dt(self) -> float: ...
        @property
        def batch_execution(self) -> str: ...
        @property
        def worlds(self) -> Sequence[ScheduledWorld]: ...
        @property
        def execution(self) -> Execution: ...

    class _ExitInput(Protocol):
        assembly: AssemblyData[gpu.Tensor]

        @property
        def soft_result(self) -> gpu.Tensor: ...

    from enjade.execution.dual_state_step import DualStateSolve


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


def _counter_views(row: gpu.Tensor):
    fields: dict[str, gpu.Tensor] = {}
    assert _COUNTERS.fields is not None
    for name, definition in _COUNTERS.fields.items():
        field, offset = definition[:2]
        assert field.subdtype is not None
        dtype, shape = field.subdtype
        fields[name] = (
            row[offset : offset + field.itemsize].view(dtype.name).view(shape)
        )
    return fields


def _mesh_schedule(world: SolverWorld, options: SolverSettings):
    """Check search and early-exit eligibility against this world's resolved route."""
    model = world.model
    hybrid = options.hybrid_dat_coordinates is not None
    ccd = options.comparison.global_ccd
    eligible = not options.refinement
    mesh = (
        eligible
        and (hybrid or ccd)
        and not model.analytic_collision
        and world.has_mesh_contact_pairs()
    )
    if options.audit_contact_queues and not mesh:
        raise ValueError("Queue audits require mesh Hybrid DAT or global CCD")
    if model.mpm is not None and not options.outer_speed:
        return mesh
    if options.inner_rtol or options.outer_speed:
        analytic = (
            eligible
            and options.hybrid_dat_coordinates == "unit"
            and options.joint_dat
            and model.analytic_collision
            and not model.soft_vertex_count
        )
        if (
            ccd
            or not (mesh or analytic)
            or options.coarse_modes
            or not options.residual_forwarding
            or (model.bodies and not options.affine_bodies)
        ):
            raise ValueError(
                "Adaptive exits require mesh or analytic rigid Hybrid DAT, RF-PCG and affine or soft DOFs"
            )
    return mesh


def _round_rigid(world: SolverWorld, options: SolverSettings):
    """Eligibility for shared rigid preparation, independent of self-contact."""
    model = world.model
    return (
        model.analytic_collision
        and not model.soft_vertex_count
        and model.mpm is None
        and not options.comparison.global_ccd
        and (not options.hybrid_dat_coordinates or options.joint_dat)
        and not options.refinement
        and not options.pdas
        and not options.point_dat
        and not model.contact.reference_area
        and not any(b.has_nonround_geometry for b in model.bodies)
    )


class IterationReport(TypedDict):
    calls: int
    updates: int
    early: int


class PcgReport(TypedDict):
    workers: int
    resident: bool
    inner: int
    residual_forwarding: bool
    matrix_free: bool
    preconditioners: tuple[str, ...]
    parallel_preconditioning: bool
    coarse: bool


class FemReport(TypedDict):
    vertices: int
    overlap: bool


class RigidReport(TypedDict):
    bodies: int
    dofs: int


class ExecutionReport(SearchReport, total=False):
    grid: int | None
    share: int
    concurrent: int
    contact_models: dict[str, object]
    pcg: PcgReport
    fem: FemReport
    rigid: RigidReport
    fluid: dict[str, object]
    rod: dict[str, object]
    mpm: dict[str, object]
    inner: IterationReport
    outer: IterationReport


@disjoint_base
class Execution(BindingOwner):
    batch_status: gpu.Tensor
    batch_streams: tuple[gpu.Stream, ...]
    solvers: tuple[DualStateSolve, ...]

    def dispatch(self, jobs: Sequence[Callable[[], None]], *, concurrent: bool) -> None:
        """Fork independent jobs once. The caller owns the last job and the join."""
        if not concurrent or len(jobs) == 1:
            for job in jobs:
                job()
            return
        with gpu.concurrent_worlds():
            caller = gpu.current_stream()
            streams = self.batch_streams[: len(jobs) - 1]
            for job, stream in zip(jobs[:-1], streams, strict=True):
                stream.wait_stream(caller)
                with gpu.stream(stream):
                    job()
            jobs[-1]()
            for stream in streams:
                caller.wait_stream(stream)

    def validate_bindings(self) -> None:
        if len(self.frames) != len(self.worlds) or not all(map(callable, self.frames)):
            raise RuntimeError("Missing world frame schedule")
        if tuple(self.settings) != self.worlds or len(self.counters) != len(
            self.worlds
        ):
            raise RuntimeError(
                "Execution settings and counters must follow world order"
            )

    def __init__(
        self,
        simulation: ExecutionSession,
        common: SolverSettings,
        previous: Execution | None = None,
        edited: int | None = None,
    ):
        from enjade.core.search import MeshSearch, PageCache

        self.worlds = tuple(simulation.worlds)
        self.settings = {w: world_settings(w, common) for w in self.worlds}
        self.frames: tuple[Callable[[], None], ...] = ()
        self.pending: set[object] = set()
        self.counters: gpu.Tensor = (
            previous.counters
            if previous is not None
            else gpu.zeros((len(self.worlds), _COUNTERS.itemsize), dtype=gpu.int8)
        )
        self.stats: dict[object, dict[str, gpu.Tensor]] = {}
        self.mpm: dict[object, dict[str, object]] = {}
        self.dt = simulation.dt
        self.width = (
            len(self.worlds) if simulation.batch_execution == "concurrent" else 1
        )
        budget = MeshBudget.device(gpu.device_properties(), self.width)
        connections = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "")
        queues = (
            int(connections) if connections.isdecimal() and len(connections) <= 2 else 8
        )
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
                w.contact_schedule = MeshSearch(
                    options.audit_contact_queues, budget, self.stats[w], w.contact_grid
                )
            elif self.width > 1 and dynamic:
                self.stats[w] = _counter_views(self.counters[index])
                w.contact_cache = PageCache(budget, self.stats[w], w.contact_grid)

    def bind(self, owner: DualStateSolve, w: ScheduledWorld):
        options = self.settings[w]
        if owner.mpm_assembly is not None:
            # Record the actual bound kernels, including replacements. Reports
            # must not recalculate a policy from mutable material settings.
            budget = w.mesh_budget
            assert budget is not None
            report: dict[str, object] = {
                "share": budget.share,
                "concurrent": budget.concurrent,
                "response_grid": w.response_grid,
                "numeric_grid": owner.mpm_assembly.numeric_workers,
                "dat_coordinates": options.hybrid_dat_coordinates,
            }
            grid = owner.mpm_assembly.solid_grid
            report.update(
                support_grid=grid.support_grid,
                product_grid=owner.pcg.blocks,
                occupied_bins=owner.mpm_assembly.mpm.occupied_bins,
                sorted_transfer=grid.sorted_transfer,
            )
            if owner.grid_limits is not None and owner.grid_limits.spatial:
                report.update(owner.grid_limits.row_schedule)
            self.mpm[w] = report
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
                    max(
                        float(np.abs(body.points).sum(1).max(initial=0)),
                        max(
                            (
                                float(s.radius_from_body_origin())
                                for s in body.primitives
                            ),
                            default=0.0,
                        ),
                    )
                    for body in w.model.bodies
                )
            assert w.mesh_budget is not None
            owner.iterations.exit_test = OuterExit(
                w.mesh_budget, record, options.outer_speed * self.dt, radius
            )

    def bind_frames(
        self,
        simulation: ExecutionSession,
        edited: int | None = None,
    ) -> None:
        from weakref import proxy

        from enjade.execution.scheduler.materials import advance_frame

        sim = proxy(simulation)

        def frame(i: int, w: ScheduledWorld, solver: DualStateSolve | None):
            if edited is not None and i != edited:
                return simulation.execution.frames[i]
            return partial(advance_frame, sim, w, solver)

        self.frames = tuple(
            frame(i, w, self.solvers[i] if w.has_solid else None)
            for i, w in enumerate(self.worlds)
        )
        self.validate_bindings()

    def prepare(self):
        if self.pending:
            from enjade.core.search import prepare_tables

            schedules: list[MeshSearch] = []
            for w in self.worlds:
                if w in self.pending:
                    assert w.contact_schedule is not None
                    schedules.append(w.contact_schedule)
            prepare_tables(schedules)
            self.pending.clear()

    def report(self) -> list[ExecutionReport]:
        reports: list[ExecutionReport] = []
        with allow_host_comm(
            reason="Collect per-world scheduler counters for the execution report"
        ):
            snapshot = (
                self.counters.numpy().view(_COUNTERS).reshape(-1)
                if self.stats
                else None
            )
        for index, w in enumerate(self.worlds):
            options = self.settings[w]
            assert w.mesh_budget is not None
            info: ExecutionReport = {
                "grid": w.contact_grid,
                "share": w.mesh_budget.share,
                "concurrent": self.width,
            }
            if w.has_solid:
                solver = self.solvers[index]
                pcg = solver.pcg
                info["contact_models"] = {
                    c.value: c.dat for c in sorted(w.contact_models)
                }
                info["pcg"] = {
                    "workers": pcg.blocks,
                    "resident": True,
                    "inner": pcg.inner,
                    "residual_forwarding": pcg.residual_forwarding,
                    "matrix_free": solver.assembly.data.is_mpm,
                    "preconditioners": pcg.preconditioners,
                    "parallel_preconditioning": bool(pcg.split),
                    "coarse": pcg.correction is not None,
                }
                span = w.model.material_slice("fem")
                if span.stop > span.start:
                    info["fem"] = {
                        "vertices": span.stop - span.start,
                        "overlap": solver.assembly_plan.overlap_bulk,
                    }
                if w.model.bodies:
                    info["rigid"] = {
                        "bodies": len(w.model.bodies),
                        "dofs": solver.assembly.data.body_dofs,
                    }
            if w.flow is not None:
                info["fluid"] = {
                    **w.flow.schedule_report(),
                    "concurrent": self.width,
                    "share": w.mesh_budget.share,
                }

            if w.rod is not None:
                info["rod"] = w.rod.schedule_report()

            if w in self.mpm:
                info["mpm"] = self.mpm[w].copy()
            if w.contact_schedule:
                assert snapshot is not None
                info = {**info, **w.contact_schedule.report(snapshot[index])}
            elif w.contact_cache is not None:
                assert snapshot is not None
                with allow_host_comm(
                    reason="Collect per-world scheduler counters for the execution report"
                ):
                    info["cache"] = snapshot[index]["cache"][0, :2].tolist()
            for key, enabled in (
                ("inner", options.inner_rtol),
                ("outer", options.outer_speed),
            ):
                if enabled and w.has_solid:
                    assert snapshot is not None
                    with allow_host_comm(
                        reason="Collect per-world scheduler counters for the execution report"
                    ):
                        calls, updates, early = snapshot[index][key].tolist()
                    iteration: IterationReport = {
                        "calls": calls,
                        "updates": updates,
                        "early": early,
                    }
                    if key == "inner":
                        info["inner"] = iteration
                    else:
                        info["outer"] = iteration
            reports.append(info)
        return reports


class OuterExit:
    def __init__(
        self, budget: MeshBudget, stats: gpu.Tensor, eps: float, radius: float
    ):
        self.stats, self.eps, self.radius = stats, eps, radius
        self.count = gpu.zeros(2, dtype=gpu.int32)
        self.maxima = gpu.empty(min(256, budget.share), dtype=gpu.float32)

    def decide(self, pcg: _ExitInput, budget: int, repeat: int, middle: int):
        a = pcg.assembly
        kernels = execution_kernels().scheduler.queues.kernel
        stream = gpu.current_stream().native_handle
        # Grid lift includes embedded samples between the grid prefix and FEM.
        values, n = pcg.soft_result.cute_flat, 3 * a.soft
        if n > 1024:
            blocks = min(len(self.maxima), (n + 255) // 256)
            kernels.maxima(values, n, self.maxima.cute_flat, blocks, stream)
            values, n = self.maxima.cute_flat, blocks
        kernels.decide(
            values,
            n,
            a.body_direction.cute_flat if a.bodies else values,
            a.bodies,
            self.radius,
            self.count.cute_flat,
            self.stats.cute_flat,
            budget,
            self.eps,
            repeat,
            middle,
            stream,
        )
