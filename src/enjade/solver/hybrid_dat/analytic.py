"""Seven-mode final DAT for floating spheres and capsules on a horizontal ground plane."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import cutlass
import numpy as np
from kCuteDSL.core import allow_host_comm

from enjade.backend.aot.dispatch import solver_kernels
from enjade.solver.hybrid_dat.admission.spec import ROWS_PER_SHAPE
from enjade.solver.hybrid_dat.dat_joint import RowLaunch

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from enjade.backend.runtime import Tensor
    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import ContactBodyGeometry, SearchGeometry
    from enjade.core.contracts import DATReport
    from enjade.solver.assembly.bsr.step import AssemblyAlgo
    from enjade.solver.hybrid_dat.bounded_admission import AdmissionGraph
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep
    from enjade.solver.hybrid_dat.rows import JointTables

    class _AnalyticSolver(Protocol):
        @property
        def assembly(self) -> AssemblyAlgo: ...

        joint_acceptance: JointBlockStep | None
        dat_counters: tuple[Tensor, ...]
        final_accept: Callable[[bool], None] | None

        def accept(self, reset: bool) -> None: ...


F = cutlass.Float64


def bind_folded(
    owners: Tensor,
    values: Tensor,
    rhs: Tensor,
    count: Tensor,
    source: Tensor,
    x: Tensor,
    status: Tensor,
    tol: float,
    ties: Tensor,
    budget: MeshBudget | None = None,
) -> tuple[AdmissionGraph, Callable[[], None], AdmissionGraph]:
    """Keep the reduction and its errors private until the original rows pass."""
    from enjade.backend import runtime as gpu
    from enjade.solver.hybrid_dat.bounded_admission import AdmissionGraph
    from enjade.solver.hybrid_dat.dat_rows import (
        bind_admission,
        simplex_bank,
    )

    rows, points = rhs.numel(), x.numel()
    compact = gpu.empty_like(values)
    candidate = gpu.zeros_like(x)
    cost = source.clone()
    error = gpu.zeros_like(status)
    dims = cutlass.Int32(rows), cutlass.Int32(points)
    fold = RowLaunch(
        solver_kernels().hybrid_dat.admission.kernel.fold_modes,
        owners,
        values,
        compact,
        ties,
        cost,
        *dims,
        blocks=(max(2 * rows, points) + 127) // 128,
    )
    check = RowLaunch(
        solver_kernels().hybrid_dat.admission.kernel.check_modes,
        owners,
        values,
        rhs,
        ties,
        candidate,
        x,
        *dims,
        error,
        F(tol),
        blocks=(max(rows, points) + 127) // 128,
    )
    # Both admissions have identical dimensions and run in sequence. A
    # fallback starts cold and never needs the reduced inverse or row table.
    bank = simplex_bank(points, rows)
    reduced, solve = bind_admission(
        owners,
        compact,
        rhs,
        count,
        cost,
        candidate,
        error,
        tol,
        bank=bank,
        budget=budget,
    )
    cold, fallback = bind_admission(
        owners,
        values,
        rhs,
        count,
        source,
        x,
        status,
        tol,
        bank=bank,
        budget=budget,
    )
    retry = gpu.conditional_stream()
    failed = RowLaunch(
        solver_kernels().hybrid_dat.admission.kernel.state_gate,
        error[2:],
        cutlass.Int32(32),
        blocks=1,
    )

    def enqueue() -> None:
        error.zero_()
        fold()
        solve()
        check()
        with gpu.conditional(gpu.ConditionalMode.IF, retry, failed):
            fallback()

    graph = AdmissionGraph(
        enqueue,
        reduced.admission_state,
        reduced.stats,
        reduced.direct_counts,
        reduced.buffers,
    )
    return graph, graph.solve, cold


def motion_shapes(
    bodies: Sequence[ContactBodyGeometry],
) -> tuple[list[list[float | np.float64]], list[int]]:
    """Validate that the analytic solids contain all old motion witnesses."""
    from enjade.core.layout.primitive import PrimitiveKind

    shapes: list[list[float | np.float64]] = []
    owners: list[int] = []
    for i, body in enumerate(bodies):
        if body.has_nonround_geometry:
            raise ValueError(
                "Primitive motion bounds require sphere/capsule collision geometry only"
            )
        points = np.asarray(body.points, dtype=np.float64)
        covered = np.zeros(len(points), dtype=bool)
        for shape in body.primitives:
            axis = np.zeros(3)
            if shape.kind == PrimitiveKind.CAPSULE:
                axis = shape.rotation[:, 2].astype(float) * shape.size[1]
            center = shape.translation.astype(float)
            delta = points - center
            length2 = axis @ axis
            if length2:
                delta -= np.clip(delta @ axis / length2, -1, 1)[:, None] * axis
            radius = float(shape.size[0])
            # Input geometry is stored as FP32, including independently rounded surface points.
            scale = np.linalg.norm(center) + np.sqrt(length2) + radius
            covered |= (
                np.linalg.norm(delta, axis=1)
                <= radius + 4 * np.finfo(np.float32).eps * scale
            )
            shapes.append([*center, radius, *axis])
            owners.append(i)
        if not covered.all():
            raise ValueError(
                f"Body {i} has motion points outside its sphere/capsule geometry"
            )
    return shapes, owners


def bind_spatial(
    solver: _AnalyticSolver,
    model: SearchGeometry,
    tables: JointTables,
    record_stats: bool,
    *,
    motion_bounds: bool = False,
) -> Callable[[], DATReport]:
    from copy import copy

    from enjade.backend import runtime as gpu
    from enjade.solver.hybrid_dat.bounded_admission import direct_passes
    from enjade.solver.hybrid_dat.dat_rows import bind_admission

    j = solver.joint_acceptance
    assert j is not None
    desc, frames, cols = tables
    ps: list[list[float | np.float32]] = []
    bs: list[int] = []
    shapes: list[list[float | np.float64]] = []
    shape_body: list[int] = []
    if motion_bounds:
        shapes, shape_body = motion_shapes(model.bodies)
    else:
        for i, b in enumerate(model.bodies):
            for x in b.points:
                ps.append([*x, 0.0])
                bs.append(i)
    nf = len(ps) * 6
    for i, b in enumerate(model.bodies):
        for shape in b.primitives:
            c = shape.translation
            sz = shape.size
            for s in [-1, 1] if len(sz) == 2 else [0]:
                ps.append([*(c + s * sz[-1] * shape.rotation[:, 2]), sz[0]])
                bs.append(i)
    nj = len(cols)
    nm = ROWS_PER_SHAPE * len(shapes)
    n = nj + nm + nf + len(ps) - nf // 6
    nb = len(model.bodies)

    def arr(
        x: ArrayLike
        | Sequence[float | np.float32 | np.float64]
        | Sequence[Sequence[float | np.float32 | np.float64]],
        d: str = "d",
    ) -> Tensor:
        return gpu.tensor(np.asarray(x, d))

    def dp(k: int) -> Tensor:
        return gpu.empty(k, dtype="float64")

    I = cutlass.Int32
    a, t = j.rigid.anchor, j.rigid.trial
    st = j.integration.status
    m, jv, jh = dp(nb * 36), dp(nj * 14), dp(nj)
    owners, vals, rhs = gpu.empty(2 * n, dtype="int32"), dp(14 * n), dp(n)
    count = arr([n], "i")
    source = gpu.zeros(14 * nb + 9)
    source[: 7 * nb].fill_(1.0)
    source[7 * nb + 9 :].fill_(1.0)
    x = gpu.zeros(7 * nb)
    caps = arr(np.ones(7 * nb))
    ties = gpu.zeros(nb, dtype="int32")
    budget = solver.assembly.budget
    inputs = owners, vals, rhs, count, source, x, st, 8e-7
    cold: AdmissionGraph | None = None
    if motion_bounds:
        device, solve, cold = bind_folded(*inputs, ties, budget)
    else:
        device, solve = bind_admission(*inputs, budget=budget)
    steps = [
        RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.decompose_velocity,
            a,
            t,
            I(nb),
            m,
            st,
            blocks=(nb + 3) // 4,
        ),
        RowLaunch(
            solver_kernels().hybrid_dat.joint_sources.kernel.joint_rows,
            a,
            t,
            m,
            arr(desc, "i"),
            arr(frames),
            st,
            jv,
            jh,
            blocks=len(desc),
        ),
        *([ties.zero_] if motion_bounds else []),
        RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.pack_spatial,
            a,
            t,
            m,
            arr(ps),
            arr(bs, "i"),
            arr(cols, "i"),
            jv,
            jh,
            owners,
            vals,
            rhs,
            I(nj),
            I(nf),
            I(n),
            arr(shapes or [[0.0] * 7]),
            arr(shape_body or [0], "i"),
            I(nm),
            ties,
            blocks=(n + 127) // 128,
        ),
        solve,
        RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.accept_spatial_motion,
            x,
            caps,
            a,
            t,
            m,
            j.integration.displacement,
            I(0),
            I(nb),
            st,
            j.integration.displacement,
            j.integration.factors,
            a,
            arr([0], "i"),  # No cloth vertices in this rigid-only launch.
            blocks=(nb * 12 + 127) // 128,
        ),
    ]
    final = copy(solver)
    jj = copy(j)
    final.joint_acceptance = jj

    def coupled() -> None:
        for step in steps:
            step()

    jj.solve = coupled
    jj.call_publish = lambda: None
    solver.final_accept = final.accept
    if record_stats:
        solver.dat_counters = device.counters + (
            cold.counters if cold is not None else ()
        )

    def report() -> DATReport:
        result: DATReport = {
            "final_columns": nb * 7,
            "intermediate_block_jacobi_sweeps": j.rounds,
            "lp_coordinates": "unit",
        }
        if record_stats:
            if cold is not None:
                with allow_host_comm(
                    reason="Collect analytic DAT retry and dual solve statistics"
                ):
                    result["unfolded_retry_stats"] = cold.stats.numpy().tolist()
            with allow_host_comm(
                reason="Collect analytic DAT retry and dual solve statistics"
            ):
                result.update(
                    final_rows=n,
                    final_dual=device.stats.numpy().tolist(),
                    final_direct_passes=direct_passes(device),
                    motion_rows=nf + nm,
                    joint_rows=nj,
                    plane_rows=n - nj - nf - nm,
                )
        return result

    return report
