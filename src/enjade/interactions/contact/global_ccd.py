"""Global conservative advancement for linear FEM and affine-body trajectories."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.core.capabilities import GlobalCCDGeometry, GlobalCCDSolve
from enjade.core.contracts import DATReport
from enjade.core.fields.spec import Field
from enjade.core.layout.data import TransitionPhase


class MeshInput(ctypes.Structure):
    _fields_ = [
        (name, dtype)
        for dtype, names in (
            (ctypes.c_void_p, "layout queue sizes parameters position delta alpha"),
            (
                ctypes.c_int,
                "worlds vertices capacity layout_stride parameter_stride tri edge mask body_count owner filter thickness",
            ),
            (ctypes.c_double, "radius"),
        )
        for name in names.split()
    ]


@lru_cache(maxsize=1)
def accd_entry(path: Path) -> Callable[[MeshInput, int], int]:
    native = ctypes.CDLL(str(path)).enjade_accd
    native.argtypes = [MeshInput, ctypes.c_void_p]
    native.restype = ctypes.c_int
    return native


def bind_sweeps(
    ints: gpu.Tensor,
    scalars: gpu.Tensor,
    pos: gpu.Tensor,
    delta: gpu.Tensor,
    queue: gpu.Tensor,
    sizes: gpu.Tensor,
    planes: gpu.Tensor,
    alpha: gpu.Tensor,
    factors: gpu.Tensor,
    bodies: gpu.Tensor,
    counters: gpu.Tensor,
    radius: float,
) -> Callable[[], None]:
    from enjade.backend.aot.dispatch import artifact_directory, contact_kernels

    arrays = (ints, queue, sizes, scalars, pos, delta, alpha)
    if (
        not all(t.is_contiguous() for t in arrays)
        or sizes.shape[1] != 2
        or queue.shape[2] != 2
    ):
        raise ValueError("Unexpected ACCD storage layout")
    data = MeshInput(
        *(t.data_ptr() for t in arrays),
        *pos.shape[:2],
        queue.shape[1],
        ints.shape[1],
        scalars.shape[1],
        Field.surface_tri_indices,
        Field.surface_edge_indices,
        Field.collision_vertex_mask,
        Field.body_count,
        Field.vertex_body,
        Field.body_collision_filter,
        Field.collision_thickness,
        radius,
    )
    native = accd_entry((artifact_directory() / "libuipc_accd.so").resolve())
    kernels = contact_kernels().global_ccd_ops.kernel
    start = (
        gpu.BoundLaunch(kernels.begin, counters.as_cute(1))
        if counters.shape[1]
        else None
    )
    tensors = (ints, scalars, pos, delta, planes, alpha, factors, bodies, counters)
    finish = gpu.BoundLaunch(kernels.sweep, *(t.as_cute() for t in tensors))

    def launch():
        if start:
            start()
        status = native(data, gpu.current_stream().cuda_stream)
        if status:
            gpu.raise_cuda_error("ACCD launch", status)
        finish()

    return launch


def bind(
    owner: GlobalCCDSolve, model: GlobalCCDGeometry, record_stats: bool = False
) -> tuple[Callable[[bool], None], Callable[[], DATReport]]:

    if (
        model.analytic_collision
        or model.mpm is not None
        or (model.bodies and owner.assembly.data.body_dofs != 12)
    ):
        raise ValueError("Global CCD supports mesh FEM and maximal-coordinate ABD")
    d = owner.dat
    pages = d.search_data
    integ = owner.integration
    alpha = gpu.ones((integ.positions.shape[0], 3))
    counters = (
        owner.ccd_counters[0]
        if record_stats
        else gpu.zeros((integ.positions.shape[0], 0), dtype="int64")
    )
    if record_stats:
        counters.zero_()
    check = bind_sweeps(
        integ.integers,
        integ.scalars,
        integ.positions,
        integ.displacement,
        pages.Queue,
        pages.Sizes,
        d.plane_data.table,
        alpha,
        integ.factors,
        d.body.factor,
        counters,
        model.contact.radius,
    )

    def accept(reset: bool) -> None:
        owner.bind_anchor_search(reset)
        alpha.fill_(1.0)
        check()
        for launch in publish:
            launch()

    phase = TransitionPhase.ANCHOR_ACCEPT
    (ordinary,) = owner.states[phase]
    soft = ordinary.with_last_argument(owner.plane_table[:, :0].as_cute(2))
    publish: list[Callable[[], object]] = [soft]
    if owner.body_transition is not None:
        body = owner.body_transition
        publish += [body.states[phase.value], *body.anchor_calls]

    def report() -> DATReport:
        with allow_host_comm(
            reason="Return CCD stats requested at a host report boundary"
        ):
            rows = (
                counters.numpy(expected=np.int64)
                if record_stats
                else np.empty((0, 8), dtype=np.int64)
            )
        return {
            "dat_solver": "global CCD (libuipc ACCD)",
            "geometry": "linear FEM/ABD",
            "accd_eta": 0.001,
            "accd_max_iter": 1000,
            "counts": [
                dict(
                    zip(
                        ("calls", "zero", "shortened", "vt", "ee", "plane"),
                        map(int, row[:6]),
                    )
                )
                for row in rows
            ],
            "toi_and_reduce_us": [
                float(row[7]) / max(1, int(row[0])) / 1000 for row in rows
            ],
        }

    return accept, report
