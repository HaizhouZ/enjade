"""Global conservative advancement for linear FEM and affine-body trajectories."""

import ctypes

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute

from cutlass.cute.runtime import load_module
from vertex_lab.aot.declarations import tensor_arguments, variants
from vertex_lab.aot.dispatch import artifact_directory
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.common.views import leading_slice
from vertex_lab.model.data import TransitionPhase


@cute.kernel
def _sweep(
    ints: cute.Tensor,
    scalars: cute.Tensor,
    pos: cute.Tensor,
    delta: cute.Tensor,
    planes: cute.Tensor,
    alpha: cute.Tensor,
):
    block, w, _ = cute.arch.block_idx()
    lane = block * 128 + cute.arch.thread_idx()[0]
    layout = leading_slice(ints, w)
    F = leading_slice(scalars, w)
    best = cutlass.Float32(1)
    n = cute.size(pos, mode=[1])
    for v in cutlass.range(lane, n, 128 * 128):
        if (
            layout[Field.collision_vertex_mask] == 0
            or layout[layout[Field.collision_vertex_mask] + v] != 0
        ):
            for p in cutlass.range(cute.size(planes, mode=[1])):
                gap = -cutlass.Float64(planes[w, p, 7]) - cutlass.Float64(
                    F[layout[Field.collision_thickness] + v]
                )
                speed = cutlass.Float64(0)
                for k in cutlass.range_constexpr(3):
                    gap += cutlass.Float64(planes[w, p, k]) * pos[w, v, k]
                    speed += cutlass.Float64(planes[w, p, k]) * delta[w, v, k]
                if speed < 0:
                    best = min(best, cutlass.Float32(0.999 * max(0.0, gap / -speed)))
    if best < 1:
        cute.arch.atomic_fmin(alpha.iterator + 3 * w + 2, best)


@cute.kernel
def _broadcast(
    alpha: cute.Tensor, factors: cute.Tensor, bodies: cute.Tensor, counters: cute.Tensor
):
    block, w, _ = cute.arch.block_idx()
    j = block * 128 + cute.arch.thread_idx()[0]
    step = min(alpha[w, 0], min(alpha[w, 1], alpha[w, 2]))
    if j == 0 and cute.size(counters, mode=[1]) > 0:
        counters[w, 0] += 1
        if step == 0:
            counters[w, 1] += 1
        if step < 1:
            counters[w, 2] += 1
            for k in cutlass.range_constexpr(3):
                if alpha[w, k] == step:
                    counters[w, 3 + k] += 1
    if j < cute.size(factors, mode=[1]):
        factors[w, j] = step
    if j < cute.size(bodies, mode=[1]):
        bodies[w, j] = step


@cute.kernel
def _stamp(end: cutlass.Constexpr, counters: cute.Tensor):
    world = cute.arch.block_idx()[0]
    now = cute.arch.globaltimer()
    if cutlass.const_expr(end):
        counters[world, 7] += now - counters[world, 6]
    else:
        counters[world, 6] = now


@variants(())
@cute.jit
def begin(counters: cute.Tensor, stream: cuda.CUstream):
    _stamp(False, counters).launch(
        grid=[cute.size(counters, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream
    )


@variants(())
@cute.jit
def sweep(
    ints: cute.Tensor,
    scalars: cute.Tensor,
    pos: cute.Tensor,
    delta: cute.Tensor,
    planes: cute.Tensor,
    alpha: cute.Tensor,
    factors: cute.Tensor,
    bodies: cute.Tensor,
    counters: cute.Tensor,
    stream: cuda.CUstream,
):
    _sweep(ints, scalars, pos, delta, planes, alpha).launch(
        grid=[128, cute.size(pos, mode=[0]), 1], block=[128, 1, 1], stream=stream
    )
    _broadcast(alpha, factors, bodies, counters).launch(
        grid=[
            cute.ceil_div(
                max(cute.size(factors, mode=[1]), cute.size(bodies, mode=[1])), 128
            ),
            cute.size(pos, mode=[0]),
            1,
        ],
        block=[128, 1, 1],
        stream=stream,
    )
    if cute.size(counters, mode=[1]) > 0:
        _stamp(True, counters).launch(
            grid=[cute.size(pos, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream
        )


class MeshInput(ctypes.Structure):
    _fields_ = [
        (name, dtype)
        for dtype, names in (
            (ctypes.c_void_p, "layout queue sizes parameters position delta alpha"),
            (ctypes.c_int, "worlds vertices capacity layout_stride parameter_stride "
                           "tri edge mask body_count owner filter thickness"),
            (ctypes.c_double, "radius"),
        )
        for name in names.split()
    ]


def bind_sweeps(ints, scalars, pos, delta, queue, sizes, planes, alpha, factors, bodies, counters, radius):
    arrays = (ints, queue, sizes, scalars, pos, delta, alpha)
    if not all(t.is_contiguous() for t in arrays) or sizes.shape[1] != 2 or queue.shape[2] != 2:
        raise ValueError("Unexpected ACCD storage layout")
    data = MeshInput(
        *(t.data_ptr() for t in arrays), *pos.shape[:2], queue.shape[1], ints.shape[1], scalars.shape[1],
        Field.surface_tri_indices, Field.surface_edge_indices, Field.collision_vertex_mask,
        Field.body_count, Field.vertex_body, Field.body_collision_filter, Field.collision_thickness, radius,
    )
    native = ctypes.CDLL(str(artifact_directory() / "libuipc_accd.so")).enjade_accd
    native.argtypes = [MeshInput, ctypes.c_void_p]
    native.restype = ctypes.c_int
    module = load_module(str(artifact_directory() / "contact_global_ccd.so"))
    start = (
        gpu.BoundLaunch(module["global_ccd_begin"], counters.as_cute(1))
        if counters.shape[1]
        else None
    )
    tensors = (ints, scalars, pos, delta, planes, alpha, factors, bodies, counters)
    finish = gpu.BoundLaunch(module["global_ccd_sweep"], *(t.as_cute(t.ndim - 1) for t in tensors))

    def launch():
        if start:
            start()
        status = native(data, gpu.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"ACCD launch failed with CUDA status {status}")
        finish()

    return launch


def bind(owner, model, record_stats=False):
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
    counters = gpu.zeros((integ.positions.shape[0], 8 if record_stats else 0), dtype="int64")
    check = bind_sweeps(
        integ.integers, integ.scalars, integ.positions, integ.displacement, pages.Queue, pages.Sizes,
        d.plane_data.table, alpha, integ.factors, d.body.factor, counters, model.contact.radius,
    )

    def accept(reset):
        for launch in owner.transitions[TransitionPhase.ANCHOR_BIND]:
            launch()
        if model.bodies:
            start = model.soft_vertex_count
            integ.displacement[:, start:].copy_(d.body.curve[:, start:, :3])
        pages.Sizes.zero_()
        integ.status[:, :2].zero_()
        if d.search_builder is not None:
            for launch in d.search_builder.broad_phase[reset]:
                launch()
        if reset:
            # AL starts the first contact linearization at the frame-start anchor.
            return
        alpha.fill_(1.0)
        check()
        for launch in publish:
            launch()

    phase = TransitionPhase.ANCHOR_ACCEPT
    (ordinary,) = owner.states[phase]
    soft = gpu.BoundLaunch(
        ordinary._function,
        *ordinary._arguments[:-1],
        owner.plane_table[:, :0].as_cute(2),
    )
    publish = [soft]
    if owner.body_transition is not None:
        body = owner.body_transition
        publish += [body.states[phase.value], *body.anchor_calls]
    owner.accept = owner.final_accept = accept

    def report():
        rows = counters.numpy() if record_stats else []
        return dict(
            dat_solver="global CCD (libuipc ACCD)",
            geometry="linear FEM/ABD",
            accd_eta=0.001,
            accd_max_iter=1000,
            counts=[dict(zip(("calls", "zero", "shortened", "vt", "ee", "plane"), map(int, row[:6])))
                    for row in rows],
            toi_and_reduce_us=[float(row[7]) / max(1, int(row[0])) / 1000 for row in rows],
        )

    return report


def aot_exports():
    yield begin, (), "global_ccd_begin"
    yield sweep, (), "global_ccd_sweep"


def aot_arguments(function, choices):
    layouts = {"ints": (2, "i"), "counters": (2, "i64"),
               "pos": (3, "f"), "delta": (3, "f"), "planes": (3, "f")}
    return tensor_arguments(function, choices, lambda name: layouts.get(name, (2, "f")))
