"""Force and constraint updates in a fixed contact geometry."""

import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda

from enjade.aot.declarations import variants
from enjade.assembly.bsr.runtime import element_factors


@cute.kernel
def _forces(
    forces: cute.Tensor,
    elements: cute.Tensor,
    aligned: cute.Tensor,
    prior0: cute.Tensor,
    prior1: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    tri_count: cutlass.Int32,
    tetrahedral: cutlass.Boolean,
):
    element = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    # Reuse the material law. Tangent-only expressions have no global output.
    scratch = cute.make_rmem_tensor(
        cute.make_layout((1, 32), stride=(0, 1)), cutlass.Float32
    )
    element_factors(
        scratch,
        forces,
        elements,
        aligned,
        prior0,
        prior1,
        integers,
        scalars,
        tri_count,
        tetrahedral,
        element,
        factor_row=0,
    )


@variants(())
@cute.jit
def forces(
    force: cute.Tensor,
    elements: cute.Tensor,
    aligned: cute.Tensor,
    prior0: cute.Tensor,
    prior1: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    tri_count: cutlass.Int32,
    tetrahedral: cutlass.Boolean,
    stream: cuda.CUstream,
):
    _forces(
        force,
        elements,
        aligned,
        prior0,
        prior1,
        integers,
        scalars,
        tri_count,
        tetrahedral,
    ).launch(
        grid=(cute.ceil_div(cute.size(elements, mode=[0]), 128), 1, 1),
        block=(128, 1, 1),
        stream=stream,
    )


@cute.kernel
def _body_load(
    pose: cute.Tensor,
    target: cute.Tensor,
    params: cute.Tensor,
    basis: cute.Tensor,
    mode: cute.Tensor,
    rhs: cute.Tensor,
    inv_dt2: cutlass.Float32,
):
    body, w, _ = cute.arch.block_idx()
    col = cute.arch.thread_idx()[0]
    if col < 12 and mode[body] == 0:
        # Physical ABD load contracted with the cached coordinate basis.
        load = cutlass.Float64(0)
        trace = params[w, body, 1] + params[w, body, 5] + params[w, body, 9]
        for i in cutlass.range_constexpr(3):
            load -= (
                cutlass.Float64(basis[w, body, i, col])
                * params[w, body, 0]
                * inv_dt2
                * (pose[w, body, i] - target[w, body, i])
            )
            for j in cutlass.range_constexpr(3):
                f = cutlass.Float64(0)
                for k in cutlass.range_constexpr(3):
                    moment = (
                        0.5 * trace * cutlass.Float32(j == k)
                        - params[w, body, 1 + 3 * j + k]
                    )
                    f -= (
                        cutlass.Float64(moment)
                        * inv_dt2
                        * (
                            pose[w, body, 3 + 3 * k + i]
                            - target[w, body, 3 + 3 * k + i]
                        )
                    )
                    gram = cutlass.Float32(-cutlass.Float32(j == k))
                    for h in cutlass.range_constexpr(3):
                        gram += (
                            pose[w, body, 3 + 3 * j + h] * pose[w, body, 3 + 3 * k + h]
                        )
                    f -= (
                        4.0
                        * cutlass.Float64(params[w, body, 10])
                        * pose[w, body, 3 + 3 * k + i]
                        * gram
                    )
                load += cutlass.Float64(basis[w, body, 3 + 3 * j + i, col]) * f
        rhs[w, body, col] = cutlass.Float32(load)


@variants(())
@cute.jit
def body_load(
    pose: cute.Tensor,
    target: cute.Tensor,
    params: cute.Tensor,
    basis: cute.Tensor,
    mode: cute.Tensor,
    rhs: cute.Tensor,
    inv_dt2: cutlass.Float32,
    stream: cuda.CUstream,
):
    _body_load(pose, target, params, basis, mode, rhs, inv_dt2).launch(
        grid=(cute.size(pose, mode=[1]), cute.size(pose, mode=[0]), 1),
        block=(32, 1, 1),
        stream=stream,
    )


def aot_exports():
    yield forces, (), "refinement_forces"
    yield body_load, (), "refinement_body_load"


def aot_arguments(function, choices):
    i, f = cutlass.Int32, cutlass.Float32
    signature = (
        [(f, 2), (cutlass.Uint32, 2), (f, 3), (f, 3), (f, 3), (i, 2), (f, 2)]
        if function is forces
        else [(f, 3), (f, 3), (f, 3), (f, 4), (i, 1), (f, 3)]
    )
    args = [
        cute.runtime.make_fake_tensor(
            t,
            tuple(cute.sym_int32() for _ in range(rank)),
            (*[cute.sym_int64() for _ in range(rank - 1)], 1),
        )
        for t, rank in signature
    ]
    scalars = (i(1), cutlass.Boolean(False)) if function is forces else (f(1),)
    return (*args, *scalars, make_fake_stream())
