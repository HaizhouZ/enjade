"""Frozen-AL line work versus independent affine geometry, including sliders."""

import json
from pathlib import Path

import numpy as np
import cutlass
import cuda.bindings.driver as cuda
from cutlass import cute

from tests.body.check_affine_system import joint_reference
from vertex_lab.common import runtime as gpu
from vertex_lab.model.affine import joint_work_correction


def program(directional=False):
    @cute.kernel
    def main(
        State: cute.Tensor,
        Direction: cute.Tensor,
        Frames: cute.Tensor,
        Response: cute.Tensor,
        Result: cute.Tensor,
    ):
        task = cute.arch.block_idx()[0]
        if cute.arch.thread_idx()[0] == 0:
            state = cute.make_rmem_tensor(cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32)
            direction = cute.make_rmem_tensor(cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32)
            frames = cute.make_rmem_tensor(cute.make_ordered_layout((2, 7), order=(1, 0)), cutlass.Float32)
            response = cute.make_rmem_tensor(cute.make_ordered_layout((13,), order=(0,)), cutlass.Float32)
            work = cute.make_rmem_tensor(cute.make_ordered_layout((9,), order=(0,)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                for a in cutlass.range_constexpr(12):
                    state[side, a] = State[task, side, a]
                    direction[side, a] = Direction[task, side, a]
                for a in cutlass.range_constexpr(7):
                    frames[side, a] = Frames[task, side, a]
            for r in cutlass.range_constexpr(13):
                response[r] = Response[task, r]
            joint_work_correction(
                state, direction, frames, task % 4, 1e3, 30.0, response, work, directional
            )
            for choice in cutlass.range_constexpr(9):
                Result[task, choice] = work[choice]

    @cute.jit
    def launch(State: cute.Tensor, Direction: cute.Tensor, Frames: cute.Tensor,
               Response: cute.Tensor, Result: cute.Tensor, stream: cuda.CUstream):
        main(State, Direction, Frames, Response, Result).launch(
            grid=[cute.size(State, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream)
    return launch


def main():
    rng = np.random.default_rng(19)
    n = 32
    state = (0.04 * rng.normal(size=(n, 2, 12))).astype(np.float32)
    state[:, :, 3:] += np.eye(3, dtype=np.float32).ravel()
    direction = (0.08 * rng.normal(size=(n, 2, 12))).astype(np.float32)
    frames = (0.1 * rng.normal(size=(n, 2, 7))).astype(np.float32)
    frames[:, :, 3:] = (1, 0, 0, 0)
    response = rng.normal(size=(n, 13)).astype(np.float32)
    result = gpu.empty((n, 9))
    fields = [*[gpu.tensor(x) for x in (state, direction, frames, response)], result]
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    kernel = cute.compile(program(), *tensors, stream, options="--gpu-arch sm_89")
    destination = Path("build/abd-complete")
    destination.mkdir(parents=True, exist_ok=True)
    kernel.export_to_c(str(destination), "joint-work")
    assert b".f64" not in (destination / "joint-work.o").read_bytes()
    kernel(*tensors, stream)
    actual = result.numpy()
    slope_kernel = cute.compile(program(True), *tensors, stream, options="--gpu-arch sm_89")
    slope_kernel(*tensors, stream)
    slopes = result.numpy()
    expected = np.zeros((n, 9))
    reference_slopes = np.zeros_like(expected)
    weight = np.r_[np.full(12, 1e3), 30.0]
    for task in range(n):
        x, d = state[task].astype(float), direction[task].astype(float)
        kind = task % 4
        initial = joint_reference(x, frames[task], kind)
        eps = 1e-5
        derivative = (
            joint_reference(x + eps * d, frames[task], kind)
            - joint_reference(x - eps * d, frames[task], kind)
        ) / (2 * eps)
        for choice in range(9):
            alpha = 2.0**-choice
            change = joint_reference(x + alpha * d, frames[task], kind) - initial
            if kind == 1:
                change[-1] = np.arctan2(np.sin(change[-1]), np.cos(change[-1]))
            rate = (
                joint_reference(x + (alpha + eps) * d, frames[task], kind)
                - joint_reference(x + (alpha - eps) * d, frames[task], kind)
            ) / (2 * eps)
            predicted = alpha * derivative
            reference_slopes[task, choice] = np.sum(
                rate * (weight * change - response[task])
                - derivative * (weight * predicted - response[task])
            )
            expected[task, choice] = np.sum(
                (change - predicted)
                * (-response[task] + 0.5 * weight * (change + predicted))
            )
    error = np.max(np.abs(actual - expected))
    np.testing.assert_allclose(actual, expected, atol=1.5e-5, rtol=4e-4)
    np.testing.assert_allclose(slopes, reference_slopes, atol=3e-5, rtol=4e-4)
    report = dict(
        maximum_absolute_slope_error=float(np.max(np.abs(slopes - reference_slopes))),
        cases=n,
        choices=9,
        maximum_absolute_work_error=float(error),
        fp64_in_device=False,
    )
    (destination / "joint-work.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
