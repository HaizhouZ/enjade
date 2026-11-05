"""Frozen-AL line work versus independent affine geometry, including sliders."""

import json
from pathlib import Path

import numpy as np
import tilelang
import tilelang.language as T

from tests.body.check_affine_system import joint_reference
from vertex_lab.aot.backend import _compile_flags, _pass_configs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.affine import joint_work_correction


def program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        State: T.Tensor((n, 2, 12), "float32"),
        Direction: T.Tensor((n, 2, 12), "float32"),
        Frames: T.Tensor((n, 2, 7), "float32"),
        Response: T.Tensor((n, 13), "float32"),
        Result: T.Tensor((n, 9), "float32"),
    ):
        with T.Kernel(n, threads=32) as task:
            if T.get_thread_binding() == 0:
                state = T.alloc_local((2, 12), "float32")
                direction = T.alloc_local((2, 12), "float32")
                frames = T.alloc_local((2, 7), "float32")
                response = T.alloc_local((13,), "float32")
                work = T.alloc_local((9,), "float32")
                for side in T.unroll(2):
                    for a in T.unroll(12):
                        state[side, a] = State[task, side, a]
                        direction[side, a] = Direction[task, side, a]
                    for a in T.unroll(7):
                        frames[side, a] = Frames[task, side, a]
                for r in T.unroll(13):
                    response[r] = Response[task, r]
                joint_work_correction(
                    state, direction, frames, task % 4, 1e3, 30.0, response, work
                )
                for choice in T.unroll(9):
                    Result[task, choice] = work[choice]

    return main


def main():
    rng = np.random.default_rng(19)
    n = 32
    state = (0.04 * rng.normal(size=(n, 2, 12))).astype(np.float32)
    state[:, :, 3:] += np.eye(3, dtype=np.float32).ravel()
    direction = (0.08 * rng.normal(size=(n, 2, 12))).astype(np.float32)
    frames = (0.1 * rng.normal(size=(n, 2, 7))).astype(np.float32)
    frames[:, :, 3:] = (1, 0, 0, 0)
    response = rng.normal(size=(n, 13)).astype(np.float32)
    kernel = tilelang.compile(
        program(),
        target={"kind": "cuda", "arch": "sm_89"},
        execution_backend="tvm_ffi",
        compile_flags=_compile_flags,
        pass_configs=_pass_configs | {"tl.disable_thread_storage_sync": True},
    )
    destination = Path("build/abd-complete")
    kernel.export_library(str(destination / "joint-work.so"))
    assert b".f64" not in (destination / "joint-work.so").read_bytes()
    result = gpu.empty((n, 9))
    kernel(*[gpu.tensor(x) for x in (state, direction, frames, response)], result)
    actual = result.numpy()
    expected = np.zeros((n, 9))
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
            predicted = alpha * derivative
            expected[task, choice] = np.sum(
                (change - predicted)
                * (-response[task] + 0.5 * weight * (change + predicted))
            )
    error = np.max(np.abs(actual - expected))
    np.testing.assert_allclose(actual, expected, atol=1.5e-5, rtol=4e-4)
    report = dict(
        cases=n,
        choices=9,
        maximum_absolute_work_error=float(error),
        fp64_in_device=False,
    )
    (destination / "joint-work.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
