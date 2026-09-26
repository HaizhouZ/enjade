"""GPU-only old/new compact geometry comparison; no CPU derivative oracle."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import tilelang.language.common as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.tile_backend import jit
from vertex_lab.tile_math import bend_geometry, streamed_compact_bend_geometry


@jit
def compare_geometry(count: int):
    @T.prim_func
    def main(
        X: T.Tensor((count, 4, 3), "float32"),
        Out: T.Tensor((count, 4, 2, 4), "float32"),
        Valid: T.Tensor((count, 4, 2), "int32"),
    ):
        with T.Kernel(T.ceildiv(count * 4, 128)) as bx:
            for t in T.Parallel(128):
                work = bx * 128 + t
                if work < count * 4:
                    e, order = work // 4, work % 4
                    x = T.alloc_local((4, 3), "float32")
                    ids = T.alloc_local((4, 1), "int32")
                    unused_i = T.alloc_local((1,), "int32")
                    unused_f = T.alloc_local((1,), "float32")
                    for i in T.unroll(4):
                        ids[i, 0] = i
                        for k in T.unroll(3):
                            x[i, k] = X[e, i, k]
                    for variant in T.unroll(2, explicit=True):
                        grad = T.alloc_local((3,), "float32")
                        theta = T.alloc_local((1,), "float32")
                        valid = T.alloc_local((1,), "int32")
                        T.clear(grad)
                        if variant == 0:
                            bend_geometry(
                                0,
                                order,
                                unused_i,
                                unused_f,
                                x,
                                False,
                                True,
                                grad,
                                theta,
                                valid,
                                contracted=True,
                                reuse_indices=True,
                                element_positions=(x,),
                                static_layout=(0,) * 64,
                                compact=True,
                                bind_scalars=True,
                                record=(ids, unused_f, 0, 0),
                            )
                        else:
                            streamed_compact_bend_geometry(x, order, grad, theta, valid)
                        Valid[e, order, variant] = valid[0]
                        Out[e, order, variant, 0] = theta[0]
                        for k in T.unroll(3):
                            Out[e, order, variant, k + 1] = grad[k]

    return main


def main():
    geometries = []
    for frame in (56, 110, 156):
        p = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        edges = p["edge_indices"]
        geometries.append(p["reference"][edges[(edges >= 0).all(axis=1)]])
    # Input construction only: zero edge, collinear faces, and finite small faces.
    geometries.append(
        np.asarray(
            [
                [[0, 1, 0], [0, -1, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
                [[0, 1e-6, 0], [0, -1e-6, 1e-7], [0, 0, 0], [1, 0, 0]],
            ],
            dtype=np.float32,
        )
    )
    x = torch.as_tensor(np.concatenate(geometries), device="cuda")
    out = torch.empty((len(x), 4, 2, 4), device="cuda")
    valid = torch.empty((len(x), 4, 2), device="cuda", dtype=torch.int32)
    kernel = compare_geometry(len(x))
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    kernel(x, out, valid)
    branches = int(torch.count_nonzero(valid[:, :, 0] != valid[:, :, 1]))
    error = (out[:, :, 0] - out[:, :, 1]).abs()
    result = dict(
        geometries=len(x),
        corner_cases=len(x) * 4,
        branch_mismatches=branches,
        angle_absolute=float(error[:, :, 0].max()),
        gradient_absolute=float(error[:, :, 1:].max()),
        finite=bool(torch.isfinite(out).all()),
    )
    Path("results/world-pack-geometry-check.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    assert result["finite"] and branches == 0, result
    # Only independent-operation scheduling changed; do not silently accept a
    # numerical change if the compiler produces one. Investigate it explicitly.
    assert torch.equal(out[:, :, 0], out[:, :, 1]), result


if __name__ == "__main__":
    main()
