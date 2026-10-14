# ruff: noqa: E402, E741
"""Replay the actual rigid grasp locking primitives through geometry production."""

import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
import torch
import tilelang.language.common as T
from vertex_lab.aot.tile_backend import jit
from vertex_lab.model.tile_body_geometry import body_reference_geometry
from vertex_lab.common.fields import Field


@jit
def make_check(count, n):
    @T.prim_func
    def main(
        I: T.Tensor((64 + 5 * count,), "int32"),
        F: T.Tensor((3 * n,), "float32"),
        G: T.Tensor((count, 10), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < count:
                    g = T.alloc_local((10,), "float32")
                    body_reference_geometry(e, I, F, g)
                    for k in T.unroll(10):
                        G[e, k] = g[k]

    return main


def main():
    root = Path("results/multi-rigid-body-design")
    cases = json.loads(
        (Path(__file__).parent / "fixtures/dat-lock-primitives.json").read_text()
    )["cases"]
    data = dict(
        positions=np.array([c["points"] for c in cases], np.float32).reshape(-1, 3),
        pairs=np.column_stack(
            [
                np.array([c["kind"] for c in cases]),
                np.arange(4 * len(cases)).reshape(-1, 4),
            ]
        ).astype(np.int32),
        geom=np.array([c["old_normal"] for c in cases], np.float32),
    )
    count = len(data["pairs"])
    n = len(data["positions"])
    I = np.zeros(64 + 5 * count, np.int32)
    I[Field.dat_candidates] = 64
    I[64:] = data["pairs"].ravel()
    F = data["positions"].ravel()
    out = torch.empty((count, 10), device="cuda")
    make_check(count, n)(torch.from_numpy(I).cuda(), torch.from_numpy(F).cuda(), out)
    geom = out.cpu().numpy()
    xyz = data["positions"][data["pairs"][:, 1:]].astype(float)
    front = np.where(
        data["pairs"][:, 0, None] == 0,
        np.arange(4)[None, :] == 0,
        np.arange(4)[None, :] < 2,
    )

    def gap(normals):
        p = np.sum(normals[:, None, :] * xyz, axis=2)
        return np.min(np.where(front, p, np.inf), axis=1) - np.max(
            np.where(~front, p, -np.inf), axis=1
        )

    old = gap(data["geom"][:, :3].astype(float))
    new = gap(geom[:, :3].astype(float))
    assert np.sum(old < -1e-7) > 0
    assert np.all(new[geom[:, 9] == 0] >= 0), new.min()
    result = dict(
        status="pass",
        candidates=count,
        old_invalid_planes=int(np.sum(old < 0)),
        new_invalid_planes=int(np.sum(new < 0)),
        old_min_gap=float(old.min()),
        new_min_gap=float(new.min()),
    )
    (root / "separating-plane.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
