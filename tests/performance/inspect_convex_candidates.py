"""Read-only GJK iteration/distance census for a captured convex candidate list."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "src")
import numpy as np
import tilelang.language as T
from vertex_lab.common import runtime as rt

from vertex_lab.aot.backend import jit
from capture import load
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.arguments import ShapeState
from vertex_lab.contact.shape import pair_distance


@jit
def distances():
    ns, nv, nt, nq, nb, nc = T.dynamic("ns nv nt nq nb nc")

    @T.prim_func
    def main(
        Shapes: T.Tensor((ns, 4), "int32"),
        Data: T.Tensor((ns, 15), "float32"),
        Vertices: T.Tensor((nv, 3), "float32"),
        Triangles: T.Tensor((nt, 3), "int32"),
        Q: T.Tensor((1, nq, 3), "float32"),
        Pose: T.Tensor((1, nb, 7), "float32"),
        Pairs: T.Tensor((nc, 2), "int32"),
        Result: T.Tensor((1, nc, 7), "float32"),
        Status: T.Tensor((1, nc, 2), "int32"),
        Normals: T.Tensor((1, nc, 3), "float32"),
        tolerance: T.float32,
    ):
        with T.Kernel(T.ceildiv(nc, 32), threads=32) as block:
            for lane in T.Parallel(32):
                row = block * 32 + lane
                if row < nc:
                    pair_distance(
                        ShapeState(
                            SimpleNamespace(
                                shapes=Shapes, data=Data, triangles=Triangles
                            ),
                            Pose,
                            Q,
                        ),
                        Result,
                        Status,
                        0,
                        row,
                        Pairs[row, 0],
                        Pairs[row, 1],
                        tolerance,
                        Normals,
                    )

    return main


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    v = load(a.capture)
    i = v["ArgI"][0]
    f = v["ArgF"][0]
    m = i[Field.shape_geometry]
    ns, nv, nt = int(i[m + S.count]), int(i[m + S.vertices]), int(i[m + S.triangles])
    shapes = i[i[m + S.shapes] : i[m + S.shapes] + 4 * ns].reshape(-1, 4)
    params = f[i[m + S.data] : i[m + S.data] + 15 * ns].reshape(-1, 15)
    vertices = f[i[m + S.points] : i[m + S.points] + 3 * nv].reshape(-1, 3)
    triangles = i[
        i[Field.surface_tri_indices] : i[Field.surface_tri_indices] + 3 * nt
    ].reshape(-1, 3)
    tags = i[
        i[Field.vertex_shape] : i[Field.vertex_shape] + 2 * v["ArgQ"].shape[1]
    ].reshape(-1, 2)
    q = v["Queue"][0, : v["Sizes"][0, 0]]
    pairs = []
    for left, right in q:
        sa = tags[left, 0] - 1
        sb = tags[i[i[Field.surface_tri_indices] + 3 * right], 0] - 1
        if sa >= 0:
            pairs.append((sa, sb if sb >= 0 else -1 - right))
        elif sb >= 0:
            pairs.append((sb, -1 - nt - left))
    pairs = np.array(pairs, np.int32)
    n = len(pairs)
    values = [
        rt.tensor(z, device="cuda")
        for z in [shapes, params, vertices, triangles, v["ArgQ"], v["BodyPose"], pairs]
    ]
    result = rt.empty((1, n, 7), device="cuda")
    status = rt.empty((1, n, 2), device="cuda", dtype=rt.int32)
    normals = rt.empty((1, n, 3), device="cuda")
    distances()(
        *values, result, status, normals, 1e-7 * float(f[i[Field.length_scale]])
    )
    r = result.numpy()[0]
    s = status.numpy()[0]
    margin = float(v["ArgSettings"][0, 1])
    good = s[:, 0] == 1
    report = dict(
        pairs=n,
        margin_m=margin,
        status_counts={
            str(k): int(c) for k, c in zip(*np.unique(s[:, 0], return_counts=True))
        },
        iterations=dict(
            mean=float(s[:, 1].mean()),
            max=int(s[:, 1].max()),
            histogram={
                str(k): int(c) for k, c in zip(*np.unique(s[:, 1], return_counts=True))
            },
        ),
        near=int(np.sum(good & (r[:, 0] < margin))),
        over_1cm=int(np.sum(good & (r[:, 0] > 0.01))),
        over_5cm=int(np.sum(good & (r[:, 0] > 0.05))),
        distance_quantiles_m=np.quantile(r[good, 0], [0, 0.25, 0.5, 0.75, 1]).tolist(),
    )
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez(
        a.output.with_suffix(".npz"),
        pairs=pairs,
        results=r,
        status=s,
        normals=normals.numpy()[0],
    )
    print(report)


if __name__ == "__main__":
    main()
