"""Original Newton DAT oracle with genuine truncation on real candidates."""

import argparse
from pathlib import Path
import numpy as np
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import (
    create_vertex_triangle_division_plane_closest_pt,
    create_edge_edge_division_plane_closest_pt,
    planar_truncation_t,
)


@wp.kernel
def original(
    c: wp.array2d[int],
    r: wp.array[wp.vec3],
    d: wp.array[wp.vec3],
    eps: float,
    gamma: float,
    t: wp.array[float],
):
    i = wp.tid()
    a = c[i, 1]
    b = c[i, 2]
    e = c[i, 3]
    f = c[i, 4]
    dummy = wp.vector(False, False, False, False, length=4, dtype=wp.bool)
    normal = wp.vec3(0.0)
    plane = wp.vec3(0.0)
    if c[i, 0] == 0:
        dummy, normal, plane = create_vertex_triangle_division_plane_closest_pt(
            r[a], d[a], r[b], d[b], r[e], d[e], r[f], d[f]
        )
    else:
        dummy, normal, plane = create_edge_edge_division_plane_closest_pt(
            r[a], d[a], r[b], d[b], r[e], d[e], r[f], d[f]
        )
    for j in range(4):
        if not dummy[j]:
            v = c[i, j + 1]
            wp.atomic_min(
                t, v, planar_truncation_t(r[v], d[v], normal, plane, eps, gamma)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    for folder in sorted(a.root.glob("probe_*")):
        x = dict(np.load(folder / "sweep.npz"))
        r = wp.array(x["reference"], dtype=wp.vec3)
        c = wp.array(x["dat_candidates"], dtype=int)
        t = wp.ones(len(r))
        rng = np.random.default_rng(917)
        out = {}
        for j, scale in enumerate([0.0, 0.001, 0.01]):
            candidate = x["trace_dstar"][0] + scale * rng.normal(
                size=x["reference"].shape
            ).astype(np.float32)
            d = wp.array(candidate, dtype=wp.vec3)
            t.fill_(1)
            wp.launch(
                original,
                len(x["dat_candidates"]),
                inputs=[c, r, d, float(x["dat_eps"]), float(x["dat_gamma"])],
                outputs=[t],
            )
            out[f"d_{j}"] = candidate
            out[f"t_{j}"] = t.numpy()
        np.savez_compressed(folder / "dat-oracle.npz", **out)
        print(
            folder.name, [int(np.sum(out[f"t_{j}"] < 1)) for j in range(3)], flush=True
        )
