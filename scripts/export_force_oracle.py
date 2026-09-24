"""Native scalar material/contact assembly on exported color-entry states."""

import argparse
from pathlib import Path
import sys
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from newton._src.solvers.vbd.particle_vbd_kernels import (
    evaluate_neo_hookean_membrane_force_hessian,
    evaluate_volumetric_neo_hookean_force_and_hessian,
    evaluate_dihedral_angle_based_bending_force_hessian,
)
from newton._src.solvers.vbd.soft_avbd import projected_contact_force


@wp.kernel
def evaluate(
    q: wp.array[wp.vec3],
    old: wp.array[wp.vec3],
    tri: wp.array2d[int],
    tp: wp.array[wp.mat22],
    tm: wp.array2d[float],
    ta: wp.array[float],
    tet: wp.array2d[int],
    vp: wp.array[wp.mat33],
    vm: wp.array2d[float],
    edge: wp.array2d[int],
    em: wp.array2d[float],
    ea: wp.array[float],
    el: wp.array[float],
    I: wp.array[int],
    F: wp.array[float],
    lam: wp.array[wp.vec3],
    ks: wp.array[float],
    dt: float,
    out: wp.array2d[wp.vec3],
    hout: wp.array2d[wp.mat33],
):
    v = wp.tid()
    force = wp.vec3(0.0)
    h = wp.mat33(0.0)
    for j in range(I[I[11] + v], I[I[11] + v + 1]):
        e = I[I[12] + j]
        fid = e // 3
        order = e % 3
        if tm[fid, 0] > 0.0 or tm[fid, 1] > 0.0:
            f, hc = evaluate_neo_hookean_membrane_force_hessian(
                fid,
                order,
                q,
                old,
                tri,
                tp[fid],
                ta[fid],
                tm[fid, 0],
                tm[fid, 1],
                tm[fid, 2],
                dt,
            )
            force += f
            h += hc
    out[v, 0] = force
    hout[v, 0] = h
    force = wp.vec3(0.0)
    h = wp.mat33(0.0)
    for j in range(I[I[15] + v], I[I[15] + v + 1]):
        e = I[I[16] + j]
        fid = e // 4
        order = e % 4
        if em[fid, 0] > 0.0:
            f, hc = evaluate_dihedral_angle_based_bending_force_hessian(
                fid, order, q, old, edge, ea, el, em[fid, 0], em[fid, 1], dt
            )
            force += f
            h += hc
    out[v, 1] = force
    hout[v, 1] = h
    force = wp.vec3(0.0)
    h = wp.mat33(0.0)
    for j in range(I[I[13] + v], I[I[13] + v + 1]):
        e = I[I[14] + j]
        fid = e // 4
        order = e % 4
        if vm[fid, 0] > 0.0 or vm[fid, 1] > 0.0:
            f, hc = evaluate_volumetric_neo_hookean_force_and_hessian(
                fid, order, old, q, tet, vp[fid], vm[fid, 0], vm[fid, 1], vm[fid, 2], dt
            )
            force += f
            h += hc
    out[v, 2] = force
    hout[v, 2] = h
    force = wp.vec3(0.0)
    h = wp.mat33(0.0)
    for je in range(I[I[18] + v], I[I[18] + v + 1]):
        en = I[I[19] + je]
        cid = en // 4
        slot = en % 4
        x = wp.vec3(0.0)
        xo = wp.vec3(0.0)
        for j in range(4):
            vi = I[I[17] + cid * 4 + j]
            if vi >= 0:
                w = F[I[44] + cid * 4 + j]
                x += w * q[vi]
                xo += w * old[vi]
        nn = wp.vec3(F[I[45] + cid * 3], F[I[45] + cid * 3 + 1], F[I[45] + cid * 3 + 2])
        slip = (
            x
            - xo
            - wp.vec3(
                F[I[47] + cid * 3], F[I[47] + cid * 3 + 1], F[I[47] + cid * 3 + 2]
            )
        )
        p = I[46] + cid * 7
        depth = F[p + 5] - wp.dot(nn, x)
        k = ks[cid]
        mu = F[p + 1]
        kd = F[p + 2]
        f = projected_contact_force(
            depth, slip, nn, k, mu, lam[cid], F[p + 3], F[p + 4]
        )
        hh = wp.mat33(0.0)
        if wp.dot(f, nn) > 0.0:
            hh = k * wp.outer(nn, nn)
            if mu > 0.0:
                hh += k * (wp.identity(n=3, dtype=float) - wp.outer(nn, nn))
            approach = wp.dot(nn, slip)
            if approach < 0.0:
                f -= (kd / dt) * approach * nn
                hh += (kd / dt) * wp.outer(nn, nn)
        weight = F[I[44] + cid * 4 + slot]
        force += weight * f
        h += weight * weight * hh
    out[v, 3] = force
    hout[v, 3] = h


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input", type=Path)
    a = p.parse_args()
    x = dict(np.load(a.input))
    i, f = pack(x)
    conv = lambda value, dtype: wp.array(value, dtype=dtype)
    inputs = [
        conv(x["old_q"], wp.vec3),
        conv(x["tri_indices"], int),
        conv(x["tri_poses"], wp.mat22),
        conv(x["tri_materials"], float),
        conv(x["tri_areas"], float),
        conv(x["tet_indices"], int),
        conv(x["tet_poses"], wp.mat33),
        conv(x["tet_materials"], float),
        conv(x["edge_indices"], int),
        conv(x["edge_bending_properties"], float),
        conv(x["edge_rest_angle"], float),
        conv(x["edge_rest_length"], float),
        conv(i, int),
        conv(f, float),
        conv(x["contact_lam"], wp.vec3),
        conv(x["contact_params"][:, 0], float),
        float(x["dt"]),
    ]
    forces = wp.zeros((len(x["reference"]), 4), dtype=wp.vec3)
    hessians = wp.zeros((len(x["reference"]), 4), dtype=wp.mat33)
    out = {}
    for c in range(len(x["trace_q"])):
        q = conv(x["trace_q"][c], wp.vec3)
        wp.launch(evaluate, len(q), inputs=[q, *inputs], outputs=[forces, hessians])
        out[f"f_{c}"] = forces.numpy()
        out[f"h_{c}"] = hessians.numpy()
    np.savez_compressed(a.input.with_name("force-oracle.npz"), **out)
