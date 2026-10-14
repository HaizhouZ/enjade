"""Direct producer and retained-feature geometry agreement, before deduplication."""

import sys, json

sys.path.insert(0, "src")
import numpy as np, torch
from vertex_lab.model.model import cloth
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.model.primitive import Primitive
from vertex_lab.common.fields import Field
from vertex_lab.aot.tile_backend import jit
import tilelang.language as T
from vertex_lab.contact.tile_primitive_geometry import primitive_ids, primitive_distance
from vertex_lab.contact.tile_contact_identity import (
    feature_ids,
    mesh_geometry,
    physical_mesh_geometry,
)

sys.path.append("tests/body")
from check_rigid import box


@jit
def program(analytic):
    ni, nf, n, npairs, nb = T.dynamic("ni nf n npairs nb")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        Pose: T.Tensor((1, nb, 7), "float32"),
        Pairs: T.Tensor((npairs, 3), "int32"),
        Keys: T.Tensor((npairs, 2), "int32"),
        Output: T.Tensor((npairs, 2, 22), "float32"),
    ):
        with T.Kernel(T.ceildiv(npairs, 128), threads=128) as block:
            row = block * 128 + T.get_thread_binding()
            if row < npairs:
                ids = T.alloc_local((4,), "int32")
                weights = T.alloc_local((4,), "float32")
                normal = T.alloc_local((3,), "float32")
                dist = T.alloc_local((1,), "float32")
                points = T.alloc_local((4, 3), "float32")
                status = T.alloc_local((1,), "int32")
                key = T.alloc_local((2,), "int32")
                a, b = Pairs[row, 1], Pairs[row, 2]
                if analytic:
                    primitive_ids(I, a, b, ids)
                    primitive_distance(
                        I,
                        F,
                        Q,
                        Pose,
                        0,
                        a,
                        b,
                        weights,
                        normal,
                        dist,
                        points,
                        status,
                        key=key,
                        ids=ids,
                    )
                else:
                    source = T.alloc_local((4,), "int32")
                    x = T.alloc_local((4, 3), "float32")
                    if Pairs[row, 0] == 0:
                        source[0] = a
                        for h in T.unroll(3):
                            source[h + 1] = I[I[Field.surface_tri_indices] + 3 * b + h]
                    else:
                        for side in T.unroll(2):
                            edge = a if side == 0 else b
                            u = I[I[Field.surface_edge_indices] + 4 * edge + 2]
                            v = I[I[Field.surface_edge_indices] + 4 * edge + 3]
                            source[2 * side], source[2 * side + 1] = (
                                T.min(u, v),
                                T.max(u, v),
                            )
                    for h in T.unroll(4):
                        for k in T.unroll(3):
                            x[h, k] = Q[source[h], k]
                    physical_mesh_geometry(
                        I,
                        Q,
                        Pairs[row, 0],
                        a,
                        b,
                        x,
                        source,
                        key,
                        ids,
                        weights,
                        normal,
                        dist,
                    )
                    status[0] = T.if_then_else(dist[0] > 1e-9, 1, 2)
                Keys[row, 0], Keys[row, 1] = key[0], key[1]
                for mode in T.unroll(2):
                    if mode == 1:
                        if analytic:
                            feature_ids(I, key[0], key[1], ids, analytic=True)
                            shape = I[I[Field.contact_features] + 2]
                            primitive_distance(
                                I,
                                F,
                                Q,
                                Pose,
                                0,
                                key[0] - shape,
                                T.if_then_else(key[1] >= shape, key[1] - shape, -1),
                                weights,
                                normal,
                                dist,
                                points,
                                status,
                                feature=ids,
                            )
                        else:
                            mesh_geometry(I, Q, key, ids, weights, normal, dist)
                    for h in T.unroll(4):
                        Output[row, mode, h] = weights[h]
                    for k in T.unroll(3):
                        Output[row, mode, 4 + k] = normal[k]
                    Output[row, mode, 7] = dist[0]
                    Output[row, mode, 8] = T.float32(status[0])
                    for h in T.unroll(4):
                        for k in T.unroll(3):
                            Output[row, mode, 10 + 3 * h + k] = (
                                points[h, k] if analytic else 0
                            )

    return main


results = []
for shape_name in ("mesh", "sphere", "capsule"):
    m = cloth(4, size=0.055, height=0.53, pinned=False, ground=False)
    m.contact.capacity = 1024
    bodies = [box("kinematic"), box("kinematic", center=(0.042, 0.004, 0.506))]
    if shape_name != "mesh":
        for body in bodies:
            body.primitives = [
                Primitive.sphere(0.02)
                if shape_name == "sphere"
                else Primitive.capsule(0.012, 0.018)
            ]
    m = m.with_bodies(bodies)
    s = Simulation([m], sweeps=1, cache_capacity=4096)
    install_dual_state_local_pcg(s, 5, residual_forwarding=True)
    w = s.worlds[0]
    batch = s.runtime_batches[0]
    I = w.args[0].flatten()
    F = w.args[1].flatten()
    Q = w.args[2].reshape(-1, 3)
    iv = I.cpu().numpy()
    meta = iv[Field.contact_features]
    edge, face, shape = iv[meta : meta + 3]
    nt = shape - face
    ne = face - edge
    tris = iv[
        iv[Field.surface_tri_indices] : iv[Field.surface_tri_indices] + nt * 3
    ].reshape(-1, 3)
    edges = iv[
        iv[Field.surface_edge_indices] : iv[Field.surface_edge_indices] + ne * 4
    ].reshape(-1, 4)[:, 2:]
    if shape_name == "mesh":
        pairs = [
            (0, v, t) for v in range(w.n) for t, tri in enumerate(tris) if v not in tri
        ]
        pairs += [
            (1, a, b)
            for a in range(ne)
            for b in range(a + 1, ne)
            if not (set(edges[a]) & set(edges[b]))
        ]
    else:
        pairs = [
            (2, a, -1 - t)
            for a in range(2)
            for t, tri in enumerate(tris)
            if len(set(tri)) == 3
        ]
        pairs += [(2, a, -1 - nt - v) for a in range(2) for v in range(16)]
        pairs += [(2, 0, 1)]
    pairs = torch.tensor(pairs, device="cuda", dtype=torch.int32)
    keys = torch.empty((len(pairs), 2), device="cuda", dtype=torch.int32)
    out = torch.zeros((len(pairs), 2, 22), device="cuda")
    fn = program(shape_name != "mesh")
    duplicate_count = 0
    worst = 0.0
    for move in ((0, 0, 0), (0.006, 0.01, 0.002), (-0.018, -0.02, 0)):
        pose = w.body_pose.clone().unsqueeze(0)
        pose[0, 0, :3] += torch.tensor(move, device="cuda")
        fn(I, F, Q, pose, pairs, keys, out)
        k = keys.cpu().numpy()
        g = out.cpu().numpy()
        valid = (g[:, 0, 8] == 1) & (g[:, 1, 8] == 1)
        indices = [*range(8), *range(10, 22)]
        values = g[:, 0, indices]
        ref = g[:, 1, indices]
        np.testing.assert_allclose(values[valid], ref[valid], rtol=3e-5, atol=3e-7)
        worst = max(worst, float(np.max(np.abs(values[valid] - ref[valid]))))
        seen = {}
        for key, value in zip(k[valid], values[valid]):
            key = tuple(key)
            if key in seen:
                np.testing.assert_array_equal(
                    value, seen[key], err_msg=f"{shape_name} duplicate {key}"
                )
                duplicate_count += 1
            else:
                seen[key] = value
    results.append(
        dict(
            shape=shape_name,
            candidates=len(pairs) * 3,
            duplicate_comparisons=duplicate_count,
            max_oracle_difference=worst,
        )
    )
    print(json.dumps(results[-1]), flush=True)
