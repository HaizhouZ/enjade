# ruff: noqa: E402, E741
"""Direct producer and retained-feature geometry agreement, before deduplication."""

import json
import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute

from vertex_lab.common import runtime as rt

sys.path.append("tests/body")
from check_rigid import box

import cuda.bindings.driver as cuda
from vertex_lab.common.fields import Field
from vertex_lab.common.views import leading_slice
from vertex_lab.contact.views import ContactGeometryData, _feature_ids, _primitive_distance
from vertex_lab.contact.contact_area import _mesh_geometry, _physical_mesh_geometry
from vertex_lab.contact.geometry import primitive_ids
from vertex_lab.model.scene import cloth
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def program():
    @cute.kernel
    def main(
        analytic: cutlass.Constexpr,
        I: cute.Tensor,
        F: cute.Tensor,
        Q: cute.Tensor,
        Pose: cute.Tensor,
        Pairs: cute.Tensor,
        Keys: cute.Tensor,
        Output: cute.Tensor,
    ):
        i = leading_slice(I, 0)
        q = leading_slice(Q, 0)
        block = cute.arch.block_idx()[0]
        row = block * 128 + cute.arch.thread_idx()[0]
        if row < cute.size(Pairs, mode=[0]):
            ids = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32)
            weights = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
            normal = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            dist = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
            points = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
            status = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
            key = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
            a, b = Pairs[row, 1], Pairs[row, 2]
            if cutlass.const_expr(analytic):
                primitive_ids(i, a, b, ids)
                _primitive_distance(
                    0,
                    a,
                    b,
                    ContactGeometryData(
                        ids, weights, normal, points, dist, status, key
                    ), source_integers=I, source_scalars=F, source_positions=Q, source_pose=Pose,
                )
            else:
                source = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32)
                x = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
                if Pairs[row, 0] == 0:
                    source[0] = a
                    for h in cutlass.range_constexpr(3):
                        source[h + 1] = i[i[Field.surface_tri_indices] + 3 * b + h]
                else:
                    for side in cutlass.range_constexpr(2):
                        edge = a if side == 0 else b
                        u = i[i[Field.surface_edge_indices] + 4 * edge + 2]
                        v = i[i[Field.surface_edge_indices] + 4 * edge + 3]
                        source[2 * side], source[2 * side + 1] = (
                            min(u, v),
                            max(u, v),
                        )
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        x[h, k] = q[source[h], k]
                _physical_mesh_geometry(
                    0,
                    Pairs[row, 0],
                    a,
                    b,
                    x,
                    source,
                    key,
                    ids,
                    weights,
                    normal,
                    dist, arg_integration_integers=I, arg_integration_positions=Q,
                )
                status[0] = (1 if dist[0] > 1e-9 else 2)
            Keys[row, 0], Keys[row, 1] = key[0], key[1]
            for mode in cutlass.range_constexpr(2):
                if mode == 1:
                    if cutlass.const_expr(analytic):
                        _feature_ids(0, key[0], key[1], ids, analytic=True, source_integers=I)
                        shape = i[i[Field.contact_features] + 2]
                        _primitive_distance(
                            0,
                            key[0] - shape,
                            (key[1] - shape if key[1] >= shape else -1),
                            ContactGeometryData(
                                None, weights, normal, points, dist, status, None
                            ),
                            feature=ids, source_integers=I, source_scalars=F, source_positions=Q, source_pose=Pose,
                        )
                    else:
                        _mesh_geometry(0, key, ids, weights, normal, dist, arg_integration_integers=I, arg_integration_positions=Q)
                for h in cutlass.range_constexpr(4):
                    Output[row, mode, h] = weights[h]
                for k in cutlass.range_constexpr(3):
                    Output[row, mode, 4 + k] = normal[k]
                Output[row, mode, 7] = dist[0]
                Output[row, mode, 8] = cutlass.Float32(status[0])
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        Output[row, mode, 10 + 3 * h + k] = (
                            points[h, k] if cutlass.const_expr(analytic) else 0.0
                        )

    @cute.jit
    def launch(analytic: cutlass.Constexpr, I: cute.Tensor, F: cute.Tensor, Q: cute.Tensor, Pose: cute.Tensor,
               Pairs: cute.Tensor, Keys: cute.Tensor, Output: cute.Tensor, stream: cuda.CUstream):
        main(analytic, I, F, Q, Pose, Pairs, Keys, Output).launch(
            grid=[cute.ceil_div(cute.size(Pairs, mode=[0]), 128), 1, 1],
            block=[128, 1, 1], stream=stream)
    return launch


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
    s = Simulation([m], sweeps=1, cache_capacity=4096,
                   solver_options=SolverSettings(inner=5, residual_forwarding=True))
    w = s.worlds[0]
    batch = s.runtime_batches[0]
    I = w.integers.view(1, -1)
    F = w.scalars.view(1, -1)
    Q = w.position_data.view(1, -1, 3)
    iv = I.numpy()[0]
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
    pairs = rt.tensor(pairs, device="cuda", dtype=rt.int32)
    keys = rt.empty((len(pairs), 2), device="cuda", dtype=rt.int32)
    out = rt.zeros((len(pairs), 2, 22), device="cuda")
    fn = None
    duplicate_count = 0
    worst = 0.0
    for move in ((0, 0, 0), (0.006, 0.01, 0.002), (-0.018, -0.02, 0)):
        pose = w.body_pose.clone().view((1,) + w.body_pose.shape)
        pose[0, 0, :3] = pose.numpy()[0, 0, :3] + np.asarray(move, np.float32)
        fields = (I, F, Q, pose, pairs, keys, out)
        descriptors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
        stream = cuda.CUstream(rt.current_stream().cuda_stream)
        if fn is None:
            fn = cute.compile(program(), shape_name != "mesh", *descriptors, stream)
        fn(*descriptors, stream)
        k = keys.numpy()
        g = out.numpy()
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
