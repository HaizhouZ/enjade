"""Compile-time mesh preparation kernels."""
from __future__ import annotations

import tilelang.language as T
from tvm.tirx import Var
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.math import cofactor
from vertex_lab.common.views import local_arrays
from vertex_lab.model.mesh import MeshGeometryAlgo as MeshGeometryRuntime

vertices, triangles, edges, tets, n = T.dynamic("vertices triangles edges tets n")

class SurfaceTopologyAlgo:
    _aot_prune_unused = True

    def _configure(self):
        vertices, triangles, edges, output_vertices, output_triangles = T.dynamic(
            "surface_vertex_count surface_triangle_count surface_edge_count "
            "surface_output_vertex_count surface_output_triangle_count"
        )
        self.positions = T.Tensor((vertices, 3), "float32")
        self.triangles = T.Tensor((triangles, 3), "int32")
        self.keys = T.Tensor((3 * triangles, 2), "uint32")
        self.representatives = T.Tensor((edges,), "int32")
        self.inverse = T.Tensor((3 * triangles,), "int32")
        self.metadata = T.Tensor((4,), "int32")
        self.output_positions = T.Tensor((output_vertices, 3), "float32")
        self.output_triangles = T.Tensor((output_triangles, 3), "int32")
        self.spacing = Var("spacing", "float32")

    @variants((), bind=True)
    def surface_keys(self):
        with T.Kernel(
            T.ceildiv(3 * self.triangles.shape[0], 128), threads=128
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if index < 3 * self.triangles.shape[0]:
                triangle, corner = index // 3, index % 3
                a = self.triangles[triangle, corner]
                b = self.triangles[triangle, (corner + 1) % 3]
                self.keys[index, 0] = T.uint32(T.min(a, b))
                self.keys[index, 1] = T.uint32(T.max(a, b))

    @variants((), bind=True)
    def surface_inspect(self):
        with T.Kernel(
            T.ceildiv(
                T.max(self.representatives.shape[0], self.positions.shape[0]), 128
            ),
            threads=128,
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.positions.shape[0]:
                for k in T.unroll(3):
                    value = self.positions[index, k]
                    if (
                        not T.isfinite(value)
                        or value < 0.5 * self.spacing
                        or value > (self.metadata[3] - 1.5) * self.spacing
                    ):
                        T.atomic_or(self.metadata[2], 4)
            if index < self.metadata[0]:
                representative = self.representatives[index]
                a, b = (
                    T.int32(self.keys[representative, 0]),
                    T.int32(self.keys[representative, 1]),
                )
                if (
                    a < 0
                    or b < 0
                    or a >= self.positions.shape[0]
                    or b >= self.positions.shape[0]
                    or a == b
                ):
                    T.atomic_or(self.metadata[2], 2)
                else:
                    distance = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        difference = self.positions[a, k] - self.positions[b, k]
                        distance += difference * difference
                    if T.isfinite(distance):
                        if distance > self.spacing * self.spacing * (1 + 2e-6):
                            T.atomic_or(self.metadata[1], 1)
                    else:
                        T.atomic_or(self.metadata[2], 4)

    @variants((), bind=True)
    def surface_split(self):
        with T.Kernel(
            T.ceildiv(
                T.max(self.output_positions.shape[0], self.output_triangles.shape[0]),
                128,
            ),
            threads=128,
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.output_positions.shape[0]:
                if index < self.positions.shape[0]:
                    for k in T.unroll(3):
                        self.output_positions[index, k] = self.positions[index, k]
                else:
                    representative = self.representatives[
                        index - self.positions.shape[0]
                    ]
                    a, b = (
                        T.int32(self.keys[representative, 0]),
                        T.int32(self.keys[representative, 1]),
                    )
                    for k in T.unroll(3):
                        self.output_positions[index, k] = 0.5 * (
                            self.positions[a, k] + self.positions[b, k]
                        )
            if index < self.output_triangles.shape[0]:
                triangle, part = index // 4, index % 4
                a, b, c = (
                    self.triangles[triangle, 0],
                    self.triangles[triangle, 1],
                    self.triangles[triangle, 2],
                )
                ab = self.positions.shape[0] + self.inverse[3 * triangle]
                bc = self.positions.shape[0] + self.inverse[3 * triangle + 1]
                ca = self.positions.shape[0] + self.inverse[3 * triangle + 2]
                self.output_triangles[index, 0] = T.if_then_else(
                    part == 0, a, T.if_then_else(part == 2, ca, ab)
                )
                self.output_triangles[index, 1] = T.if_then_else(
                    part == 0, ab, T.if_then_else(part == 1, b, bc)
                )
                self.output_triangles[index, 2] = T.if_then_else(
                    part == 0,
                    ca,
                    T.if_then_else(part == 1, bc, T.if_then_else(part == 2, c, ca)),
                )


class MeshGeometryAlgo(MeshGeometryRuntime):
    def _configure(self):
        self.data.tri_indices = T.Tensor((triangles, 3), "int32")
        self.data.tet_indices = T.Tensor((tets, 4), "int32")
        self.data.tri_poses = T.Tensor((triangles, 2, 2), "float32")
        self.data.tri_areas = T.Tensor((triangles,), "float32")
        self.data.edge_indices = T.Tensor((edges, 4), "int32")
        self.data.edge_rest_angle = T.Tensor((edges,), "float32")
        self.data.edge_rest_length = T.Tensor((edges,), "float32")
        self.data.tet_poses = T.Tensor((tets, 3, 3), "float32")

    @variants((), bind=True)
    def mesh_reference(
        self,
        Q: T.Tensor((n, 3), "float32") = None,
        Error: T.Tensor((1,), "int32") = None,
    ):
        with T.Kernel(
            T.ceildiv(T.max(T.max(triangles, edges), tets), 128), threads=128
        ) as _block:
            for _lane in T.Parallel(128):
                index = _block * 128 + _lane
                if index < triangles:
                    u, v, cross = local_arrays(3, (3,), "float32")
                    square = T.alloc_var("float32", init=0)
                    product = T.alloc_var("float32", init=0)
                    cross_square = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        u[i] = T.float32(Q[self.data.tri_indices[index, 1], i]) - T.float32(
                            Q[self.data.tri_indices[index, 0], i]
                        )
                        v[i] = T.float32(Q[self.data.tri_indices[index, 2], i]) - T.float32(
                            Q[self.data.tri_indices[index, 0], i]
                        )
                        square += u[i] * u[i]
                        product += u[i] * v[i]
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        cross[i] = u[j] * v[k] - u[k] * v[j]
                        cross_square += cross[i] * cross[i]
                    length, area2 = T.sqrt(square), T.sqrt(cross_square)
                    if area2 < 1e-12:
                        T.atomic_or(Error[0], 4)
                    self.data.tri_poses[index, 0, 0] = T.float32(T.float32(1) / length)
                    self.data.tri_poses[index, 0, 1] = T.float32(-product / (length * area2))
                    self.data.tri_poses[index, 1, 0] = 0
                    self.data.tri_poses[index, 1, 1] = T.float32(length / area2)
                    self.data.tri_areas[index] = T.float32(area2 * T.float32(0.5))
                if index < edges:
                    ev, n1, n2 = local_arrays(3, (3,), "float32")
                    square = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        ev[i] = T.float32(
                            Q[self.data.edge_indices[index, 3], i]
                        ) - T.float32(Q[self.data.edge_indices[index, 2], i])
                        square += ev[i] * ev[i]
                    length = T.sqrt(square)
                    self.data.edge_rest_length[index] = T.float32(length)
                    self.data.edge_rest_angle[index] = 0
                    if (
                        self.data.edge_indices[index, 0] >= 0
                        and self.data.edge_indices[index, 1] >= 0
                    ):
                        vectors = T.alloc_local((4, 3), "float32")
                        for i in T.unroll(3):
                            for vector in T.unroll(4):
                                # The two oriented hinge triangles use (2,0),
                                # (3,0), (3,1), (2,1) in that order.
                                head = T.if_then_else(vector == 1 or vector == 2, 3, 2)
                                vectors[vector, i] = (
                                    Q[self.data.edge_indices[index, head], i]
                                    - Q[self.data.edge_indices[index, vector // 2], i]
                                )
                        square1 = T.alloc_var("float32", init=0)
                        square2 = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            n1[i] = T.float32(
                                T.float32(
                                    T.float32(vectors[0, j] * vectors[1, k])
                                    - T.float32(vectors[0, k] * vectors[1, j])
                                )
                            )
                            n2[i] = T.float32(
                                T.float32(
                                    T.float32(vectors[2, j] * vectors[3, k])
                                    - T.float32(vectors[2, k] * vectors[3, j])
                                )
                            )
                            square1 += n1[i] * n1[i]
                            square2 += n2[i] * n2[i]
                        for i in T.unroll(3):
                            n1[i] /= T.sqrt(square1)
                            n2[i] /= T.sqrt(square2)
                        sine = T.alloc_var("float32", init=0)
                        cosine = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            sine += (n1[j] * n2[k] - n1[k] * n2[j]) * (ev[i] / length)
                            cosine += n1[i] * n2[i]
                        self.data.edge_rest_angle[index] = T.float32(
                            T.atan2(
                                sine, T.min(T.float32(1), T.max(T.float32(-1), cosine))
                            )
                        )
                if index < tets:
                    dm, cof = local_arrays(2, (3, 3), "float32")
                    for i, j in T.grid(3, 3):
                        dm[i, j] = T.float32(
                            Q[self.data.tet_indices[index, j + 1], i]
                        ) - T.float32(Q[self.data.tet_indices[index, 0], i])
                    for i, j in T.grid(3, 3):
                        cof[i, j] = cofactor(dm, i, j)
                    det = (
                        dm[0, 0] * cof[0, 0]
                        + dm[0, 1] * cof[0, 1]
                        + dm[0, 2] * cof[0, 2]
                    )
                    if det <= 1e-12:
                        T.atomic_or(Error[0], 8)
                    for i, j in T.grid(3, 3):
                        self.data.tet_poses[index, i, j] = T.float32(cof[j, i] / det)


globals().update(export_methods(SurfaceTopologyAlgo, MeshGeometryAlgo))
