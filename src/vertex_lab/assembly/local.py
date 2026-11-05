# ruff: noqa: E741
"""Runtime assembly ownership, material/contact inputs and direct plane state."""

from __future__ import annotations

from functools import partialmethod

import tilelang.language.common as T
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.math import cross, dot, sym_index
from vertex_lab.common.views import local_arrays

from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.assembly.plan import (
    MaterialReferenceData,
)
from vertex_lab.common.fields import Field




class PlaneStoreAlgo:
    _aot_prune_unused = True


    def _plane_native(self):
        from tvm.tirx import Var
        from vertex_lab.solver.data import IntegrationData

        self.plane_input = T.Tensor((worlds, plane_count, 4), "float32")
        self.integration = IntegrationData(
            scalars=T.Tensor((worlds, nf), "float32"),
            settings=T.Tensor((worlds, 14), "float32"),
            status=T.Tensor((worlds, 3), "int32"),
        )
        self.data = PlaneStateData(
            previous_normals=T.Tensor((worlds, plane_count, 3), "float32"),
            table=T.Tensor((worlds, plane_count, 22), "float32"),
            counts=T.Tensor((worlds,), "int32"),
        )
        self.dt_offset = Var("dt_offset", "int32")

    @variants((), state=_plane_native, bind=True)
    def plane_table(self):
        with T.Kernel(worlds, threads=32) as world:
            if T.get_thread_binding() == 0:
                for p in T.serial(plane_count):
                    for k in T.unroll(3):
                        self.data.table[world, p, k] = self.plane_input[world, p, k]
                        self.data.table[world, p, 4 + k] = self.data.previous_normals[
                            world, p, k
                        ]
                    self.data.table[world, p, 3] = (
                        self.integration.settings[world, 9]
                        + self.plane_input[world, p, 3]
                    )
                    self.data.table[world, p, 7] = self.plane_input[world, p, 3]
                    self.data.table[world, p, 8] = self.integration.settings[
                        world, 11
                    ]
                    self.data.table[world, p, 9] = (
                        self.integration.settings[world, 12]
                        / self.integration.scalars[world, self.dt_offset]
                    )
                    for coefficient in T.unroll(4):
                        self.data.table[world, p, 10 + coefficient] = (
                            self.integration.settings[world, 4 + coefficient]
                        )
                    self.data.table[world, p, 14] = self.integration.settings[
                        world, 10
                    ]
                    self.data.table[world, p, 15] = self.integration.settings[
                        world, 13
                    ]
                    for a in T.unroll(3):
                        for b in T.unroll(3):
                            if b >= a:
                                self.data.table[world, p, 16 + sym_index(a, b, 3)] = (
                                    self.plane_input[world, p, a]
                                    * self.plane_input[world, p, b]
                                )
                    if p == 0:
                        self.data.counts[world] = 0

    @variants((), state=_plane_native, bind=True)
    def plane_count(self):
        with T.Kernel(1):
            for w in T.Parallel(worlds):
                self.integration.status[w, 1] += self.data.counts[w]




worlds, ni, nf = T.dynamic("worlds ni nf")
plane_count = T.dynamic("planes")
element_counts = T.dynamic("ne0 ne1")





class CompactLocalAlgo:


    def _prior_native(self):
        from vertex_lab.assembly.local_step import CompactLocalData
        from vertex_lab.solver.data import IntegrationData

        self.data = CompactLocalData()
        self.data.integration = IntegrationData.native(worlds, 0, nf, ni=ni, scalars=True)
        self.data.error = T.Tensor((1,), "int32")
        self.data.plan = MaterialReferenceData(
            scales=T.Tensor((16,), "float32"),
            edge_angles=T.Tensor((element_counts[1], worlds), "float32"),
        )
        self.data.prior0 = T.Tensor((element_counts[0], worlds, 4), "float32")
        self.data.prior1 = T.Tensor((element_counts[1], worlds, 2), "float32")

    @partialmethod
    @T.macro
    def prior_membrane_metric(owner, e, w, metric):
        I = owner.data.integration.integers
        F = owner.data.integration.scalars
        p0, p1 = local_arrays(2)
        a = I[w, I[w, Field.tri_indices] + 3 * e]
        b = I[w, I[w, Field.tri_indices] + 3 * e + 1]
        c = I[w, I[w, Field.tri_indices] + 3 * e + 2]
        for k in T.unroll(3):
            e0 = (
                F[w, I[w, Field.old_q] + 3 * b + k]
                - F[w, I[w, Field.old_q] + 3 * a + k]
            )
            e1 = (
                F[w, I[w, Field.old_q] + 3 * c + k]
                - F[w, I[w, Field.old_q] + 3 * a + k]
            )
            p0[k] = (
                e0 * F[w, I[w, Field.tri_poses] + 4 * e]
                + e1 * F[w, I[w, Field.tri_poses] + 4 * e + 2]
            )
            p1[k] = (
                e0 * F[w, I[w, Field.tri_poses] + 4 * e + 1]
                + e1 * F[w, I[w, Field.tri_poses] + 4 * e + 3]
            )
        metric[0] = dot(p0, p0)
        metric[1] = dot(p0, p1)
        metric[2] = dot(p1, p1)

    @partialmethod
    @T.macro
    def prior_bending_angle(owner, e, w, theta, valid):
        """Physical previous-state dihedral angle."""
        I = owner.data.integration.integers
        F = owner.data.integration.scalars
        x = T.alloc_local((4, 3), "float32")
        a, b, c, d, edge, n1, n2, eh, cr = local_arrays(9)
        valid[0] = 0
        theta[0] = 0.0
        for i in T.unroll(4):
            for j in T.unroll(3):
                v = I[w, I[w, Field.edge_indices] + 4 * e + i]
                x[i, j] = F[w, I[w, Field.old_q] + 3 * v + j]
        for k in T.unroll(3):
            a[k] = x[2, k] - x[0, k]
            b[k] = x[3, k] - x[0, k]
            c[k] = x[3, k] - x[1, k]
            d[k] = x[2, k] - x[1, k]
            edge[k] = x[3, k] - x[2, k]
        cross(a, b, n1)
        cross(c, d, n2)
        l1 = T.sqrt(dot(n1, n1))
        l2 = T.sqrt(dot(n2, n2))
        le = T.sqrt(dot(edge, edge))
        if (
            l1 >= 1e-6 * F[w, I[w, Field.length_scale]] * F[w, I[w, Field.length_scale]]
            and l2
            >= 1e-6 * F[w, I[w, Field.length_scale]] * F[w, I[w, Field.length_scale]]
            and le >= 1e-6 * F[w, I[w, Field.length_scale]]
        ):
            valid[0] = 1
            for k in T.unroll(3):
                n1[k] *= 1.0 / l1
                n2[k] *= 1.0 / l2
                eh[k] = edge[k] * (1.0 / le)
            cross(n1, n2, cr)
            sn = dot(cr, eh)
            cs = dot(n1, n2)
            theta[0] = T.atan2(sn, cs)

    def checked_float(self, value):
        encoded = T.float32(value)
        with T.If(T.Not(T.isfinite(encoded))):
            with T.Then():
                T.evaluate(T.atomic_max(self.data.error[0], 1))
        return encoded

    @variants((), state=_prior_native, bind=True)
    def prior(self):
        layout = T.make_tensor(
            self.data.integration.integers.access_ptr("rw"), (ni,), "int32"
        )
        total = T.max(*element_counts)
        with T.Kernel(T.ceildiv(total, 128), worlds, threads=128) as (bx, w):
            for vv in T.Parallel(128):
                v = bx * 128 + vv
                if v < total:
                    I = T.make_tensor(
                        self.data.integration.integers.access_ptr("rw", offset=w * ni),
                        (ni,),
                        "int32",
                        strides=(1,),
                    )
                    if v < element_counts[0]:
                        metric = T.alloc_local((3,), "float32")
                        self.prior_membrane_metric(v, w, metric)
                        for j in T.unroll(3):
                            self.data.integration.scalars[
                                w, layout[Field.prior_tri_metric] + 3 * v + j
                            ] = metric[j]
                            (self.data.prior0)[v, w, j] = self.checked_float(
                                metric[j] - T.float32(j != 1)
                            )
                        (self.data.prior0)[v, w, 3] = T.float32(0)
                    if v < element_counts[1]:
                        theta = T.alloc_local((1,), "float32")
                        valid = T.alloc_local((1,), "int32")
                        theta[0] = 0.0
                        valid[0] = 0
                        if (
                            I[I[Field.edge_indices] + v * 4] >= 0
                            and I[I[Field.edge_indices] + v * 4 + 1] >= 0
                        ):
                            self.prior_bending_angle(v, w, theta, valid)
                        self.data.integration.scalars[
                            w, layout[Field.prior_edge_angle] + v * 2
                        ] = theta[0]
                        self.data.integration.scalars[
                            w, layout[Field.prior_edge_angle] + v * 2 + 1
                        ] = T.float32(valid[0])
                        (self.data.prior1)[v, w, 0] = self.checked_float(
                            theta[0]
                            - self.data.plan.edge_angles[v, w] * self.data.plan.scales[3],
                        )
                        (self.data.prior1)[v, w, 1] = T.reinterpret(
                            T.uint32(valid[0]), "float32"
                        )


globals().update(export_methods(PlaneStoreAlgo, CompactLocalAlgo))
