"""Recover contact forces from the completed, frozen primal linear system."""

from functools import partialmethod
import tilelang.language.common as T
from vertex_lab.aot.declarations import variants, export_methods
from vertex_lab.common.fields import Field
from vertex_lab.common.math import dot, sym_index
from vertex_lab.common.views import local_arrays
from vertex_lab.contact.response import projected_force, project_recovered_force, normal_complementarity
from vertex_lab.contact.geometry import transform_point
from vertex_lab.contact.data import ContactHistoryData
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.solver.data import IntegrationData, AssemblyData
from vertex_lab.model.rigid_data import RigidBodyStateData

W, N, NI, NF, C, P, B, S = T.dynamic("worlds n ni nf cap planes bodies nodes")
CONFIGS = ((0, False), (6, False), (6, True), (12, False), (12, True))


class ContactRecoveryAlgo:
    def _native(self, dofs, analytic):
        self._aot_prune_unused = True
        self.integration = IntegrationData.native(
            W, N, NF, ni=NI, scalars=True, status=True
        )
        self.integration.trial = T.Tensor((W, N, 3), "float32")
        self.assembly = AssemblyData(displacement=T.Tensor((S, 3, W), "float32"))
        self.history = ContactHistoryData.allocate(
            W, C, 32 if analytic else 16, finish=True
        )
        self.inputs = T.Tensor((W, C, 20), "float32")
        self.compliance = T.Tensor((W, C), "float32")
        self.plane = PlaneStateData.native(W, N, P, analytic)
        self.body = RigidBodyStateData.native_pose(
            W, B, 12 if dofs == 12 else 7, trial=True, prior=True
        )
        self.body.mode = T.Tensor((B,), "int32")
        self.body.points = T.Tensor((T.dynamic("proxies"), 3, W), "float32")
        self.body.basis = T.Tensor((W, B, 12, 12), "float32")
        self.area_weight = T.Tensor(
            (T.dynamic("area_worlds"), T.dynamic("area_capacity")), "float32"
        )

    @partialmethod
    @T.macro
    def point_step(self, w, v, point, material, dofs, out):
        soft = self.integration.integers[w, Field.soft_vertex_count] if dofs else N
        for k in T.unroll(3):
            out[k] = 0.0
            if v < soft:
                out[k] = self.assembly.displacement[v, k, w]
            elif dofs:
                body = self.integration.integers[
                    w, self.integration.integers[w, Field.vertex_body] + v
                ]
                if self.body.mode[body] == 0:
                    if dofs == 12:
                        for j in T.unroll(12):
                            coefficient = T.alloc_var(
                                "float32", init=self.body.basis[w, body, k, j]
                            )
                            for axis in T.unroll(3):
                                coefficient += (
                                    self.body.basis[w, body, 3 + 3 * axis + k, j]
                                    * material[axis]
                                )
                            out[k] += (
                                coefficient
                                * self.assembly.displacement[
                                    soft + 4 * body + j // 3, j % 3, w
                                ]
                            )
                    else:
                        a, b = (k + 1) % 3, (k + 2) % 3
                        out[k] = (
                            self.assembly.displacement[soft + 2 * body, k, w]
                            + self.assembly.displacement[soft + 2 * body + 1, a, w]
                            * (point[b] - self.body.trial[w, body, b])
                            - self.assembly.displacement[soft + 2 * body + 1, b, w]
                            * (point[a] - self.body.trial[w, body, a])
                        )

    @variants(*CONFIGS, state=_native, bind=True, selected=True)
    def mesh(self, dofs, analytic):
        jobs = T.min(T.ceildiv(C, 128), T.max(8, 128 // W))
        with T.Kernel(jobs, W, threads=128) as (block, w):
            for chunk in T.serial(
                T.ceildiv(T.min(self.integration.status[w, 1], C), jobs * 128)
            ):
                for lane in T.Parallel(128):
                    row = (chunk * jobs + block) * 128 + lane
                    if row < T.min(self.integration.status[w, 1], C):
                        slot = self.history.rows[w, row]
                        if slot >= 0:
                            delta, force, normal, point, material, step = local_arrays(
                                6
                            )
                            soft = (
                                self.integration.integers[w, Field.soft_vertex_count]
                                if dofs
                                else N
                            )
                            for k in T.unroll(3):
                                delta[k] = 0.0
                                normal[k] = self.history.state[w, slot, 4 + k]
                            depth = T.alloc_var("float32", init=self.history.data[w, 15, slot])
                            for corner in T.unroll(4):
                                v = T.reinterpret(self.inputs[w, slot, corner], "int32")
                                if v >= 0:
                                    for k in T.unroll(3):
                                        point[k] = self.integration.trial[w, v, k]
                                        material[k] = 0.0
                                    if dofs:
                                        if v >= soft:
                                            for k in T.unroll(3):
                                                material[k] = self.body.points[
                                                    v - soft, k, w
                                                ]
                                        if analytic:
                                            owner = (
                                                T.int32(
                                                    self.history.data[
                                                        w, 16 + corner, slot
                                                    ]
                                                )
                                                - 1
                                            )
                                            if owner >= 0:
                                                for k in T.unroll(3):
                                                    material[k] = self.history.data[
                                                        w, 20 + 3 * corner + k, slot
                                                    ]
                                                transform_point(
                                                    self.body.trial,
                                                    w,
                                                    owner,
                                                    material,
                                                    point,
                                                    dofs == 12,
                                                )
                                    depth -= self.inputs[w, slot, 4 + corner] * dot(normal, point)
                                    self.point_step(w, v, point, material, dofs, step)
                                    for k in T.unroll(3):
                                        delta[k] += (
                                            self.inputs[w, slot, 4 + corner] * step[k]
                                        )
                            for k in T.unroll(3):
                                force[k] = self.inputs[w, slot, 8 + k]
                                for j in T.unroll(3):
                                    force[k] -= (
                                        self.inputs[w, slot, 11 + sym_index(k, j, 3)]
                                        * delta[j]
                                    )
                            project_recovered_force(
                                normal, self.history.data[w, 12, slot], force
                            )
                            for k in T.unroll(3):
                                value = T.alloc_var("float32")
                                value = force[k]
                                if (
                                    self.integration.integers[
                                        w, Field.contact_area_enabled
                                    ]
                                    != 0
                                ):
                                    value = value / T.max(
                                        self.area_weight[w, slot], 1e-30
                                    )
                                self.inputs[w, slot, 17 + k] = value

    @variants(*CONFIGS, state=_native, bind=True, selected=True)
    def planes(self, dofs, analytic):
        with T.Kernel(T.ceildiv(N, 128), W, threads=128) as (block, w):
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v < N:
                    soft = (
                        self.integration.integers[w, Field.soft_vertex_count]
                        if dofs
                        else N
                    )
                    for p in T.serial(P):
                        if self.plane.active[p, v, w] != 0:
                            (
                                normal,
                                point,
                                previous,
                                material,
                                step,
                                lam,
                                slip,
                                force,
                            ) = local_arrays(8)
                            for k in T.unroll(3):
                                normal[k] = self.plane.table[w, p, k]
                                point[k] = self.integration.trial[w, v, k]
                                previous[k] = self.integration.scalars[
                                    w,
                                    self.integration.integers[w, Field.old_q]
                                    + 3 * v
                                    + k,
                                ]
                                material[k] = 0.0
                                lam[k] = self.plane.state[p, v, k, w]
                            if dofs:
                                if v >= soft:
                                    for k in T.unroll(3):
                                        material[k] = self.body.points[v - soft, k, w]
                                    if analytic:
                                        if self.plane.state[p, v, 7, w] > 0:
                                            body = self.integration.integers[
                                                w,
                                                self.integration.integers[
                                                    w, Field.vertex_body
                                                ]
                                                + v,
                                            ]
                                            for k in T.unroll(3):
                                                material[k] = self.plane.state[
                                                    p, v, 4 + k, w
                                                ]
                                            transform_point(
                                                self.body.trial,
                                                w,
                                                body,
                                                material,
                                                point,
                                                dofs == 12,
                                            )
                                            transform_point(
                                                self.body.prior,
                                                w,
                                                body,
                                                material,
                                                previous,
                                                dofs == 12,
                                            )
                            self.point_step(w, v, point, material, dofs, step)
                            for k in T.unroll(3):
                                slip[k] = point[k] - previous[k]
                            kn = self.plane.state[p, v, 3, w]
                            mu = self.plane.table[w, p, 8]
                            depth = (self.plane.table[w, p, 3] + self.integration.scalars[w, self.integration.integers[w, Field.collision_thickness] + v]) - dot(normal, point)
                            area = T.alloc_var("float32", init=1.0)
                            if self.integration.integers[w, Field.contact_area_enabled] != 0:
                                area = self.integration.scalars[w, self.integration.integers[w, Field.contact_area] + v]
                            st = T.alloc_local((2,), "float32")
                            hessian = T.alloc_local((3,3), "float32")
                            for j in T.unroll(2):
                                st[j] = area*self.plane.tangent_compliance[p,v,j,w]
                            fn, ns, tangent, response_k = projected_force(
                                normal,
                                slip,
                                lam,
                                depth,
                                self.plane.table[w, p, 10] * self.plane.depth[p, v, w],
                                kn,
                                mu,
                                force,
                                self.integration.integers[w, Field.contact_normal_form],
                                area * self.plane.compliance[p, v, w],
                                st, hessian,
                            )
                            active = fn > 0
                            eta = T.if_then_else(
                                active and ns < 0, self.plane.table[w, p, 9], 0.0
                            )
                            normal_k = T.if_then_else(self.integration.integers[w, Field.contact_normal_form] != 0 or active, response_k, 0.0) + eta
                            nd = dot(normal, step)
                            for k in T.unroll(3):
                                force[k] -= (
                                    eta * ns * normal[k]
                                    + eta * nd * normal[k]
                                )
                            for k in T.unroll(3):
                                for j in T.unroll(3):
                                    force[k] -= hessian[k,j]*step[j]
                            recovered_normal = project_recovered_force(normal, mu, force)
                            for k in T.unroll(3):
                                self.plane.recovered[p, v, k, w] = force[k]


globals().update(export_methods(ContactRecoveryAlgo))
