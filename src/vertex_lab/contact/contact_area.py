# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""ContactAlgo ownership, identity, geometry, slots and response publication."""
from __future__ import annotations


from typing import TYPE_CHECKING
import tilelang.language.common as T
from tvm.tirx import Var
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.data import ContactHistoryData
from functools import partialmethod
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.contact.geometry import pair_geometry, transform_point
from vertex_lab.contact.views import (
    PrimitiveGeometryAlgo,
    ContactGeometryData,
    ContactPairData,
    packet4,
)
from vertex_lab.common.math import dot, sym_index
from vertex_lab.contact.response import projected_force, warmstart_force, contact_frame
from vertex_lab.model.body_math import quaternion_matrix, relative_position

if TYPE_CHECKING:
    from tvm.tirx import Buffer
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.solver.data import IntegrationData, AssemblyData
    from vertex_lab.model.body import RigidBodyStateData
    from vertex_lab.contact.data import SearchData


class ContactAlgo(PrimitiveGeometryAlgo):
    _contact_geometry = True
    _worlds, _n, _ni, _nf, _cap = T.dynamic("worlds n ni nf cap")
    _aot_prune_unused: bool
    _cache_cap = T.dynamic("cache_cap")
    _contact_fields, _geometry_fields = T.dynamic("contact_fields geometry_fields")
    _shape_pose_worlds_0, _shape_pose_bodies_0, _shape_pose_fields_0 = T.dynamic(
        "pose_worlds pose_bodies pose_fields"
    )
    integration: IntegrationData
    search_pages: SearchData
    body: RigidBodyStateData
    assembly_data: AssemblyData
    degrees: gpu.Tensor | Buffer
    cursor: gpu.Tensor | Buffer
    history: ContactHistoryData
    plane_data: PlaneStateData
    plane_count: int
    local_n: int
    local_capacity: int
    compliance: gpu.Tensor | Buffer
    tangent_compliance: gpu.Tensor | Buffer
    inputs: gpu.Tensor | Buffer
    response: gpu.Tensor | Buffer
    trial_pose: gpu.Tensor | Buffer
    jobs: int
    birth_jobs: int
    jobs_limit: int
    history_jobs: int
    publish_jobs: int
    first: int
    area_weight: gpu.Tensor | Buffer
    area_jobs: int

    _aot_variant_state = True

    def __init__(self, worlds=None, *, analytic=None, dofs=0):
        from vertex_lab.contact.data import SearchData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.solver.data import IntegrationData, AssemblyData

        self._aot_prune_unused = True
        self._cap = T.dynamic("cap")
        self.area_jobs = Var("jobs", "int32")
        self.first = Var("first", "int32")
        self.publish_jobs = Var("publish_jobs", "int32")
        if analytic is None:
            self.jobs = Var("jobs", "int32")
        self.jobs_limit = Var("jobs_limit", "int32")
        self.birth_jobs = Var("birth_jobs", "int32")
        self.history_jobs = Var("history_jobs", "int32")
        self.integration = IntegrationData.native(
            self._worlds,
            self._n,
            self._nf,
            ni=self._ni,
            positions=True,
            scalars=True,
            status=True,
            anchor=True,
        )
        self.integration.trial = T.Tensor((self._worlds, self._n, 3), "float32")
        self.integration.settings = T.Tensor((self._worlds, 14), "float32")
        self.degrees = T.Tensor((self._worlds, self._n + 1), "int32")
        self.cursor = T.Tensor((self._worlds, self._n), "int32")
        self.history = ContactHistoryData.allocate(
            self._worlds,
            self._cap,
            self._contact_fields,
            finish=True,
            keys=True,
            outputs=self._geometry_fields,
            publication=True,
            birth=True,
        )
        self.history.numeric_counts = T.Tensor((self._worlds, self._n + 1), "int32")
        self.search_pages = SearchData()
        self.search_pages.Queue = T.Tensor(
            (self._worlds, self._cache_cap, 2), "int32"
        )
        self.search_pages.Sizes = T.Tensor((self._worlds, 2), "int32")
        self.assembly_data = AssemblyData(
            contact_ends=T.Tensor((self._worlds, self._n), "int32"),
            contact_sources=T.Tensor((self._worlds, 8 * self._cap), "int32"),
        )
        prior = (prior_worlds, prior_bodies, prior_fields)
        self.body = RigidBodyStateData.native(
            anchor=prior, prior=prior if analytic else None
        )
        self.response = T.Tensor((self._worlds, 5, self._cap), "float32")
        self.inputs = T.Tensor((self._worlds, self._cap, 20), "float32")
        self.compliance = T.Tensor((self._worlds, self._cap), "float32")
        self.tangent_compliance = T.Tensor((self._worlds, self._cap, 2), "float32")
        self.trial_pose = T.Tensor(
            (pose_worlds, pose_bodies, pose_fields), "float32"
        )
        self.area_weight = T.Tensor((self._worlds, self._cap), "float32")
        if analytic is not None:
            self.jobs = Var("jobs", "int32")


    @partialmethod
    @T.macro
    def normal_compliance(self, world, ids, weights, normal, points, material, dofs):
        """Merge equal solve-DOF columns before reducing J diag(B)^-1 J^T."""
        soft = (
            self.integration.integers[world, Field.soft_vertex_count]
            if dofs else self.integration.trial.shape[1]
        )
        bases = T.alloc_local((4,), "int32")
        jac = T.alloc_local((4, max(3, dofs)), "float32")
        widths = T.alloc_local((4,), "int32")
        for c in T.unroll(4):
            bases[c] = -1
            widths[c] = 3
            for j in T.unroll(max(3, dofs)):
                jac[c, j] = 0.0
            if ids[c] >= 0:
                if ids[c] < soft:
                    bases[c] = 3 * ids[c]
                    for j in T.unroll(3):
                        jac[c, j] = weights[c] * normal[j]
                elif dofs:
                    body = self.integration.integers[
                        world, self.integration.integers[world, Field.vertex_body] + ids[c]
                    ]
                    bases[c] = 3 * soft + dofs * body
                    widths[c] = dofs
                    if dofs == 6:
                        for j in T.unroll(3):
                            a, b = (j + 1) % 3, (j + 2) % 3
                            jac[c, j] = weights[c] * normal[j]
                            jac[c, 3 + j] = weights[c] * (
                                (points[c, a] - self.body.trial[world, body, a]) * normal[b]
                                - (points[c, b] - self.body.trial[world, body, b]) * normal[a]
                            )
                    else:
                        for j in T.unroll(12):
                            coefficient = T.alloc_var("float32", init=0.0)
                            for k in T.unroll(3):
                                value = T.alloc_var("float32", init=self.body.basis[world, body, k, j])
                                for axis in T.unroll(3):
                                    value += material[c, axis] * self.body.basis[world, body, 3 + 3 * axis + k, j]
                                coefficient += normal[k] * value
                            jac[c, j] = weights[c] * coefficient
        compliance = T.alloc_var("float32", init=0.0)
        for c in T.unroll(4):
            unique = T.alloc_var("bool", init=bases[c] >= 0)
            for prior in T.unroll(c):
                if bases[prior] == bases[c]:
                    unique = False
            if unique:
                for j in T.unroll(max(3, dofs)):
                    if j < widths[c]:
                        coefficient = T.alloc_var("float32", init=0.0)
                        for other in T.unroll(4):
                            if bases[other] == bases[c]:
                                coefficient += jac[other, j]
                        diagonal = self.assembly_data.bulk_diagonal[world, bases[c] + j]
                        if diagonal > 0:
                            compliance += coefficient * coefficient / diagonal
        return compliance

    def _response_native(self, dofs, analytic):
        self.__init__(analytic=analytic)
        bodies, nodes, proxies = T.dynamic("bodies solve_nodes proxies")
        self.assembly_data.bulk_diagonal = T.Tensor((self._worlds, 3 * nodes), "float32")
        self.assembly_data.diagnostic = T.Tensor((self._worlds, 3), "int32")
        self.area_weight = T.Tensor((T.dynamic("area_worlds"), T.dynamic("area_capacity")), "float32")
        self.body.trial = T.Tensor((self._worlds, bodies, 12 if dofs == 12 else 7), "float32")
        self.body.points = T.Tensor((proxies, 3, self._worlds), "float32")
        self.body.basis = T.Tensor((self._worlds, bodies, 12, 12), "float32")

    def _plane_response_native(self, dofs, analytic):
        from vertex_lab.assembly.data import PlaneStateData
        self._response_native(dofs, analytic)
        self.plane_data = PlaneStateData.native(self._worlds, self._n, T.dynamic("planes"), analytic)

    @variants((0, False), (6, False), (6, True), (12, False), (12, True),
              state=_plane_response_native, bind=True, selected=True)
    def evaluate_planes(self, dofs, analytic):
        with T.Kernel(T.ceildiv(self._n, 128), self._worlds, threads=128) as (block, world):
            v = block * 128 + T.get_thread_binding()
            if v < self._n:
                soft = self.integration.integers[world, Field.soft_vertex_count] if dofs else self._n
                for p in T.serial(self.plane_data.table.shape[1]):
                    self.plane_data.compliance[p, v, world] = 0.0
                    for j in T.unroll(2):
                        self.plane_data.tangent_compliance[p,v,j,world] = 0.0
                    if self.plane_data.active[p, v, world] != 0:
                        ids = T.alloc_local((4,), "int32")
                        weights = T.alloc_local((4,), "float32")
                        normal = T.alloc_local((3,), "float32")
                        points = T.alloc_local((4, 3), "float32")
                        material = T.alloc_local((4, 3), "float32")
                        point, local = local_arrays(2)
                        for c in T.unroll(4):
                            ids[c] = v if c == 0 else -1
                            weights[c] = T.float32(c == 0)
                            for k in T.unroll(3):
                                points[c, k], material[c, k] = 0.0, 0.0
                        for k in T.unroll(3):
                            normal[k] = self.plane_data.table[world, p, k]
                            point[k] = self.integration.trial[world, v, k]
                            local[k] = 0.0
                        if dofs:
                            if v >= soft:
                                if dofs == 12:
                                    for k in T.unroll(3):
                                        local[k] = self.body.points[v - soft, k, world]
                                if analytic:
                                    if self.plane_data.state[p, v, 7, world] > 0:
                                        body = self.integration.integers[world, self.integration.integers[world, Field.vertex_body] + v]
                                        for k in T.unroll(3):
                                            local[k] = self.plane_data.state[p, v, 4 + k, world]
                                        transform_point(self.body.trial, world, body, local, point, dofs == 12)
                        for k in T.unroll(3):
                            points[0, k], material[0, k] = point[k], local[k]
                        compliance = self.normal_compliance(world, ids, weights, normal, points, material, dofs)
                        if T.isfinite(compliance) and compliance >= 0:
                            self.plane_data.compliance[p, v, world] = compliance
                            basis = T.alloc_local((3,3), "float32")
                            axis = T.alloc_local((3,), "float32")
                            contact_frame(normal, basis)
                            for j in T.unroll(2):
                                for k in T.unroll(3):
                                    axis[k] = basis[j+1,k]
                                st = self.normal_compliance(world, ids, weights, axis, points, material, dofs)
                                self.plane_data.tangent_compliance[p,v,j,world] = st
                                if not T.isfinite(st) or st < 0:
                                    T.atomic_or(self.assembly_data.diagnostic[world,0],2)
                        else:
                            T.atomic_or(self.assembly_data.diagnostic[world, 0], 2)

    @variants((0, False), (6, False), (6, True), (12, False), (12, True),
              state=_response_native, bind=True, selected=True)
    def evaluate_mesh(self, dofs, analytic):
        jobs = T.min(T.ceildiv(self._cap, 128), T.max(1, 128 // self._worlds))
        with T.Kernel(jobs, self._worlds, threads=128) as (block, world):
            soft = self.integration.integers[world, Field.soft_vertex_count] if dofs else self._n
            for chunk in T.serial(T.ceildiv(T.min(self.integration.status[world, 1], self._cap), jobs * 128)):
                for lane in T.Parallel(128):
                    row = (chunk * jobs + block) * 128 + lane
                    if row < T.min(self.integration.status[world, 1], self._cap):
                        slot = self.history.rows[world, row]
                        if slot >= 0:
                            ids = T.alloc_local((4,), "int32")
                            weights = T.alloc_local((4,), "float32")
                            points = T.alloc_local((4, 3), "float32")
                            material = T.alloc_local((4, 3), "float32")
                            data = T.alloc_local((16,), "float32")
                            state = T.alloc_local((4,), "float32")
                            x, normal = local_arrays(2)
                            response = T.alloc_local((9,), "float32")
                            for k in T.unroll(3):
                                x[k] = 0.0
                                normal[k] = self.history.state[world, slot, 4 + k]
                            for c in T.unroll(4):
                                ids[c] = self.history.ids[world, c, slot]
                                weights[c] = self.history.weights[world, c, slot]
                                point, local = local_arrays(2)
                                for k in T.unroll(3):
                                    point[k], local[k] = 0.0, 0.0
                                if ids[c] >= 0:
                                    for k in T.unroll(3):
                                        point[k] = self.integration.trial[world, ids[c], k]
                                    if dofs == 12:
                                        if ids[c] >= soft:
                                            for k in T.unroll(3):
                                                local[k] = self.body.points[ids[c] - soft, k, world]
                                    if analytic:
                                        owner = T.int32(self.history.data[world, 16 + c, slot]) - 1
                                        if owner >= 0:
                                            for k in T.unroll(3):
                                                local[k] = self.history.data[world, 20 + 3 * c + k, slot]
                                            transform_point(self.body.trial, world, owner, local, point, dofs == 12)
                                    for k in T.unroll(3):
                                        x[k] += weights[c] * point[k]
                                for k in T.unroll(3):
                                    points[c, k], material[c, k] = point[k], local[k]
                            for k in T.unroll(16):
                                data[k] = self.history.data[world, k, slot]
                            for k in T.unroll(3):
                                data[3 + k] = normal[k]
                            for k in T.unroll(4):
                                state[k] = self.history.state[world, slot, k]
                            area = T.alloc_var("float32", init=1.0)
                            if self.integration.integers[world, Field.contact_area_enabled] != 0:
                                area = self.area_weight[world, slot]
                            compliance = self.normal_compliance(world, ids, weights, normal, points, material, dofs)
                            self.compliance[world, slot] = area * compliance
                            for k in T.unroll(9):
                                response[k] = 0.0
                            if compliance > 0 and area > 0 and T.isfinite(compliance):
                                basis = T.alloc_local((3,3), "float32")
                                axis = T.alloc_local((3,), "float32")
                                st = T.alloc_local((2,), "float32")
                                contact_frame(normal, basis)
                                for j in T.unroll(2):
                                    for k in T.unroll(3):
                                        axis[k] = basis[j+1,k]
                                    st[j] = area*self.normal_compliance(world, ids, weights, axis, points, material, dofs)
                                    self.tangent_compliance[world,slot,j] = st[j]
                                    if not T.isfinite(st[j]) or st[j] < 0:
                                        T.atomic_or(self.assembly_data.diagnostic[world,0],2)
                                self.evaluate_response_values(
                                    x, data, state, self.history.state[world, slot, 7], response,
                                    self.integration.integers[world, Field.contact_normal_form], area * compliance, st,
                                )
                                for k in T.unroll(9):
                                    response[k] *= area
                            elif not T.isfinite(compliance) or compliance < 0:
                                T.atomic_or(self.assembly_data.diagnostic[world, 0], 2)
                            self.publish_contact_inputs(response, world, slot, soft)

    @partialmethod
    @T.macro
    def key_hash(self, a, b):
        size = self.history.response_geometry.shape[1]
        value = T.alloc_var(
            "uint32",
            init=T.uint32(a) * T.uint32(73856093) ^ T.uint32(b) * T.uint32(19349663),
        )
        value = value ^ (value >> 16)
        value *= T.uint32(2246822507)
        value = value ^ (value >> 13)
        return T.int32(value % T.uint32(size))

    @partialmethod
    @T.macro
    def stage_response(self, pair, key, distance, w, known_slot=None, support_given=None):
        # Birth/step entry require physical-radius admission. Once admitted,
        # retain the row for this timestep; complementarity owns unloading.
        radius = T.alloc_var("float32", init=self.integration.settings[w, 0])
        for corner in T.unroll(4):
            if pair.ids[corner] >= 0:
                radius += T.abs(pair.weights[corner]) * self.integration.scalars[
                    w, self.integration.integers[w, Field.collision_thickness] + pair.ids[corner]]
        admitted = distance <= radius
        if known_slot is not None:
            admitted = admitted or self.first == 0
        if admitted:
            self.stage_active_response(pair, key, distance, w, known_slot, support_given)

    @partialmethod
    @T.macro
    def stage_active_response(
        self, pair, key, distance, w, known_slot=None, support_given=None
    ):
        from vertex_lab.aot.backend import atomic_cas
        from vertex_lab.common.views import leading_slice

        Heads, Geometry = self.history.response_heads, self.history.response_geometry
        Count = leading_slice(self.integration.status, w)
        support = T.alloc_local((2,), "int32")
        if support_given is None:
            self.geometry_support(w, pair.kind, pair.left, pair.right, support)
        else:
            support[0], support[1] = support_given[0], support_given[1]
        cap = Geometry.shape[1]
        table = view(Heads, (2 * cap + 1,), offset=w * Heads.shape[1], dtype="uint64")
        empty = T.reinterpret(T.int64(-1), "uint64")
        token = T.uint64(T.uint32(key[0])) | (T.uint64(T.uint32(key[1])) << 32)
        index = T.alloc_var("int32", init=self.key_hash(key[0], key[1]))
        found = T.alloc_var("bool", init=False)
        inserted = T.alloc_var("bool", init=False)
        attempts = T.alloc_var("int32", init=0)
        while not found and attempts < cap:
            prior = atomic_cas(table[index], empty, token)
            if prior == empty or prior == token:
                found = True
                inserted = prior == empty
            else:
                index = (index + 1) % cap
                attempts += 1
        if not found:
            T.atomic_or(Count[2], 1)
        else:
            if known_slot is not None:
                own = known_slot
                current = T.alloc_var(
                    "int32",
                    init=atomic_cas(Heads[w, 2 * cap + index], -1, own),
                )
                done = T.alloc_var("bool", init=current == -1 or current == own)
                while not done:
                    old_same = (
                        self.history.keys[w, 0, current] == key[0]
                        and self.history.keys[w, 1, current] == key[1]
                    )
                    own_same = (
                        self.history.keys[w, 0, own] == key[0]
                        and self.history.keys[w, 1, own] == key[1]
                    )
                    oa, ob = (
                        T.reinterpret(self.history.data[w, 3, current], "int32"),
                        T.reinterpret(self.history.data[w, 4, current], "int32"),
                    )
                    ka, kb = (
                        self.history.keys[w, 0, current],
                        self.history.keys[w, 1, current],
                    )
                    sa, sb = support[0], support[1]
                    before = sa < oa or (
                        sa == oa
                        and (
                            sb < ob
                            or (
                                sb == ob
                                and (
                                    self.history.keys[w, 0, own] < ka
                                    or (
                                        self.history.keys[w, 0, own] == ka
                                        and self.history.keys[w, 1, own] < kb
                                    )
                                )
                            )
                        )
                    )
                    if (own_same and not old_same) or (own_same == old_same and before):
                        observed = atomic_cas(Heads[w, 2 * cap + index], current, own)
                        done = observed == current
                        current = observed
                    else:
                        done = True
            else:
                references = view(
                    Geometry,
                    (cap * Geometry.shape[2] // 2,),
                    offset=w * cap * Geometry.shape[2],
                    dtype="uint64",
                )
                support_token = (T.uint64(T.uint32(support[0])) << 32) | T.uint64(
                    T.uint32(support[1])
                )
                T.atomic_min(
                    references[index * (Geometry.shape[2] // 2) + 4], support_token
                )
            if inserted:
                output = T.atomic_add(Heads[w, 4 * cap], 1, return_prev=True)
                Heads[w, 3 * cap + output] = index
                packet = T.alloc_local((8,), "float32")
                for h in T.unroll(4):
                    packet[h] = pair.weights[h]
                for k in T.unroll(3):
                    packet[4 + k] = pair.normal[k]
                packet[7] = distance
                for part in T.unroll(2):
                    packet4(Geometry[w, index, 4 * part], packet[4 * part], store=True)
                if pair.points is not None:
                    for h in T.unroll(4):
                        for k in T.unroll(3):
                            Geometry[w, index, 10 + 3 * h + k] = pair.points[h, k]

    @variants((), bind=True, selected=True)
    def contact_area(self):
        layout = view(self.integration.integers, (self._ni,), dtype="int32")
        with T.Kernel(self.area_jobs, self._worlds, threads=128) as (block, w):
            sources = view(
                self.assembly_data.contact_sources,
                (8 * self._cap,),
                offset=w * 8 * self._cap,
                dtype="int32",
            )
            soft = T.if_then_else(
                layout[Field.body_count] > 0, layout[Field.soft_vertex_count], self._n
            )
            for chunk in T.serial(
                T.ceildiv(
                    T.min(self.integration.status[w, 1], self._cap),
                    self.area_jobs * 128,
                )
            ):
                for lane in T.Parallel(128):
                    row = (chunk * self.area_jobs + block) * 128 + lane
                    if row < T.min(self.integration.status[w, 1], self._cap):
                        slot = self.history.rows[w, row]
                        pos = T.alloc_var("int32", init=0)
                        neg = T.alloc_var("int32", init=0)
                        for c in T.unroll(4):
                            v = self.history.ids[w, c, slot]
                            if v >= 0 and v < soft:
                                if self.history.weights[w, c, slot] > 0:
                                    pos = 1
                                if self.history.weights[w, c, slot] < 0:
                                    neg = 1
                        total = T.alloc_var("float32", init=0.0)
                        if pos + neg == 0:
                            total = 1.0
                        else:
                            for c in T.serial(4):
                                v = self.history.ids[w, c, slot]
                                if (
                                    v >= 0
                                    and v < soft
                                    and (T.abs(self.history.weights[w, c, slot]) > 0)
                                ):
                                    inc = self.integration.integers[
                                        w,
                                        layout[Field.tri_inc]
                                        + self.integration.integers[
                                            w, layout[Field.tri_offsets] + v
                                        ],
                                    ]
                                    face = inc // 3
                                    ia = self.integration.integers[
                                        w, layout[Field.tri_indices] + 3 * face
                                    ]
                                    ib = self.integration.integers[
                                        w, layout[Field.tri_indices] + 3 * face + 1
                                    ]
                                    ic = self.integration.integers[
                                        w, layout[Field.tri_indices] + 3 * face + 2
                                    ]
                                    normal = T.alloc_local((3,), "float32")
                                    for k in T.unroll(3):
                                        j = (k + 1) % 3
                                        l = (k + 2) % 3
                                        normal[k] = (
                                            self.integration.anchor[w, ib, j]
                                            - self.integration.anchor[w, ia, j]
                                        ) * (
                                            self.integration.anchor[w, ic, l]
                                            - self.integration.anchor[w, ia, l]
                                        ) - (
                                            self.integration.anchor[w, ib, l]
                                            - self.integration.anchor[w, ia, l]
                                        ) * (
                                            self.integration.anchor[w, ic, j]
                                            - self.integration.anchor[w, ia, j]
                                        )
                                    dot = T.alloc_var("float32", init=0.0)
                                    for k in T.unroll(3):
                                        dot += (
                                            normal[k]
                                            * self.history.state[w, slot, 4 + k]
                                        )
                                    side = dot * self.history.weights[w, c, slot] >= 0
                                    group = self.opponent(w, slot, c)
                                    denominator = T.alloc_var("float32", init=0.0)
                                    for p in T.serial(
                                        self.integration.integers[
                                            w, layout[Field.contact_offsets] + v
                                        ],
                                        self.assembly_data.contact_ends[w, v],
                                    ):
                                        entry = sources[p]
                                        other = entry // 4
                                        oc = entry % 4
                                        weight = self.history.weights[w, oc, other]
                                        other_dot = T.alloc_var("float32", init=0.0)
                                        for k in T.unroll(3):
                                            other_dot += (
                                                normal[k]
                                                * self.history.state[w, other, 4 + k]
                                            )
                                        if (
                                            weight != 0
                                            and (other_dot * weight >= 0) == side
                                        ):
                                            if self.opponent(w, other, oc) == group:
                                                denominator += T.abs(weight)
                                    total += (
                                        self.integration.scalars[
                                            w, layout[Field.contact_area] + v
                                        ]
                                        * T.abs(self.history.weights[w, c, slot])
                                        / T.max(denominator, 1e-30)
                                        * T.if_then_else(
                                            pos != 0 and neg != 0, 0.5, 1.0
                                        )
                                    )
                        self.area_weight[w, slot] = total
                        if self.integration.integers[w, Field.contact_normal_form] == 0:
                            response = T.alloc_local((5,), "float32")
                            for k in T.unroll(5):
                                response[k] = self.response[w, k, slot] * total
                                self.response[w, k, slot] = response[k]
                            self.publish_contact_inputs(response, w, slot, soft)

    @partialmethod
    @T.macro
    def emit_pair(owner, kind, left, right, world, analytic):
        from vertex_lab.contact.geometry import primitive_pair
        from vertex_lab.contact.geometry import vertex_shape

        I = leading_slice(owner.integration.integers, world)
        shape = T.alloc_var("bool", init=False)
        if analytic and kind == 0:
            sa = vertex_shape(I, left)
            sb = vertex_shape(
                I,
                I[I[Field.surface_tri_indices] + 3 * right],
            )
            shape = sa >= 0 or sb >= 0
        if analytic and shape:
            pair = T.alloc_local((2,), "int32")
            primitive_pair(I, left, right, pair, canonical=True)
            owner.emit_pair_geometry(2, pair[0], pair[1], world, primitive=True)
        elif kind == 0 or left < right:
            owner.emit_pair_geometry(kind, left, right, world)

    @partialmethod
    @T.macro
    def emit_pair_geometry(owner, kind, left, right, world, primitive=False):
        """Queue filtering already checked rest distance; only current geometry lives here."""
        from vertex_lab.contact.geometry import primitive_ids
        from vertex_lab.contact.views import ContactGeometryData

        I = leading_slice(owner.integration.integers, world)
        F = leading_slice(owner.integration.scalars, world)
        settings = leading_slice(owner.integration.settings, world)
        count = leading_slice(owner.integration.status, world)
        physical_key = T.alloc_local((2,), "int32")
        physical_ids, ids = local_arrays(2, (4,), "int32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        valid = T.alloc_var("int32", init=1)
        points = T.alloc_local((4, 3), "float32")
        if primitive:
            status = T.alloc_local((1,), "int32")
            primitive_ids(I, left, right, ids)
            owner.primitive_distance(
                world,
                left,
                right,
                ContactGeometryData(
                    ids, weights, normal, points, distance, status, physical_key
                ),
            )
            valid = T.int32(status[0] == 1)
            if valid == 0:
                T.atomic_or(count[2], 32)
        else:
            x, lo, hi = local_arrays(3, (4, 3), "float32")
            ownership = T.alloc_local((2,), "int32")
            valid = T.alloc_var(
                "int32",
                init=owner.prepare_mesh(
                    world, kind, left, right, ids, x, lo, hi, ownership, canonical=True
                ),
            )
            for k in T.unroll(3):
                if kind == 0:
                    if (
                        lo[0, k]
                        > T.max(hi[1, k], T.max(hi[2, k], hi[3, k])) + settings[1]
                        or hi[0, k]
                        < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - settings[1]
                    ):
                        valid = 0
                elif (
                    T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + settings[1]
                    or T.max(hi[0, k], hi[1, k])
                    < T.min(lo[2, k], lo[3, k]) - settings[1]
                ):
                    valid = 0
            if valid != 0:
                owner.physical_mesh_geometry(
                    world,
                    kind,
                    left,
                    right,
                    x,
                    ids,
                    physical_key,
                    physical_ids,
                    weights,
                    normal,
                    distance,
                )
        if valid != 0:
            if distance[0] < settings[1]:
                if distance[0] > 1e-12 * F[I[Field.length_scale]] and (
                    primitive or kind == 0 or left < right
                ):
                    pair = ContactPairData(
                        ids if primitive else physical_ids,
                        weights,
                        normal,
                        points if primitive else None,
                        kind=kind,
                        left=left,
                        right=right,
                    )
                    owner.stage_response(pair, physical_key, distance[0], world)

    @variants((False,), (True,), bind=True, selected=True)
    def response_geometry(self, analytic=False):
        tile = 128
        worlds = self.search_pages.Sizes.shape[0]
        cap, cache_cap = (
            self.history.response_geometry.shape[1],
            self.search_pages.Queue.shape[1],
        )
        jobs = T.min(T.ceildiv(cap, tile), self.jobs_limit)
        with T.Kernel(jobs, worlds) as (bx, world):
            total = T.alloc_var("int32", init=0)
            total = (
                self.search_pages.Sizes[world, 0] + self.search_pages.Sizes[world, 1]
            )
            for step in T.serial(T.ceildiv(total, jobs * tile)):
                for j in T.Parallel(tile):
                    slot = (step * jobs + bx) * tile + j
                    if slot < total:
                        pair_kind = T.alloc_var("int32", init=-1)
                        source = T.alloc_var("int32", init=0)
                        pair_kind = T.int32(slot >= self.search_pages.Sizes[world, 0])
                        source = T.if_then_else(
                            pair_kind == 0,
                            slot,
                            cache_cap - 1 - (slot - self.search_pages.Sizes[world, 0]),
                        )
                        self.emit_pair(
                            pair_kind,
                            self.search_pages.Queue[world, source, 0],
                            self.search_pages.Queue[world, source, 1],
                            world,
                            analytic,
                        )

    @partialmethod
    @T.macro
    def write_slot_contact(
        slots,
        pair,
        row,
        world,
        matched_slot,
    ):

        I = leading_slice(slots.integration.integers, world)
        slot = matched_slot
        slots.history.rows[world, row] = slot
        rekey = (
            slots.history.keys[world, 0, slot] != pair.left
            or slots.history.keys[world, 1, slot] != pair.right
        )
        slots.history.seen[world, slot] = T.if_then_else(
            rekey, -slots.history.control[world, 0], slots.history.control[world, 0]
        )
        if rekey:
            # Both representations refer to the same geometric carrier. Its
            # first side fixes orientation even when a closest endpoint changes.
            edge_base = I[I[Field.contact_features]]
            shape_base = I[I[Field.contact_features] + 2]
            carrier = T.reinterpret(slots.history.data[world, 3, slot], "int32")
            if carrier < shape_base:
                left0 = T.alloc_var("int32", init=carrier)
                left1 = T.alloc_var("int32", init=-1)
                if carrier >= edge_base:
                    left0 = I[
                        I[Field.surface_edge_indices] + 4 * (carrier - edge_base) + 2
                    ]
                    left1 = I[
                        I[Field.surface_edge_indices] + 4 * (carrier - edge_base) + 3
                    ]
                old_left = (
                    slots.history.ids[world, 0, slot] == left0
                    or slots.history.ids[world, 0, slot] == left1
                )
                new_left = pair.ids[0] == left0 or pair.ids[0] == left1
                if old_left != new_left:
                    for k in T.unroll(3):
                        slots.history.state[world, slot, k] = -slots.history.state[
                            world, slot, k
                        ]
                        slots.history.state[world, slot, 4 + k] = -slots.history.state[
                            world, slot, 4 + k
                        ]
            slots.history.keys[world, 0, slot], slots.history.keys[world, 1, slot] = (
                pair.left,
                pair.right,
            )
            for h in T.unroll(4):
                slots.history.ids[world, h, slot] = pair.ids[h]
            T.atomic_or(slots.history.control[world, 3], 1)
        slots.publish_geometry(world, pair, slot, 0)

    @partialmethod
    @T.macro
    def publish_response(slots, w, row, analytic):

        Geometry, Heads = slots.history.response_geometry, slots.history.response_heads
        I = leading_slice(slots.integration.integers, w)
        cap = Geometry.shape[1]
        source = Heads[w, 3 * cap + row]
        a, b = Heads[w, 2 * source], Heads[w, 2 * source + 1]
        matched = Heads[w, 2 * cap + source]
        if matched < 0:
            birth = T.atomic_add(slots.history.control[w, 2], 1, return_prev=True)
            slots.history.births[w, birth] = row
            slots.history.rows[w, row] = -2 - source
            T.atomic_or(slots.history.control[w, 3], 1)
        else:
            ids = T.alloc_local((4,), "int32")
            weights = T.alloc_local((4,), "float32")
            normal = T.alloc_local((3,), "float32")
            packet = T.alloc_local((8,), "float32")
            for part in T.unroll(2):
                packet4(packet[4 * part], Geometry[w, source, 4 * part])
            slots.feature_ids(w, a, b, ids, analytic=analytic)
            for h in T.unroll(4):
                weights[h] = packet[h]
            for k in T.unroll(3):
                normal[k] = packet[4 + k]
            if analytic and a >= I[I[Field.contact_features] + 2]:
                points = T.alloc_local((4, 3), "float32")
                for h in T.unroll(4):
                    for k in T.unroll(3):
                        points[h, k] = Geometry[w, source, 10 + 3 * h + k]
                pair = ContactPairData(
                    ids, weights, normal, points, kind=2, left=a, right=b
                )
                slots.write_slot_contact(pair, row, w, matched)
            else:
                pair = ContactPairData(ids, weights, normal, kind=0, left=a, right=b)
                slots.write_slot_contact(pair, row, w, matched)

            slots.release_response(w, source)

    @variants((False,), (True,), bind=True, selected=True)
    def response_publish_fused(self, analytic=False):
        with T.Kernel(self.publish_jobs, self._worlds, threads=128) as (block, w):
            if block == 0:
                self.integration.status[w, 1] = T.min(
                    self.history.response_heads[w, 4 * self._cap], self._cap
                )
            for step in T.serial(
                T.ceildiv(
                    T.min(self.history.response_heads[w, 4 * self._cap], self._cap),
                    self.publish_jobs * 128,
                )
            ):
                for lane in T.Parallel(128):
                    row = (step * self.publish_jobs + block) * 128 + lane
                    if row < T.min(
                        self.history.response_heads[w, 4 * self._cap], self._cap
                    ):
                        self.publish_response(w, row, analytic)

    @variants((), bind=True, selected=True)
    def clear_reset(self):
        tile = 128
        with T.Kernel(
            T.min(self.jobs, T.max(1, T.ceildiv(n, tile))), worlds, threads=tile
        ) as (bx, w):
            for step in T.serial(T.ceildiv(n, self.jobs * tile)):
                for j in T.Parallel(tile):
                    v = (step * self.jobs + bx) * tile + j
                    if v == 0:
                        self.integration.status[w, 0] = 0
                        self.integration.status[w, 1] = 0
                        self.integration.integers[w, Field.candidate_count] = 0
                        self.integration.integers[w, Field.contact_count] = 0
                        if self.history.control[w, 0] < 2147483647:
                            self.history.control[w, 0] += 1
                        else:
                            T.atomic_or(self.integration.status[w, 2], 2)
                        self.history.control[w, 2] = 0
                        self.history.control[w, 3] = 0
                        self.integration.integers[w, Field.dat_vertex_count] = 0
                        self.degrees[w, n] = 0
                        self.history.numeric_counts[w, n] = 0
                        self.history.numeric_slots[w, self._cap] = 0
                    if v < n:
                        self.degrees[w, v] = 0
                        self.history.numeric_counts[w, v] = 0
                        self.cursor[w, v] = 0

    @partialmethod
    @T.macro
    def finish_point(self, world, row, q_world, positions=None, analytic=False):
        layout = view(
            self.integration.integers,
            (self.integration.integers.shape[1],),
            dtype="int32",
        )
        Q = self.integration.trial if positions is None else positions
        Counts = self.integration.status
        Settings = self.integration.settings
        Ids, Weights = self.history.ids, self.history.weights
        Data, State = self.history.data, self.history.state
        Rows, Previous = self.history.rows, self.history.previous
        pose = self.trial_pose if analytic else None
        slot = Rows[world, row]
        if slot >= 0:
            Previous[world, row] = slot
            history_packet = T.alloc_local((8,), "float32")
            for packet in T.unroll(2):
                packet4(history_packet[4 * packet], State[world, slot, 4 * packet])
            x, normal, lam, force = local_arrays(4, (3,), "float32")
            if pose is not None:
                positions = view(
                    Q, (Q.shape[1], 3), offset=q_world * Q.shape[1] * 3, dtype="float32"
                )
                relative_position(Data, pose, positions, Ids, Weights, world, slot, x)
            else:
                for k in T.unroll(3):
                    x[k] = 0.0
                for corner in T.unroll(4):
                    v = Ids[world, corner, slot]
                    if v >= 0:
                        for k in T.unroll(3):
                            x[k] += Weights[world, corner, slot] * Q[q_world, v, k]
            for k in T.unroll(3):
                normal[k] = history_packet[4 + k]
                lam[k] = history_packet[k]
            depth = Data[world, 15, slot] - dot(normal, x)
            kn = history_packet[3]
            # This scalar controls penalty growth only. History force comes
            # exclusively from the completed linear recovery below.
            effective_depth = T.if_then_else(
                depth < 0, depth, depth - Data[world, 14, slot]
            )
            if dot(lam, normal) + kn * effective_depth > 0:
                history_packet[3] += Settings[world, 5] * T.max(depth, 0.0)
            for k in T.unroll(3):
                force[k] = self.inputs[world, slot, 17 + k]
            fn = dot(force, normal)
            for k in T.unroll(3):
                history_packet[k] = force[k]
                if not T.abs(force[k]) < T.infinity("float32"):
                    T.atomic_or(Counts[world, 2], 2)
                    # MotoSim episode lifetime, independent of AVBD warmstart gamma.
            history_packet[7] = T.if_then_else(
                fn > 0, 1.0, history_packet[7] * EPISODE_DECAY
            )
            if not T.abs(history_packet[3]) < T.infinity("float32"):
                T.atomic_or(Counts[world, 2], 2)

            for packet in T.unroll(2):
                packet4(
                    State[world, slot, 4 * packet],
                    history_packet[4 * packet],
                    store=True,
                )

    @variants((False,), (True,), bind=True, selected=True)
    def finish(self, analytic=False):
        tile = 128
        counts = self.integration.status
        with T.Kernel(self.jobs, worlds, threads=tile) as (bx, world):
            if bx == 0:
                self.history.control[world, 1] = T.min(counts[world, 1], self._cap)
            for step in T.serial(
                T.ceildiv(T.min(counts[world, 1], self._cap), self.jobs * tile)
            ):
                for j in T.Parallel(tile):
                    row = (step * self.jobs + bx) * tile + j
                    if row < T.min(counts[world, 1], self._cap):
                        self.finish_point(world, row, world, analytic=analytic)

    @variants((False,), (True,), bind=True, selected=True)
    def response_birth(self, analytic=False):
        with T.Kernel(self.birth_jobs, worlds, threads=128) as (bx, world):
            self.birth_slots(world, bx)

    @partialmethod
    @T.macro
    def mesh_geometry(self, w, key, ids, weights, normal, distance):
        I = leading_slice(self.integration.integers, w)
        Q = leading_slice(self.integration.positions, w)
        meta = I[Field.contact_features]
        edge, face = I[meta], I[meta + 1]
        self.feature_ids(w, key[0], key[1], ids)
        if key[0] < edge and key[1] < face:
            self.point_feature_geometry(w, key, ids, weights, normal, distance)
        else:
            x = T.alloc_local((4, 3), "float32")
            for h in T.unroll(4):
                for k in T.unroll(3):
                    x[h, k] = Q[ids[h], k]
            pair_geometry(
                T.if_then_else(key[0] < edge, 0, 1),
                x,
                weights,
                normal,
                distance,
            )
            self.reduce_key(w, key, ids, weights)
            self.finish_mesh_geometry(w, key, ids, weights, normal, distance)

    @partialmethod
    @T.macro
    def persistent_contact(slots, w, row, primitive=False):
        I = leading_slice(slots.integration.integers, w)
        slot = slots.history.previous[w, row]
        key, support = local_arrays(2, (2,), "int32")
        support[0], support[1] = (
            T.reinterpret(slots.history.data[w, 3, slot], "int32"),
            T.reinterpret(slots.history.data[w, 4, slot], "int32"),
        )
        key[0], key[1] = support[0], support[1]
        ids = T.alloc_local((4,), "int32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        points = T.alloc_local((4, 3), "float32")
        status = T.alloc_local((1,), "int32")
        status[0] = 1
        meta = I[Field.contact_features]
        shape = I[meta + 2]
        if primitive:
            slots.feature_ids(w, key[0], key[1], ids, analytic=True)
            slots.primitive_distance(
                w,
                key[0] - shape,
                T.if_then_else(key[1] >= shape, key[1] - shape, -1),
                ContactGeometryData(
                    ids, weights, normal, points, distance, status, key
                ),
                feature=ids,
            )
            if status[0] == 3:
                T.atomic_or(slots.integration.status[w, 2], 32)
        else:
            slots.mesh_geometry(w, key, ids, weights, normal, distance)
        if status[0] != 3 and (
            slots.first == 0 or distance[0] < slots.integration.settings[w, 1]
        ):
            if (
                (status[0] == 2)
                if primitive
                else (
                    distance[0]
                    <= 1e-12
                    * slots.integration.scalars[
                        w, slots.integration.integers[0, Field.length_scale]
                    ]
                )
            ):
                key[0], key[1] = (
                    slots.history.keys[w, 0, slot],
                    slots.history.keys[w, 1, slot],
                )
                for h in T.unroll(4):
                    ids[h] = slots.history.ids[w, h, slot]
                    weights[h] = slots.history.weights[w, h, slot]
                    if primitive:
                        for k in T.unroll(3):
                            points[h, k] = slots.history.data[w, 20 + 3 * h + k, slot]
                for k in T.unroll(3):
                    normal[k] = slots.history.state[w, slot, 4 + k]
            pair = ContactPairData(
                ids,
                weights,
                normal,
                points if primitive else None,
                kind=2 if primitive else 0,
                left=key[0],
                right=key[1],
            )
            slots.stage_response(
                pair, key, distance[0], w, known_slot=slot, support_given=support
            )

    @variants((False,), (True,), bind=True, selected=True)
    def persistent_geometry(self, analytic=False):
        with T.Kernel(self.history_jobs, self._worlds, threads=128) as (block, w):
            I = leading_slice(self.integration.integers, w)
            for step in T.serial(
                T.ceildiv(self.history.control[w, 1], self.history_jobs * 128)
            ):
                for lane in T.Parallel(128):
                    row = (step * self.history_jobs + block) * 128 + lane
                    if row < self.history.control[w, 1]:
                        if (
                            analytic
                            and self.history.keys[w, 0, self.history.previous[w, row]]
                            >= I[I[Field.contact_features] + 2]
                        ):
                            self.persistent_contact(
                                w,
                                row,
                                primitive=True,
                            )
                        else:
                            self.persistent_contact(
                                w,
                                row,
                                primitive=False,
                            )

    @partialmethod
    @T.macro
    def publish_geometry(self, world, pair, slot, born):
        rho = T.alloc_var("float32", init=self.integration.settings[world, 0])
        for corner in T.unroll(4):
            if pair.ids[corner] >= 0:
                rho += T.abs(pair.weights[corner]) * self.integration.scalars[
                    world, self.integration.integers[world, Field.collision_thickness] + pair.ids[corner]]
        first = self.first
        prior, markers = None, None
        if pair.points is not None:
            ids = pair.ids
            points = pair.points
            I, F = self.integration.integers, self.integration.scalars
            markers = T.alloc_local((4,), "int32")
            prior = T.alloc_local((4, 3), "float32")
            for h in T.unroll(4):
                markers[h] = 0
                if ids[h] >= 0:
                    if h == 0 or (
                        h == 1
                        and self.history.keys[world, 1, slot]
                        >= I[world, I[world, Field.contact_features] + 2]
                    ):
                        body = I[world, I[world, Field.vertex_body] + ids[h]]
                        markers[h] = body + 1
                        quat = T.alloc_local((4,), "float32")
                        R = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(4):
                            quat[k] = self.body.prior[world, body, 3 + k]
                        quaternion_matrix(quat, R)
                        for k in T.unroll(3):
                            prior[h, k] = self.body.prior[world, body, k]
                            for j in T.unroll(3):
                                prior[h, k] += R[k, j] * points[h, j]
                    else:
                        for k in T.unroll(3):
                            prior[h, k] = F[
                                world, I[world, Field.old_q] + 3 * ids[h] + k
                            ]
        normal, ids, weights = pair.normal, pair.ids, pair.weights
        local_points = pair.points
        I, F, Settings = (
            self.integration.integers,
            self.integration.scalars,
            self.integration.settings,
        )
        layout = view(I, (I.shape[1],), dtype="int32")
        Ids, Weights, Data, State = (
            self.history.ids,
            self.history.weights,
            self.history.data,
            self.history.state,
        )
        Degrees = self.degrees
        history_packet = T.alloc_local((8,), "float32")
        if born != 0:
            for k in T.unroll(8):
                history_packet[k] = 0
            history_packet[7] = 1
        else:
            for packet in T.unroll(2):
                packet4(history_packet[4 * packet], State[world, slot, 4 * packet])
        mu = Settings[world, 2]
        eta = Settings[world, 3]
        if Data.shape[1] > 16:
            for corner in T.unroll(4):
                if markers is None:
                    Data[world, 16 + corner, slot] = 0
                else:
                    Data[world, 16 + corner, slot] = markers[corner]
                    for k in T.unroll(3):
                        Data[world, 20 + 3 * corner + k, slot] = local_points[corner, k]
        history, old, weighted_old = local_arrays(3)
        for k in T.unroll(3):
            old[k] = history_packet[4 + k]
            weighted_old[k] = 0.0
        stiff = warmstart_force(
            history_packet,
            old,
            normal,
            born == 0,
            first,
            (mu, Settings[world, 4], Settings[world, 6], Settings[world, 7]),
            history,
            self.integration.integers[world, Field.preserve_contact_force] != 0,
        )
        for k in T.unroll(3):
            history_packet[k] = history[k]
        history_packet[3] = stiff
        depth = T.alloc_var("float32", init=rho)
        for corner in T.unroll(4):
            vertex = ids[corner]
            weight = weights[corner]
            if born != 0:
                Ids[world, corner, slot] = vertex
            Weights[world, corner, slot] = weight
            if vertex >= 0:
                T.atomic_add(Degrees[world, vertex + 1], 1)
                for k in T.unroll(3):
                    if prior is None:
                        depth -= (
                            normal[k]
                            * weight
                            * F[world, layout[Field.old_q] + 3 * vertex + k]
                        )
                        weighted_old[k] += (
                            weight * F[world, layout[Field.old_q] + 3 * vertex + k]
                        )
                    else:
                        depth -= normal[k] * weight * prior[corner, k]
                        weighted_old[k] += weight * prior[corner, k]
        for k in T.unroll(3):
            Data[world, k, slot] = weighted_old[k]
            history_packet[4 + k] = normal[k]
        if I[world, Field.contact_area_enabled] != 0:
            for a in T.unroll(3):
                for b in T.unroll(3):
                    if b >= a:
                        Data[world, 6 + sym_index(a, b, 3), slot] = (
                            normal[a] * normal[b]
                        )
        Data[world, 12, slot] = mu
        Data[world, 13, slot] = eta / F[world, layout[Field.dt]]
        Data[world, 14, slot] = Settings[world, 4] * T.max(depth, 0.0)
        Data[world, 15, slot] = rho

        if I[world, Field.contact_normal_form] == 0:
            Trial, Response, Pose = self.integration.trial, self.response, self.trial_pose
            q = view(
                Trial,
                (Trial.shape[1], 3),
                offset=world * Trial.shape[1] * 3,
                dtype="float32",
            )
            x = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                x[k] = 0.0
            for h in T.unroll(4):
                if ids[h] >= 0:
                    p = T.alloc_local((3,), "float32")
                    body = T.alloc_var("int32", init=-1)
                    if markers is not None:
                        body = markers[h] - 1
                    if body >= 0:
                        quat = T.alloc_local((4,), "float32")
                        rotation = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(4):
                            quat[k] = Pose[world, body, 3 + k]
                        quaternion_matrix(quat, rotation)
                        for k in T.unroll(3):
                            p[k] = Pose[world, body, k]
                            if local_points is not None:
                                for j in T.unroll(3):
                                    p[k] += rotation[k, j] * local_points[h, j]
                    else:
                        for k in T.unroll(3):
                            p[k] = q[ids[h], k]
                    for k in T.unroll(3):
                        x[k] += weights[h] * p[k]
            data = T.alloc_local((16,), "float32")
            state = T.alloc_local((4,), "float32")
            for k in T.unroll(3):
                data[k] = weighted_old[k]
                data[3 + k] = normal[k]
                state[k] = history[k]
            state[3] = stiff
            for a in T.unroll(3):
                for j in T.unroll(3):
                    if j >= a:
                        data[6 + sym_index(a, j, 3)] = normal[a] * normal[j]
            data[12] = mu
            data[13] = eta / F[world, layout[Field.dt]]
            data[14] = Settings[world, 4] * T.max(depth, 0.0)
            data[15] = rho
            response = T.alloc_local((5,), "float32")
            self.evaluate_response_values(x, data, state, history_packet[7], response)
            if I[world, Field.contact_area_enabled] != 0:
                for k in T.unroll(5):
                    Response[world, k, slot] = response[k]
            else:
                self.publish_contact_inputs(
                    response,
                    world,
                    slot,
                    T.if_then_else(
                        layout[Field.body_count] > 0,
                        layout[Field.soft_vertex_count],
                        Degrees.shape[1] - 1,
                    ),
                    ids,
                    weights,
                    history_packet,
                    outer=data,
                )

        for packet in T.unroll(2):
            packet4(
                State[world, slot, 4 * packet], history_packet[4 * packet], store=True
            )

    @partialmethod
    @T.macro
    def allocate_slot(self, source, world, row, result):
        FreeCount, Free, Rows, Seen = (
            self.history.free_count,
            self.history.free,
            self.history.rows,
            self.history.seen,
        )
        Control, History, Keys = (
            self.history.control,
            self.history.state,
            self.history.keys,
        )
        Heads, Counts = self.history.response_heads, self.integration.status
        result[0] = -1
        available = T.atomic_add(FreeCount[world], -1, return_prev=True)
        if available > 0:
            slot = Free[world, available - 1]
            Rows[world, row] = slot
            Seen[world, slot] = Control[world, 0]
            History[world, slot, 7] = 1.0
            for k in T.unroll(2):
                Keys[world, k, slot] = Heads[world, 2 * source + k]
            result[0] = slot
        else:
            T.atomic_or(Counts[world, 2], 1)

    @partialmethod
    @T.macro
    def publish_candidate_birth(self, source, world, slot):
        Geometry = self.history.response_geometry
        self.history.data[world, 3, slot] = Geometry[world, source, 9]
        self.history.data[world, 4, slot] = Geometry[world, source, 8]
        ids = T.alloc_local((4,), "int32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        integers = view(
            self.integration.integers,
            (self.integration.integers.shape[1],),
            offset=world * self.integration.integers.shape[1],
            dtype="int32",
        )
        self.feature_ids(
            world,
            self.history.keys[world, 0, slot],
            self.history.keys[world, 1, slot],
            ids,
            analytic=self.body.prior is not None,
        )
        for h in T.unroll(4):
            weights[h] = Geometry[world, source, h]
        for k in T.unroll(3):
            normal[k] = Geometry[world, source, 4 + k]
        if (
            self.body.prior is not None
            and self.history.keys[world, 0, slot]
            >= integers[integers[Field.contact_features] + 2]
        ):
            points = T.alloc_local((4, 3), "float32")
            for h in T.unroll(4):
                for k in T.unroll(3):
                    points[h, k] = Geometry[world, source, 10 + 3 * h + k]
            self.publish_geometry(
                world,
                ContactGeometryData(ids, weights, normal, points),
                slot,
                1,
            )
        else:
            self.publish_geometry(
                world,
                ContactGeometryData(ids, weights, normal),
                slot,
                1,
            )

    @partialmethod
    @T.macro
    def birth_slots(self, world, bx):
        jobs, tile = self.birth_jobs, 128
        heads, Counts = self.history.response_heads, self.integration.status
        for step in T.serial(T.ceildiv(self.history.control[world, 2], jobs * tile)):
            for j in T.Parallel(tile):
                birth = (step * jobs + bx) * tile + j
                if birth < self.history.control[world, 2]:
                    row = self.history.births[world, birth]
                    source = T.alloc_var(
                        "int32", init=-2 - self.history.rows[world, row]
                    )
                    allocated = T.alloc_local((1,), "int32")
                    self.allocate_slot(source, world, row, allocated)
                    if allocated[0] >= 0:
                        self.publish_candidate_birth(source, world, allocated[0])
                    self.release_response(world, source)
        if bx == 0:
            self.history.control[world, 1] = T.min(
                Counts[world, 1], self.history.keys.shape[2]
            )
            heads[world, 4 * self.history.keys.shape[2]] = 0

    @partialmethod
    @T.macro
    def release_response(self, world, entry):
        """Unique last consumer resets atomics; the next producer overwrites payload."""
        Heads, Geometry = self.history.response_heads, self.history.response_geometry
        cap = Geometry.shape[1]
        keys = view(
            Heads, (2 * cap + 1,), offset=world * Heads.shape[1], dtype="uint64"
        )
        carriers = view(
            Geometry,
            (cap * Geometry.shape[2] // 2,),
            offset=world * cap * Geometry.shape[2],
            dtype="uint64",
        )
        empty = T.reinterpret(T.int64(-1), "uint64")
        keys[entry] = empty
        Heads[world, 2 * cap + entry] = -1
        carriers[entry * (Geometry.shape[2] // 2) + 4] = empty

    @partialmethod
    @T.macro
    def opponent(self, w, slot, corner):
        I = self.integration.integers
        Ids, Weights = self.history.ids, self.history.weights
        layout = view(I, (I.shape[1],), dtype="int32")
        component = T.alloc_var("int32", init=-1)
        for j in T.unroll(4):
            v = Ids[w, j, slot]
            if v >= 0 and Weights[w, j, slot] * Weights[w, corner, slot] < 0:
                component = I[w, layout[Field.contact_component] + v]
        return component

    @partialmethod
    @T.macro
    def publish_contact_inputs(
        self, response, w, e, soft, Ids=None, Weights=None, History=None, outer=None
    ):
        Inputs = self.inputs
        numeric_slots = self.history.numeric_slots
        if Ids is None:
            Ids, Weights, History = (
                self.history.ids,
                self.history.weights,
                self.history.state,
            )
        """Publish the assembly view at the final response's existing boundary."""
        packed = T.alloc_local((20,), "float32")
        for h in T.unroll(4):
            packed[h] = T.reinterpret(
                Ids[h] if len(Ids.shape) == 1 else Ids[w, h, e], "float32"
            )
            packed[4 + h] = Weights[h] if len(Weights.shape) == 1 else Weights[w, h, e]
        for k in T.unroll(3):
            packed[8 + k] = response[k]
        if response.shape[0] == 9:
            for j in T.unroll(6):
                packed[11+j] = response[3+j]
        else:
            for j in T.unroll(6):
                packed[11 + j] = T.ieee_fmaf(
                    response[4],
                    outer[6 + j]
                    if outer is not None
                    else History[w, e, 4 + (0 if j < 3 else 1 if j < 5 else 2)]
                    * History[w, e, 4 + (j if j < 3 else j - 2 if j < 5 else 2)],
                    response[3] if j == 0 or j == 3 or j == 5 else T.float32(0),
                )
        for j in T.unroll(17, 20):
            packed[j] = 0.0
        for packet in T.unroll(5):
            for lane in T.vectorized(4):
                Inputs[w, e, packet * 4 + lane] = packed[packet * 4 + lane]
        nonzero_curvature = T.alloc_var("bool", init=False)
        for j in T.unroll(6):
            nonzero_curvature = nonzero_curvature or packed[11+j] != 0
        if (
            response[0] != 0 or response[1] != 0 or response[2] != 0
            or (self.integration.integers[w, Field.contact_normal_form] != 0
                and nonzero_curvature)
        ):
            contributes = T.alloc_var("bool", init=False)
            for corner in T.unroll(4):
                vertex = T.reinterpret(packed[corner], "int32")
                if vertex >= 0 and vertex < soft and packed[4 + corner] != 0:
                    contributes = True
            if contributes:
                at = T.atomic_add(
                    numeric_slots[w, Inputs.shape[1]], 1, return_prev=True
                )
                numeric_slots[w, at] = e

    @partialmethod
    @T.macro
    def point_feature_geometry(self, world, key, ids, weights, normal, distance):
        Q = leading_slice(self.integration.positions, world)
        self.feature_ids(world, key[0], key[1], ids)
        a = ids[1]
        b = T.if_then_else(ids[2] >= 0, ids[2], a)
        numerator = T.alloc_var("float32", init=0)
        denominator = T.alloc_var("float32", init=0)
        delta, direction = local_arrays(2)
        for k in T.unroll(3):
            direction[k] = Q[b, k] - Q[a, k]
            delta[k] = Q[ids[0], k] - Q[a, k]
            numerator += delta[k] * direction[k]
            denominator += direction[k] * direction[k]
        t = T.alloc_var("float32", init=0)
        if denominator > 0:
            t = T.min(1.0, T.max(0.0, numerator / denominator))
        norm2 = T.alloc_var("float32", init=0)
        for k in T.unroll(3):
            delta[k] -= t * direction[k]
            norm2 += delta[k] * delta[k]
        distance[0] = T.sqrt(norm2)
        for k in T.unroll(3):
            normal[k] = delta[k] / T.max(distance[0], 1e-30)
        for h in T.unroll(4):
            weights[h] = 0
        weights[0], weights[1] = 1, -(1 - t)
        if ids[2] >= 0:
            weights[2] = -t

    @partialmethod
    @T.macro
    def finish_mesh_geometry(self, world, key, ids, weights, normal, distance):
        I = leading_slice(self.integration.integers, world)
        meta = I[Field.contact_features]
        if key[0] < I[meta] and key[1] < I[meta + 1]:
            self.point_feature_geometry(world, key, ids, weights, normal, distance)
        else:
            magnitude = T.sqrt(
                normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
            )
            distance[0] = magnitude
            for k in T.unroll(3):
                normal[k] /= T.max(magnitude, 1e-30)

    @partialmethod
    @T.macro
    def physical_mesh_geometry(
        self,
        world,
        kind,
        left,
        right,
        x,
        source_ids,
        key,
        ids,
        weights,
        normal,
        distance,
    ):
        # Classify nearest features first; normalize only the final canonical separation.
        pair_geometry(kind, x, weights, normal, distance)
        self.classify(world, kind, left, right, source_ids, weights, key)
        for h in T.unroll(4):
            ids[h] = source_ids[h]
        self.finish_mesh_geometry(world, key, ids, weights, normal, distance)

    @partialmethod
    @T.macro
    def evaluate_response_values(self, x, data, state, episode, result, form=0, compliance=0.0, tangent_compliance=None):
        slip, normal, lam, fc = local_arrays(4, (3,), "float32")
        for k in T.unroll(3):
            slip[k] = x[k] - data[k] - 0.0
            normal[k] = data[3 + k]
            lam[k] = state[k]
        depth = data[15] - dot(normal, x)
        kn = state[3]
        mu = data[12]
        eta = data[13]
        hessian = T.alloc_local((3,3), "float32")
        _, ns, tangent, normal_k = projected_force(
            normal, slip, lam, depth, data[14], kn, mu, fc, form, compliance, tangent_compliance, hessian
        )
        active = dot(fc, normal) > 0
        # New complementarity rows retain their affine normal response until recovery.
        alpha = T.alloc_var("float32")
        beta = T.alloc_var("float32")
        alpha = episode * tangent
        beta = episode * (
            T.if_then_else(form != 0 or active, normal_k, 0.0) - tangent
            + T.if_then_else(active and ns < 0, eta, 0.0)
        )
        if result.shape[0] == 5:
            result[3] = alpha
            result[4] = beta
        else:
            for k in T.unroll(3):
                for j in T.unroll(k,3):
                    result[3+sym_index(k,j,3)] = episode*(hessian[k,j]+T.if_then_else(active and ns<0,eta*normal[k]*normal[j],0.0))
        for k in T.unroll(3):
            if active and ns < 0:
                fc[k] += -eta * ns * normal[k]
            result[k] = episode * fc[k]

            # SPDX-License-Identifier: Apache-2.0
            # ruff: noqa: E741


# ruff: noqa: E741


# MotoSim Outer defaults; separate from AVBD's warmstart gamma in Settings[6].
EPISODE_DECAY = 0.9


worlds, n, ni, nf = (
    ContactAlgo._worlds,
    ContactAlgo._n,
    ContactAlgo._ni,
    ContactAlgo._nf,
)
pose_worlds, pose_bodies, pose_fields = T.dynamic("pose_worlds pose_bodies pose_fields")
prior_worlds, prior_bodies, prior_fields = T.dynamic(
    "pose_worlds pose_bodies pose_fields"
)


# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741


globals().update(export_methods(ContactAlgo))
