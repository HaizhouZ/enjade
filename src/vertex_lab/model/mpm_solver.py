"""Direct grid BSR ownership and device-only variable numbering."""
from __future__ import annotations


from typing import TYPE_CHECKING, Callable
from functools import partialmethod
from dataclasses import dataclass

import tilelang.language as T
from vertex_lab.model.mpm_step import MPMAssemblyAlgo as MPMRuntime, MPMGridData
from tvm.tirx import Buffer, Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.math import cofactor, determinant
from vertex_lab.common.fields import Field
from vertex_lab.common.views import local_arrays

from vertex_lab.assembly.bsr.runtime import AssemblyAlgo
from vertex_lab.assembly.bsr.runtime import (
    inverse_row,
    body_coefficient,
    contact_point,
    jacobian,
)
from vertex_lab.assembly.bsr.runtime import factor_add
from vertex_lab.assembly.local_step import CompactLocalData
from vertex_lab.assembly.plan import (
    MaterialConnectivityData,
    MaterialTopologyData,
)
from vertex_lab.common.math import sym_index
from vertex_lab.assembly.bsr.runtime import bit_positions, block_scan, find_column
from vertex_lab.common import preparation as device
from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    from vertex_lab.model.particles import MPMAlgo
    from vertex_lab.solver.runtime import World


@dataclass(frozen=True)
class MPMBulkData:
    cache: Buffer
    stretch: Buffer


class MPMAssemblyAlgo(MPMRuntime, AssemblyAlgo):
    mpm: MPMAlgo
    world: World
    transfer_in: tuple[Callable[[], None], ...]
    transfer_out: tuple[Callable[[], None], ...]
    grid: MPMGridData
    grid_scan: device.ScanAlgo
    embedding_order: device.OrderAlgo
    embedding_scan: device.ScanAlgo
    row_scan: device.ScanAlgo
    fraction: gpu.Tensor
    call_grid_flags: Callable[[], None]
    call_grid_compact: Callable[[], None]
    call_grid_embedding: Callable[[], None]
    call_grid_expand: Callable[[], None]
    call_grid_lift: Callable[[], None]
    call_grid_status: Callable[[], None]
    call_grid_state_false: Callable[[], None]
    call_grid_state_true: Callable[[], None]
    call_contact: Callable[[], None]
    call_work: Callable[[], None]
    call_support: Callable[[], None]
    call_columns: Callable[[], None]
    call_numeric: Callable[[], None]
    call_finish: Callable[[], None]
    factor_call: Callable[..., None] | None
    call_hex_tangent: Callable[..., None]
    call_hex_step_bound: Callable[..., None]
    call_scale_step: Callable[..., None]





    _aot_prune_unused = True


    @partialmethod
    @T.macro
    def constitutive_psd(self, F, mu, lam, volume, cache, cell):

        U, V = local_arrays(2, (3, 3))
        singular = T.alloc_local((3,), "float32")
        diagonal, basis, projected = local_arrays(3, (3, 3))
        for i in T.unroll(3):
            for j in T.unroll(3):
                U[i, j], V[i, j] = F[i, j], T.float32(i == j)
        for sweep in T.serial(8):
            for p in T.unroll(2):
                for q in T.unroll(p + 1, 3):
                    alpha = T.alloc_var("float32", init=0)
                    beta = T.alloc_var("float32", init=0)
                    gamma = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        alpha += U[k, p] * U[k, p]
                        beta += U[k, q] * U[k, q]
                        gamma += U[k, p] * U[k, q]
                    if T.abs(gamma) > 1e-7 * T.sqrt(alpha * beta):
                        theta = (beta - alpha) / (2 * gamma)
                        tangent = T.copysign(
                            1 / (T.abs(theta) + T.sqrt(1 + theta * theta)), theta
                        )
                        cosine = 1 / T.sqrt(1 + tangent * tangent)
                        sine = tangent * cosine
                        for k in T.unroll(3):
                            up, uq, vp, vq = U[k, p], U[k, q], V[k, p], V[k, q]
                            U[k, p], U[k, q] = (
                                cosine * up - sine * uq,
                                sine * up + cosine * uq,
                            )
                            V[k, p], V[k, q] = (
                                cosine * vp - sine * vq,
                                sine * vp + cosine * vq,
                            )
        for i in T.unroll(3):
            singular[i] = T.sqrt(
                U[0, i] * U[0, i] + U[1, i] * U[1, i] + U[2, i] * U[2, i]
            )
            for k in T.unroll(3):
                U[k, i] /= singular[i]
        coefficient = mu - lam * T.log(T.max(determinant(F), 1e-20))
        for i in T.unroll(3):
            for j in T.unroll(3):
                diagonal[i, j] = mu * T.float32(i == j) + (
                    lam + coefficient * T.float32(i == j)
                ) / (singular[i] * singular[j])
        self.mpm.eig3(diagonal, basis)
        for i in T.unroll(3):
            for j in T.unroll(3):
                projected[i, j] = 0
                for k in T.unroll(3):
                    projected[i, j] += (
                        basis[i, k] * T.max(diagonal[k, k], 0.0) * basis[j, k]
                    )
        for row in T.serial(9):
            for column in T.serial(9):
                value = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        value += (
                            U[row // 3, i]
                            * V[row % 3, i]
                            * projected[i, j]
                            * U[column // 3, j]
                            * V[column % 3, j]
                        )
                for i in T.unroll(2):
                    for j in T.unroll(i + 1, 3):
                        left = U[row // 3, i] * V[row % 3, j]
                        reverse_left = U[row // 3, j] * V[row % 3, i]
                        right = U[column // 3, i] * V[column % 3, j]
                        reverse_right = U[column // 3, j] * V[column % 3, i]
                        coupling = coefficient / (singular[i] * singular[j])
                        value += (
                            0.5
                            * T.max(mu + coupling, 0.0)
                            * (left + reverse_left)
                            * (right + reverse_right)
                        )
                        value += (
                            0.5
                            * T.max(mu - coupling, 0.0)
                            * (left - reverse_left)
                            * (right - reverse_right)
                        )
                cache[cell, 9 + 9 * row + column] = volume * value

    @partialmethod
    @T.macro
    def gradient(self, cell, matrix, displacement):
        nc = self.mpm.settings.nodes - 1
        cx, cy, cz = cell // (nc * nc), cell // nc % nc, cell % nc
        for i in T.unroll(3):
            for j in T.unroll(3):
                matrix[i, j] = 0
                if displacement is not None:
                    displacement[i, j] = 0
        for corner in T.serial(8):
            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
            node = (
                ((cx + bx) * self.mpm.settings.nodes + cy + by)
                * self.mpm.settings.nodes
                + cz
                + bz
            )
            for j in T.unroll(3):
                sign = T.if_then_else(
                    j == 0, 2 * bx - 1, T.if_then_else(j == 1, 2 * by - 1, 2 * bz - 1)
                )
                for i in T.unroll(3):
                    matrix[i, j] += (
                        self.grid.full_positions[node, i]
                        * sign
                        / (4 * self.mpm.settings.spacing)
                    )
                    if displacement is not None:
                        displacement[i, j] += (
                            self.grid.full_displacement[node, i]
                            * sign
                            / (4 * self.mpm.settings.spacing)
                        )

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def hex_tangent(self):
        with T.Kernel(T.ceildiv(self.mpm.centers.shape[0], 64), threads=64) as block:
            mu, lam = self.mpm.parameters[0], self.mpm.parameters[1]
            for lane in T.Parallel(64):
                c = block * 64 + lane
                if c < self.mpm.centers.shape[0]:
                    if self.mpm.centers[c, 1] > 0:
                        L, F, A = local_arrays(3, (3, 3))
                        self.gradient(c, L, None)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                F[i, j] = 0
                                for k in T.unroll(3):
                                    F[i, j] += L[i, k] * self.mpm.stretch[c, 3 * k + j]
                        J = determinant(F)
                        if not (J > 0 and J < 1e10):
                            T.atomic_or(self.mpm.status[0], 64)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                A[i, j] = cofactor(F, i, j) / T.max(J, 1e-20)
                                self.mpm.cache[c, 3 * i + j] = self.mpm.centers[
                                    c, 1
                                ] * (
                                    mu * F[i, j]
                                    + (lam * T.log(T.max(J, 1e-20)) - mu) * A[i, j]
                                )
                        self.constitutive_psd(
                            F, mu, lam, self.mpm.centers[c, 1], self.mpm.cache, c
                        )
                    else:
                        for k in T.serial(90):
                            self.mpm.cache[c, k] = 0

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def hex_step_bound(self):
        with T.Kernel(T.ceildiv(self.mpm.centers.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < self.mpm.centers.shape[0] and self.mpm.centers[c, 1] > 0:
                    L, Delta = local_arrays(2, (3, 3))
                    self.gradient(c, L, Delta)
                    det = determinant(L)
                    norm2 = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                inv = cofactor(L, k, i) / T.max(det, 1e-20)
                                value += inv * Delta[k, j]
                            norm2 += value * value
                    bound = T.min(1.0, 0.9 / T.max(T.sqrt(norm2), 1e-20))
                    T.atomic_min(self.fraction[0], bound)

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def scale_step(self):
        with T.Kernel(
            T.ceildiv(
                T.max(
                    self.integration.displacement.shape[1], self.data.displacement.shape[0]
                ),
                128,
            ),
            threads=128,
        ) as _block:
            for _lane in T.Parallel(128):
                v = _block * 128 + _lane
                for k in T.unroll(3):
                    if v < self.integration.displacement.shape[1]:
                        self.integration.displacement[0, v, k] *= self.fraction[0]
                    if v < self.data.displacement.shape[0]:
                        self.data.displacement[v, k, 0] *= self.fraction[0]

    def _native_grid(self, assembly=False):
        from vertex_lab.model.mpm_lite import MPMAlgo
        from vertex_lab.model.particles import MPMSettings, MPMEmbeddingAlgo
        from vertex_lab.solver.runtime import World
        from vertex_lab.solver.data import IntegrationData, AssemblyData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.model.joint import JointData
        from vertex_lab.contact.data import ContactHistoryData

        (
            grid_n,
            capacity,
            surface,
            geometry_n,
            geometry_nodes,
            nodes,
            nf,
            ni,
            bsr_capacity,
            dofs,
            blocks,
        ) = T.dynamic(
            "grid_n grid_capacity surface geometry_n geometry_nodes nodes nf ni capacity dofs blocks"
        )
        self.grid = MPMGridData(
            bits=T.Tensor((nodes, T.ceildiv(nodes, 32)), "uint32"),
            degrees=T.Tensor((nodes + 1,), "int32"),
            flags=T.Tensor((grid_n + 1,), "int32"),
            grid_ids=T.Tensor((capacity,), "int32"),
            grid_map=T.Tensor((grid_n,), "int32"),
            mapped=T.Tensor((surface, 4), "int32"),
            keys=T.Tensor((4 * surface, 1), "uint32"),
            embedding_counts=T.Tensor((capacity + 1,), "int32"),
            layout=T.Tensor((3,), "int32"),
            full_positions=T.Tensor((grid_n, 3), "float32"),
            full_displacement=T.Tensor((grid_n, 3), "float32"),
        )
        self.grid_scan = device.ScanAlgo.native(grid_n + 1)
        self.row_scan = device.ScanAlgo.native(nodes + 1)
        self.mpm = MPMAlgo.__new__(MPMAlgo)
        self.mpm.fem_count = Var("fem", "int32")
        self.mpm.surface_initial = T.Tensor((surface, 3), "float32")
        self.mpm.embedding_state = MPMEmbeddingAlgo.__new__(MPMEmbeddingAlgo)
        self.mpm.embedding_state.ids = T.Tensor((surface, 4), "int32")
        self.mpm.embedding_state.weights = T.Tensor((surface, 4), "float32")
        self.mpm.grid_mass = T.Tensor((grid_n,), "float32")
        self.mpm.grid_v = T.Tensor((grid_n, 3), "float32")
        self.mpm.target = T.Tensor((grid_n, 3), "float32")
        self.mpm.status = T.Tensor((1,), "int32")
        self.mpm.settings = MPMSettings(
            nodes=Var("nn", "int32"),
            spacing=Var("h", "float32"),
            dt=Var("dt", "float32"),
            boundary=Var("boundary", "int32"),
            gravity=(Var("g0", "float32"), Var("g1", "float32"), Var("g2", "float32")),
            _validate=False,
        )
        self.data = AssemblyData.native(
            nodes=nodes,
            capacity=bsr_capacity,
            dofs=dofs,
            blocks=blocks,
            work=True,
            inverse_width=6,
        )
        self.data.bodies = Var("bodies", "int32")
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.rhs = T.Tensor((3 * nodes,), "float32")
        self.data.solution = T.Tensor((nodes, 3, 1), "float32")
        self.data.displacement = T.Tensor((geometry_nodes, 3, 1), "float32")
        self.world = World.__new__(World)
        self.world.integers = T.Tensor((ni,), "int32")
        self.world.scalars = T.Tensor((nf,), "float32")
        self.world.position_data = T.Tensor((geometry_n, 3), "float32")
        self.world.displacement = T.Tensor((geometry_n, 3), "float32")
        self.world.velocity = T.Tensor((geometry_n, 3), "float32")
        self.world.target = T.Tensor((geometry_n, 3), "float32")
        (
            cap,
            contact_fields,
            elements,
            incidence,
            joints,
            joint_entries,
            joint_rows,
            chunks,
            coefficients,
            soft,
            body_count,
            material_columns,
            cells,
        ) = T.dynamic(
            "cap contact_fields elements incidence joints joint_entries joint_rows chunks coefficient_count soft bodies material_column_count cells"
        )
        self.embedding_scan = device.ScanAlgo.native(capacity + 1)
        self.embedding_order = device.OrderAlgo.native(4 * surface)
        self.mpm.stretch = T.Tensor((cells, 9), "float32")
        self.mpm.centers = T.Tensor((cells, 23), "float32")
        self.mpm.parameters = T.Tensor((4,), "float32")
        self.mpm.cache = T.Tensor((cells, 90), "float32")
        self.integration = IntegrationData.native(
            1,
            geometry_n,
            nf,
            ni=ni,
            status=True,
            scalars=True,
            positions=True,
            displacement=True,
        )
        self.contact_inputs = T.Tensor((1, cap, 20), "float32")
        self.contact_history = ContactHistoryData.__new__(ContactHistoryData)
        self.contact_history.data = T.Tensor((1, contact_fields, cap), "float32")
        self.contact_history.ids = T.Tensor((1, 4, cap), "int32")
        self.contact_history.weights = T.Tensor((1, 4, cap), "float32")
        self.contact_history.rows = T.Tensor((1, cap), "int32")
        self.contact_history.control = T.Tensor((1, 4), "int32")
        self.local = CompactLocalData.native_contact(1, geometry_n)
        self.local.plan = MaterialTopologyData(
            T.Tensor((elements, 17), "uint32"), Var("membranes", "int32")
        )
        self.data.soft = soft
        self.data.residual = T.Tensor((geometry_nodes, 3, 1), "float32")
        self.body = RigidBodyStateData()
        self.body.trial = T.Tensor((1, body_count, 7), "float32")
        self.body.mode = T.Tensor((body_count,), "int32")
        self.body.mass_matrix = T.Tensor((body_count, 10, 1), "float32")
        self.body.inverse = T.Tensor((body_count, 6, 6, 1), "float32")
        self.body.ranges = T.Tensor((body_count + 1,), "int32")
        self.body.partial = T.Tensor((1, chunks, 27), "float32")
        self.data.contact_ends = T.Tensor((1, geometry_n), "int32")
        self.data.contact_sources = T.Tensor((1, 8 * cap), "int32")
        self.data.factors = T.Tensor((32, elements), "float32")
        self.data.forces = T.Tensor((12, elements), "float32")
        self.material = MaterialConnectivityData(
            rows=T.Tensor((soft + 1,), "int32"),
            columns=T.Tensor((material_columns,), "int32"),
            offsets=T.Tensor((soft + 1,), "int32"),
            incidence=T.Tensor((incidence,), "int32"),
        )
        self.joints = JointData.native_topology(
            body_count, joints, joint_entries, rows=joint_rows
        )
        self.data.coefficients = T.Tensor((coefficients,), "float32")
        self.allocate_fraction(native=True)

    @partialmethod
    @T.macro
    def coordinate(self, node, axis):
        return T.if_then_else(
            axis == 0,
            node // (self.mpm.settings.nodes * self.mpm.settings.nodes),
            T.if_then_else(
                axis == 1,
                node // self.mpm.settings.nodes % self.mpm.settings.nodes,
                node % self.mpm.settings.nodes,
            ),
        )

    @partialmethod
    @T.macro
    def free_node(self, node):
        return (
            node >= 0
            and node // (self.mpm.settings.nodes * self.mpm.settings.nodes)
            >= self.mpm.settings.boundary
            and node // self.mpm.settings.nodes % self.mpm.settings.nodes
            >= self.mpm.settings.boundary
            and node % self.mpm.settings.nodes >= self.mpm.settings.boundary
            and node // (self.mpm.settings.nodes * self.mpm.settings.nodes)
            < self.mpm.settings.nodes - self.mpm.settings.boundary
            and node // self.mpm.settings.nodes % self.mpm.settings.nodes
            < self.mpm.settings.nodes - self.mpm.settings.boundary
            and node % self.mpm.settings.nodes
            < self.mpm.settings.nodes - self.mpm.settings.boundary
        )

    @partialmethod
    @T.macro
    def gravity_component(self, axis):
        return T.if_then_else(
            axis == 0,
            self.mpm.settings.gravity[0],
            T.if_then_else(
                axis == 1, self.mpm.settings.gravity[1], self.mpm.settings.gravity[2]
            ),
        )

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_flags(self):
        with T.Kernel(
            T.ceildiv(self.mpm.grid_mass.shape[0], 128), threads=128
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.mpm.grid_mass.shape[0]:
                self.grid.flags[index + 1] = T.int32(self.mpm.grid_mass[index] > 0)
                if index == 0:
                    self.grid.flags[0] = 0
                if index < self.grid.grid_ids.shape[0]:
                    self.grid.grid_ids[index] = -1

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_status(self):
        with T.Kernel(1, threads=128):
            if T.get_thread_binding() == 0 and self.mpm.status[0] != 0:
                T.atomic_or(self.integration.status[0, 2], 32)

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_embedding(self):
        with T.Kernel(T.ceildiv(self.grid.keys.shape[0], 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.grid.keys.shape[0]:
                point, part = index // 4, index % 4
                node = self.grid.grid_map[self.mpm.embedding_state.ids[point, part]]
                mapped = T.if_then_else(
                    self.mpm.embedding_state.weights[point, part] != 0, node, -1
                )
                self.grid.mapped[point, part] = mapped
                self.grid.keys[index, 0] = T.uint32(mapped)
                if mapped >= 0:
                    T.atomic_add(self.grid.embedding_counts[mapped + 1], 1)

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_compact(self):
        size = self.mpm.grid_mass.shape[0]
        capacity = self.grid.grid_ids.shape[0]
        with T.Kernel(T.ceildiv(size, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < size:
                rank = self.grid_scan.result[index]
                live = self.mpm.grid_mass[index] > 0 and rank < capacity
                self.grid.grid_map[index] = T.if_then_else(live, rank, -1)
                if live:
                    self.grid.grid_ids[rank] = index
                if index == 0:
                    active = T.min(self.grid_scan.result[size], capacity)
                    self.grid.layout[0] = active
                    self.grid.layout[1] = active + self.mpm.fem_count
                    self.grid.layout[2] = active + self.mpm.fem_count + 2 * self.data.bodies
                    if self.grid_scan.result[size] > capacity:
                        T.atomic_or(self.mpm.status[0], 512)
                        T.atomic_or(self.integration.status[0, 2], 64)

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_expand(self):
        with T.Kernel(
            T.ceildiv(self.grid.grid_map.shape[0], 128), threads=128
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.grid.grid_map.shape[0]:
                node = self.grid.grid_map[index]
                for k in T.unroll(3):
                    self.grid.full_positions[index, k] = T.if_then_else(
                        node >= 0,
                        self.world.position_data[node, k],
                        self.mpm.settings.spacing * self.coordinate(index, k),
                    )
                    self.grid.full_displacement[index, k] = T.if_then_else(
                        node >= 0,
                        self.world.displacement[node, k],
                        0.0,
                    )

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def grid_lift(self):
        count = self.data.displacement.shape[0]
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < count:
                for k in T.unroll(3):
                    value = T.alloc_var("float32", init=0)
                    if index < self.grid.layout[0]:
                        value = self.data.solution[index, k, 0]
                    elif (
                        index >= self.grid.grid_ids.shape[0] + self.grid.mapped.shape[0]
                    ):
                        node = (
                            self.grid.layout[0]
                            + index
                            - self.grid.grid_ids.shape[0]
                            - self.grid.mapped.shape[0]
                        )
                        value = self.data.solution[node, k, 0]
                    elif index >= self.grid.grid_ids.shape[0]:
                        point = index - self.grid.grid_ids.shape[0]
                        for part in T.serial(4):
                            node = self.grid.mapped[point, part]
                            if node >= 0:
                                value += (
                                    self.mpm.embedding_state.weights[point, part]
                                    * self.data.solution[node, k, 0]
                                )
                    self.data.displacement[index, k, 0] = value
                    if index < count - (self.grid.layout[2] - self.grid.layout[1]):
                        self.world.displacement[index, k] = value

    @variants(
        (False,), (True,), state=lambda owner, finish: owner._native_grid(), bind=True
    )
    def grid_state(self, finish=False):
        grid_n = self.mpm.grid_v.shape[0] if finish else self.mpm.grid_mass.shape[0]
        with T.Kernel(
            T.ceildiv(T.max(grid_n, self.mpm.embedding_state.ids.shape[0]), 128),
            threads=128,
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if finish:
                if index < grid_n:
                    node = self.grid.grid_map[index]
                    for k in T.unroll(3):
                        self.mpm.grid_v[index, k] = T.if_then_else(
                            node >= 0,
                            (
                                self.world.position_data[node, k]
                                - self.mpm.settings.spacing * self.coordinate(index, k)
                            )
                            / self.mpm.settings.dt,
                            0.0,
                        )
                if index < self.mpm.embedding_state.ids.shape[0]:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(4):
                            grid = self.mpm.embedding_state.ids[index, part]
                            node = self.grid.grid_map[grid]
                            if node >= 0:
                                value += self.mpm.embedding_state.weights[
                                    index, part
                                ] * (
                                    self.world.position_data[node, k]
                                    - self.mpm.settings.spacing
                                    * self.coordinate(grid, k)
                                )
                        if (
                            T.abs(
                                self.world.position_data[
                                    self.grid.grid_ids.shape[0] + index, k
                                ]
                                - self.mpm.surface_initial[index, k]
                                - value
                            )
                            > 2e-5 * self.mpm.settings.spacing
                        ):
                            T.atomic_or(self.mpm.status[0], 128)
                if index == 0 and self.integration.status[0, 2] != 0:
                    T.atomic_or(self.mpm.status[0], 256)
            else:
                if index < self.grid.grid_ids.shape[0]:
                    grid = self.grid.grid_ids[index]
                    live = self.free_node(grid)
                    self.world.integers[
                        self.world.integers[Field.particle_flags] + index
                    ] = T.int32(live)
                    self.world.scalars[
                        self.world.integers[Field.particle_mass] + index
                    ] = T.if_then_else(grid >= 0, self.mpm.grid_mass[grid], 0.0)
                    for k in T.unroll(3):
                        value = T.if_then_else(
                            grid >= 0,
                            self.mpm.settings.spacing * self.coordinate(grid, k),
                            0.0,
                        )
                        g = self.gravity_component(k)
                        (
                            self.world.position_data[index, k],
                            self.world.target[index, k],
                        ) = value, value
                        self.world.velocity[index, k] = T.if_then_else(
                            live,
                            self.mpm.target[grid, k] - self.mpm.settings.dt * g,
                            0.0,
                        )
                if index < self.mpm.embedding_state.ids.shape[0]:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(4):
                            grid = self.mpm.embedding_state.ids[index, part]
                            if self.free_node(grid) and self.mpm.grid_mass[grid] > 0:
                                value += (
                                    self.mpm.embedding_state.weights[index, part]
                                    * self.mpm.target[grid, k]
                                )
                        vertex = self.grid.grid_ids.shape[0] + index
                        self.mpm.surface_initial[index, k] = self.world.position_data[
                            vertex, k
                        ]
                        g = self.gravity_component(k)
                        self.world.velocity[vertex, k] = (
                            value - self.mpm.settings.dt * g
                        )

    @partialmethod
    @T.macro
    def geometry_row(self, row):
        return T.if_then_else(
            row < self.grid.layout[0],
            row,
            self.grid.grid_ids.shape[0]
            + self.mpm.embedding_state.ids.shape[0]
            + row
            - self.grid.layout[0],
        )

    @variants(
        (), policy="grouped_jit", state=lambda owner: owner._native_grid(), bind=True
    )
    def columns(self):
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, self.grid.layout[2], step=128):
                scan = T.alloc_shared((4,), "int32")
                carry = T.alloc_shared((1,), "int32")
                offsets = T.alloc_local((2,), "int32")
                if (
                    self.row_scan.result[self.grid.bits.shape[0]]
                    <= (self.data.metadata).shape[0]
                ):
                    if thread == 0:
                        self.data.rows[4 * row] = self.row_scan.result[row]
                        self.data.rows[4 * row + 1] = self.row_scan.result[row + 1]
                        self.data.rows[4 * row + 2] = (
                            self.row_scan.result[row + 1] - self.row_scan.result[row]
                        )
                        self.data.rows[4 * row + 3] = 0
                        carry[0] = self.row_scan.result[row]
                    T.sync_threads()
                    if row < self.grid.layout[2]:
                        for base in T.serial(
                            0, T.ceildiv(self.grid.layout[2], 32), step=128
                        ):
                            initial_word, initial_at = bit_positions(
                                self.grid.bits,
                                row,
                                base + thread,
                                T.ceildiv(self.grid.layout[2], 32),
                                scan,
                                offsets,
                                carry,
                                thread,
                            )
                            word = T.alloc_var("uint32", init=initial_word)
                            at = T.alloc_var("int32", init=initial_at)
                            while word != 0:
                                column = (base + thread) * 32 + T.__ffs(word) - 1
                                word &= word - T.uint32(1)
                                self.data.metadata[at, 0] = column
                                self.data.metadata[at, 1] = (9 * at) << 2
                                at += 1
                            T.sync_threads()
                            if thread == 0:
                                carry[0] += offsets[1]
                            T.sync_threads()
                elif row == 0 and thread == 0:
                    T.atomic_or(self.data.diagnostic[0, 0], 1)
                    T.atomic_or(self.mpm.status[0], 1024)
                T.sync_threads()

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def work(self):
        with T.Kernel(T.ceildiv(self.data.unit_start.shape[0], 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < self.grid.degrees.shape[0]:
                self.grid.degrees[index] = 0
            soft, nodes = self.grid.layout[1], self.grid.layout[2]
            units = soft + (nodes - soft) // 2
            blocks = self.data.bounds.shape[0] - 1
            if index <= blocks:
                unit = T.min(units, index * units // blocks)
                self.data.bounds[index] = 3 * T.min(unit, soft) + 6 * T.max(unit - soft, 0)
            if index < 3 * nodes:
                first = T.if_then_else(
                    index < 3 * soft,
                    index // 3 * 3,
                    3 * soft + (index - 3 * soft) // 6 * 6,
                )
                self.data.unit_start[index] = first
                self.data.unit_size[index] = T.if_then_else(index < 3 * soft, 3, 6)

    @variants((), state=lambda owner: owner._native_grid(), bind=True)
    def finish(self):
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            if block == 0 and thread == 0:
                nodes, soft = self.grid.layout[2], self.grid.layout[1]
                blocks = self.data.bounds.shape[0] - 1
                previous = T.alloc_var("int32", init=0)
                self.data.bounds[0] = 0
                for part in T.serial(1, blocks):
                    target = T.int32(
                        T.int64(self.row_scan.result[nodes]) * part // blocks
                    )
                    low = T.alloc_var("int32", init=previous)
                    high = T.alloc_var("int32", init=nodes)
                    while low < high:
                        middle = (low + high) // 2
                        if self.row_scan.result[middle] < target:
                            low = middle + 1
                        else:
                            high = middle
                            # Reserve room for every remaining row. Two nodes form
                            # one rigid unit; the two-node headroom preserves alignment.
                    boundary = T.min(
                        T.max(
                            T.max(previous, nodes - 94 * (blocks - part)),
                            T.min(low, previous + 94),
                        ),
                        nodes,
                    )
                    aligned = T.if_then_else(
                        boundary <= soft,
                        boundary,
                        soft + 2 * ((boundary - soft) // 2),
                    )
                    self.data.bounds[part] = 3 * aligned
                    previous = aligned
                self.data.bounds[blocks] = 3 * nodes
            for row in T.serial(
                block * 128 + thread, self.grid.layout[1], step=128 * 128
            ):
                h = T.alloc_local((3, 3), "float32")
                vertex = self.geometry_row(row)
                free = (
                    self.world.integers[
                        self.world.integers[Field.particle_flags] + vertex
                    ]
                    & 1
                    != 0
                )
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        h[a, b] = self.data.inverse[3 * row + a, 3 + b]
                for a in T.unroll(3):
                    inverse_row(h, self.data.inverse, row, a)
                    if not free:
                        self.data.rhs[3 * row + a] = 0
                    valid = T.alloc_var("bool", init=T.isfinite(self.data.rhs[3 * row + a]))
                    for b in T.unroll(3):
                        self.data.inverse[3 * row + a, 3 + b] = 0
                        if not free:
                            self.data.inverse[3 * row + a, b] = 0
                        valid = valid and T.isfinite(self.data.inverse[3 * row + a, b])
                    if not valid:
                        T.atomic_or(self.data.diagnostic[0, 0], 1)

    @partialmethod
    @T.macro
    def mark_vertex(self, bits, vertex):
        capacity = self.grid.grid_ids.shape[0]
        if (
            vertex >= capacity
            and vertex < capacity + self.mpm.embedding_state.ids.shape[0]
        ):
            for part in T.serial(4):
                node = self.grid.mapped[vertex - capacity, part]
                if node >= 0:
                    T.atomic_or(bits[node // 32], T.uint32(1) << (node % 32))
        elif vertex >= self.data.soft:
            body = self.world.integers[self.world.integers[Field.vertex_body] + vertex]
            for part in T.unroll(2):
                node = self.grid.layout[1] + 2 * body + part
                T.atomic_or(bits[node // 32], T.uint32(1) << (node % 32))
        elif vertex >= capacity + self.mpm.embedding_state.ids.shape[0]:
            node = (
                self.grid.layout[0]
                + vertex
                - capacity
                - self.mpm.embedding_state.ids.shape[0]
            )
            T.atomic_or(bits[node // 32], T.uint32(1) << (node % 32))

    @partialmethod
    @T.macro
    def mark_contact(self, bits, slot, lane):
        capacity = self.grid.grid_ids.shape[0]
        for corner in T.unroll(4):
            vertex = self.contact_history.ids[0, corner, slot]
            node = T.alloc_var("int32", init=-1)
            if (
                vertex >= capacity
                and vertex < capacity + self.mpm.embedding_state.ids.shape[0]
            ):
                if lane < 4:
                    node = self.grid.mapped[vertex - capacity, lane]
            elif vertex >= self.data.soft:
                if lane < 2:
                    body = self.world.integers[
                        self.world.integers[Field.vertex_body] + vertex
                    ]
                    node = self.grid.layout[1] + 2 * body + lane
            elif (
                vertex >= capacity + self.mpm.embedding_state.ids.shape[0] and lane == 0
            ):
                node = (
                    self.grid.layout[0]
                    + vertex
                    - capacity
                    - self.mpm.embedding_state.ids.shape[0]
                )
            if node >= 0:
                T.atomic_or(bits[node // 32], T.uint32(1) << (node % 32))

    @partialmethod
    @T.macro
    def mark_contacts(self, bits, vertex, thread):
        for at in T.serial(
            self.local.contact_offsets[0, vertex] + thread // 4,
            self.data.contact_ends[0, vertex],
            step=32,
        ):
            self.mark_contact(bits, self.data.contact_sources[0, at] // 4, thread % 4)

    @partialmethod
    @T.macro
    def mark_vertex_contacts(self, bits, vertex, lane):
        for entry in T.serial(
            self.local.contact_offsets[0, vertex],
            self.data.contact_ends[0, vertex],
        ):
            self.mark_contact(bits, self.data.contact_sources[0, entry] // 4, lane)

    @variants(
        (),
        policy="grouped_jit",
        state=lambda owner: owner._native_grid(assembly=True),
        bind=True,
    )
    def support(self):
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, self.grid.layout[2], step=128):
                bits = T.alloc_shared((self.grid.bits.shape[1],), "uint32")
                totals = T.alloc_shared((4,), "int32")
                for word in T.serial(
                    thread, T.ceildiv(self.grid.layout[2], 32), step=128
                ):
                    bits[word] = T.uint32(0)
                T.sync_threads()
                if row < self.grid.layout[2]:
                    if thread == 0:
                        T.atomic_or(bits[row // 32], T.uint32(1) << (row % 32))
                    if row < self.grid.layout[0]:
                        grid = self.grid.grid_ids[row]
                        if thread < 27:
                            x = self.coordinate(grid, 0) + thread // 9 - 1
                            y = self.coordinate(grid, 1) + thread // 3 % 3 - 1
                            z = self.coordinate(grid, 2) + thread % 3 - 1
                            if (
                                x >= 0
                                and y >= 0
                                and z >= 0
                                and x < self.mpm.settings.nodes
                                and y < self.mpm.settings.nodes
                                and z < self.mpm.settings.nodes
                            ):
                                node = self.grid.grid_map[
                                    (x * self.mpm.settings.nodes + y)
                                    * self.mpm.settings.nodes
                                    + z
                                ]
                                if node >= 0:
                                    T.atomic_or(
                                        bits[node // 32], T.uint32(1) << (node % 32)
                                    )
                        for at in T.serial(
                            self.embedding_scan.result[row] + thread // 4,
                            self.embedding_scan.result[row + 1],
                            step=32,
                        ):
                            embedded_vertex = (
                                self.grid.grid_ids.shape[0]
                                + (self.embedding_order.result)[at] // 4
                            )
                            self.mark_vertex_contacts(bits, embedded_vertex, thread % 4)
                    elif row < self.grid.layout[1]:
                        material_vertex = self.geometry_row(row)
                        for at in T.serial(
                            self.material.rows[material_vertex] + thread,
                            self.material.rows[material_vertex + 1],
                            step=128,
                        ):
                            self.mark_vertex(bits, self.material.columns[at])
                        self.mark_contacts(bits, material_vertex, thread)
                    else:
                        for column in T.serial(
                            self.grid.layout[1] + thread,
                            self.grid.layout[2],
                            step=128,
                        ):
                            T.atomic_or(
                                bits[column // 32], T.uint32(1) << (column % 32)
                            )
                        body = (row - self.grid.layout[1]) // 2
                        for body_vertex in T.serial(
                            self.data.soft + self.body.ranges[body] + thread // 4,
                            self.data.soft + self.body.ranges[body + 1],
                            step=32,
                        ):
                            self.mark_vertex_contacts(bits, body_vertex, thread % 4)
                T.sync_threads()
                total = T.alloc_var("int32", init=0)
                for word in T.serial(
                    thread, T.ceildiv(self.grid.layout[2], 32), step=128
                ):
                    self.grid.bits[row, word] = bits[word]
                    total += T.int32(T.popcount(bits[word]))
                for level in T.unroll(5):
                    total += T.shfl_down(total, 16 >> level)
                if thread % 32 == 0:
                    totals[thread // 32] = total
                T.sync_threads()
                if thread == 0:
                    self.grid.degrees[row + 1] = (
                        totals[0] + totals[1] + totals[2] + totals[3]
                    )
                    if row == 0:
                        self.grid.degrees[0] = 0
                T.sync_threads()

    @partialmethod
    @T.macro
    def material_block(self, vertex, column, h):
        for at in T.serial(
            self.material.offsets[vertex], self.material.offsets[vertex + 1]
        ):
            code = self.material.incidence[at]
            element, corner = code // 4, code % 4
            for other in T.serial(
                T.if_then_else(element < self.local.plan.tri_count, 3, 4)
            ):
                if T.int32(self.local.plan.elements[element, other]) == column:
                    factor_add(
                        self.data.factors,
                        element,
                        corner,
                        other,
                        h,
                        self.local.plan.tri_count,
                    )

    @partialmethod
    @T.macro
    def bulk_gradient(self, bulk, corner, axis, x, y, z):
        return (
            (2 * x - 1) * bulk.stretch[corner, axis]
            + (2 * y - 1) * bulk.stretch[corner, 3 + axis]
            + (2 * z - 1) * bulk.stretch[corner, 6 + axis]
        ) / (4 * self.mpm.settings.spacing)

    @partialmethod
    @T.macro
    def bulk_block(self, bulk, grid, other, h):
        nc = self.mpm.settings.nodes - 1
        for corner in T.serial(8):
            x = self.coordinate(grid, 0) - corner // 4
            y = self.coordinate(grid, 1) - corner // 2 % 2
            z = self.coordinate(grid, 2) - corner % 2
            ox, oy, oz = (
                self.coordinate(other, 0) - x,
                self.coordinate(other, 1) - y,
                self.coordinate(other, 2) - z,
            )
            if (
                x >= 0
                and y >= 0
                and z >= 0
                and x < nc
                and y < nc
                and z < nc
                and ox >= 0
                and oy >= 0
                and oz >= 0
                and ox < 2
                and oy < 2
                and oz < 2
            ):
                left, right = local_arrays(2)
                for k in T.unroll(3):
                    left[k] = self.bulk_gradient(
                        bulk, corner, k, corner // 4, corner // 2 % 2, corner % 2
                    )
                    right[k] = self.bulk_gradient(bulk, corner, k, ox, oy, oz)
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        for k in T.unroll(3):
                            for j in T.unroll(3):
                                h[a, b] += (
                                    left[k]
                                    * bulk.cache[
                                        corner, 9 + (3 * a + k) * 9 + 3 * b + j
                                    ]
                                    * right[j]
                                )

    @partialmethod
    @T.macro
    def bulk_force(self, bulk, grid, force):
        nc = self.mpm.settings.nodes - 1
        for corner in T.serial(8):
            x = self.coordinate(grid, 0) - corner // 4
            y = self.coordinate(grid, 1) - corner // 2 % 2
            z = self.coordinate(grid, 2) - corner % 2
            if x >= 0 and y >= 0 and z >= 0 and x < nc and y < nc and z < nc:
                for k in T.unroll(3):
                    weight = self.bulk_gradient(
                        bulk, corner, k, corner // 4, corner // 2 % 2, corner % 2
                    )
                    for a in T.unroll(3):
                        force[a] -= bulk.cache[corner, 3 * a + k] * weight

    @variants(
        (False,),
        (True,),
        policy="grouped_jit",
        state=lambda owner, analytic: owner._native_grid(assembly=True),
        bind=True,
        selected=True,
    )
    def numeric(self, analytic=False):

        with T.Kernel(128, threads=64) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, self.grid.layout[2], step=128):
                bulk = MPMBulkData(
                    cache=T.alloc_shared((8, 90), "float32"),
                    stretch=T.alloc_shared((8, 9), "float32"),
                )
                peers = T.alloc_shared((self.body.mode.shape[0],), "int32")
                if row < self.grid.layout[0]:
                    grid = self.grid.grid_ids[row]
                    for at in T.serial(thread, 8 * 99, step=64):
                        corner, entry = at // 99, at % 99
                        x = self.coordinate(grid, 0) - corner // 4
                        y = self.coordinate(grid, 1) - corner // 2 % 2
                        z = self.coordinate(grid, 2) - corner % 2
                        if (
                            x >= 0
                            and y >= 0
                            and z >= 0
                            and x < self.mpm.settings.nodes - 1
                            and y < self.mpm.settings.nodes - 1
                            and z < self.mpm.settings.nodes - 1
                        ):
                            cell = (x * (self.mpm.settings.nodes - 1) + y) * (
                                self.mpm.settings.nodes - 1
                            ) + z
                            if entry < 90:
                                bulk.cache[corner, entry] = self.mpm.cache[cell, entry]
                            else:
                                bulk.stretch[corner, entry - 90] = self.mpm.stretch[
                                    cell, entry - 90
                                ]
                for at in T.serial(thread, self.body.mode.shape[0], step=64):
                    peers[at] = 1
                T.sync_threads()
                if self.mpm.status[0] != 0 and row == 0 and thread == 0:
                    T.atomic_or(self.data.diagnostic[0, 0], 1)
                if (
                    row < self.grid.layout[2]
                    and self.data.diagnostic[0, 0] == 0
                    and self.mpm.status[0] == 0
                ):
                    vertex = self.geometry_row(row)
                    for at in T.serial(
                        self.data.rows[4 * row] + thread,
                        self.data.rows[4 * row + 1],
                        step=64,
                    ):
                        column = self.data.metadata[at, 0]
                        if column >= row:
                            h = T.alloc_local((3, 3), "float32")
                            block_precondition = T.alloc_local((3, 3), "float32")
                            block_force = T.alloc_local((3,), "float32")
                            for block_a in T.unroll(3):
                                block_force[block_a] = 0
                                for block_b in T.unroll(3):
                                    (
                                        h[block_a, block_b],
                                        block_precondition[block_a, block_b],
                                    ) = 0, 0
                            if row < self.grid.layout[1]:
                                if row < self.grid.layout[0]:
                                    if column < self.grid.layout[0]:
                                        self.bulk_block(
                                            bulk,
                                            self.grid.grid_ids[row],
                                            self.grid.grid_ids[column],
                                            h,
                                        )
                                    if column == row:
                                        self.bulk_force(
                                            bulk, self.grid.grid_ids[row], block_force
                                        )
                                        for block_a in T.unroll(3):
                                            for block_b in T.unroll(3):
                                                block_precondition[block_a, block_b] = (
                                                    h[block_a, block_b]
                                                )
                                else:
                                    if column < self.grid.layout[1]:
                                        self.material_block(
                                            vertex, self.geometry_row(column), h
                                        )
                                    if column == row:
                                        for block_a in T.unroll(3):
                                            for block_entry in T.serial(
                                                self.material.offsets[vertex],
                                                self.material.offsets[vertex + 1],
                                            ):
                                                block_code = self.material.incidence[
                                                    block_entry
                                                ]
                                                block_force[block_a] += self.data.forces[
                                                    3 * (block_code % 4) + block_a,
                                                    block_code // 4,
                                                ]
                                            for block_b in T.unroll(3):
                                                block_precondition[block_a, block_b] = (
                                                    h[block_a, block_b]
                                                )
                                if column == row:
                                    block_mass = self.integration.scalars[
                                        0,
                                        self.integration.integers[
                                            0, Field.particle_mass
                                        ]
                                        + vertex,
                                    ] / (self.mpm.settings.dt * self.mpm.settings.dt)
                                    block_free = (
                                        self.integration.integers[
                                            0,
                                            self.integration.integers[
                                                0, Field.particle_flags
                                            ]
                                            + vertex,
                                        ]
                                        & 1
                                        != 0
                                    )
                                    for block_a in T.unroll(3):
                                        h[block_a, block_a] += block_mass
                                        block_precondition[block_a, block_a] += (
                                            block_mass
                                        )
                                    for block_a in T.unroll(3):
                                        block_force[block_a] += block_mass * (
                                            self.integration.scalars[
                                                0,
                                                self.integration.integers[
                                                    0, Field.inertia
                                                ]
                                                + 3 * vertex
                                                + block_a,
                                            ]
                                            - self.integration.positions[
                                                0, vertex, block_a
                                            ]
                                        )
                                        self.data.rhs[3 * row + block_a] = T.if_then_else(
                                            block_free, block_force[block_a], 0.0
                                        )
                                        for block_b in T.unroll(3):
                                            self.data.inverse[
                                                3 * row + block_a, 3 + block_b
                                            ] = block_precondition[block_a, block_b]
                                            if not block_free:
                                                self.data.inverse[
                                                    3 * row + block_a, block_b
                                                ] = 0
                            else:
                                block_result = T.alloc_local((1,), "float32")
                                block_body, block_part = (
                                    (row - self.grid.layout[1]) // 2,
                                    (row - self.grid.layout[1]) % 2,
                                )
                                block_peer, block_other = (
                                    (column - self.grid.layout[1]) // 2,
                                    (column - self.grid.layout[1]) % 2,
                                )
                                for block_a in T.unroll(3):
                                    for block_b in T.unroll(3):
                                        body_coefficient(
                                            self,
                                            self.data.soft,
                                            block_body,
                                            3 * block_part + block_a,
                                            block_peer,
                                            3 * block_other + block_b,
                                            peers,
                                            block_result,
                                            analytic,
                                        )
                                        h[block_a, block_b] = block_result[0]
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    self.data.coefficients[9 * at + 3 * a + b] = h[a, b]
                            if column != row:
                                reverse = find_column(
                                    self.data.metadata,
                                    self.data.rows[4 * column],
                                    self.data.rows[4 * column + 1],
                                    row,
                                )
                                if (
                                    reverse < self.data.rows[4 * column + 1]
                                    and self.data.metadata[reverse, 0] == row
                                ):
                                    self.data.metadata[reverse, 1] = ((9 * at) << 2) | 1
                                else:
                                    T.atomic_or(self.mpm.status[0], 2048)
                                    T.atomic_or(self.data.diagnostic[0, 0], 1)
                    if row >= self.grid.layout[1] and thread < 3:
                        body, part = (
                            (row - self.grid.layout[1]) // 2,
                            (row - self.grid.layout[1]) % 2,
                        )
                        self.data.rhs[3 * row + thread] = self.data.residual[
                            self.data.soft + 2 * body + part, thread, 0
                        ]
                        for b in T.unroll(6):
                            self.data.inverse[3 * row + thread, b] = self.body.inverse[
                                body, 3 * part + thread, b, 0
                            ]
                T.sync_threads()

    @variants(
        (False,),
        (True,),
        policy="grouped_jit",
        state=lambda owner, analytic: owner._native_grid(assembly=True),
        bind=True,
        selected=True,
    )
    def contact(self, analytic=False):
        with T.Kernel(128, threads=32) as block:
            thread = T.get_thread_binding()
            contact_nodes = T.alloc_shared((16,), "int32")
            contact_order = T.alloc_shared((16,), "int32")
            contact_jacobian = T.alloc_shared((16, 3, 3), "float32")
            contact_diagonal = T.alloc_shared((16,), "float32")
            contact_stiffness = T.alloc_shared((3, 3), "float32")
            contact_force = T.alloc_shared((3,), "float32")
            contact_scan = T.alloc_shared((1,), "int32")
            contact_count = T.alloc_shared((1,), "int32")
            if self.data.diagnostic[0, 0] == 0:
                for item in T.serial(
                    block,
                    T.min(
                        self.contact_history.control[0, 1],
                        self.contact_inputs.shape[1],
                    ),
                    step=128,
                ):
                    slot = self.contact_history.rows[0, item]
                    if slot >= 0:
                        if thread < 9:
                            contact_stiffness[thread // 3, thread % 3] = (
                                self.contact_inputs
                            )[0, slot, 11 + sym_index(thread // 3, thread % 3, 3)]
                        if thread < 3:
                            contact_force[thread] = self.contact_inputs[
                                0, slot, 8 + thread
                            ]
                        point = T.alloc_local((3,), "float32")
                        if thread < 16:
                            corner, part = thread // 4, thread % 4
                            vertex = T.reinterpret(
                                self.contact_inputs[0, slot, corner], "int32"
                            )
                            weight = T.alloc_var("float32", init=0)
                            first = T.alloc_var("bool", init=True)
                            for other in T.unroll(4):
                                if (
                                    T.reinterpret(
                                        self.contact_inputs[0, slot, other], "int32"
                                    )
                                    == vertex
                                ):
                                    weight += self.contact_inputs[0, slot, 4 + other]
                                    if other < corner:
                                        first = False
                            if not first:
                                weight = 0
                            node = T.alloc_var("int32", init=-1)
                            scale = T.alloc_var("float32", init=0)
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    contact_jacobian[thread, a, b] = 0
                            if vertex >= 0:
                                if vertex < self.data.soft:
                                    if (
                                        vertex
                                        < self.grid.grid_ids.shape[0]
                                        + self.mpm.embedding_state.ids.shape[0]
                                    ):
                                        proxy = vertex - self.grid.grid_ids.shape[0]
                                        node = self.grid.mapped[proxy, part]
                                        scale = (
                                            weight
                                            * self.mpm.embedding_state.weights[
                                                proxy, part
                                            ]
                                        )
                                    elif part == 0:
                                        node = (
                                            self.grid.layout[0]
                                            + vertex
                                            - self.grid.grid_ids.shape[0]
                                            - self.mpm.embedding_state.ids.shape[0]
                                        )
                                        scale = weight
                                    for a in T.unroll(3):
                                        contact_jacobian[thread, a, a] = scale
                                elif part < 2:
                                    body = self.integration.integers[
                                        0,
                                        self.integration.integers[0, Field.vertex_body]
                                        + vertex,
                                    ]
                                    node = self.grid.layout[1] + 2 * body + part
                                    contact_point(
                                        self, slot, corner, vertex, point, analytic
                                    )
                                    for a in T.unroll(3):
                                        point[a] = weight * (
                                            point[a] - self.body.trial[0, body, a]
                                        )
                                    for a in T.unroll(3):
                                        for b in T.unroll(3):
                                            contact_jacobian[thread, a, b] = (
                                                T.if_then_else(
                                                    part == 0,
                                                    weight * T.float32(a == b),
                                                    jacobian(point, a, b + 3),
                                                )
                                            )
                            contact_nodes[thread] = node
                            contact_diagonal[thread] = scale * scale
                        T.sync_threads()
                        combined = T.alloc_local((3, 3), "float32")
                        diagonal = T.alloc_var("float32", init=0)
                        unique = T.alloc_var("bool", init=thread < 16)
                        for a in T.unroll(3):
                            for b in T.unroll(3):
                                combined[a, b] = 0
                        if thread < 16:
                            own = contact_nodes[thread]
                            unique = own >= 0
                            for other in T.serial(16):
                                if contact_nodes[other] == own:
                                    if other < thread:
                                        unique = False
                                    diagonal += contact_diagonal[other]
                                    for a in T.unroll(3):
                                        for b in T.unroll(3):
                                            combined[a, b] += contact_jacobian[
                                                other, a, b
                                            ]
                            if own >= self.grid.layout[0] and own < self.grid.layout[1]:
                                diagonal = combined[0, 0] * combined[0, 0]
                        T.sync_threads()
                        scan = T.alloc_local((2,), "int32")
                        block_scan(T.int32(unique), contact_scan, scan, thread, 32)
                        if unique:
                            contact_order[scan[0]] = thread
                            contact_diagonal[thread] = diagonal
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    contact_jacobian[thread, a, b] = combined[a, b]
                        if thread == 0:
                            contact_count[0] = scan[1]
                        T.sync_threads()
                        count = contact_count[0]
                        for pair_index in T.serial(thread, count * count, step=32):
                            left = contact_order[pair_index // count]
                            right = contact_order[pair_index % count]
                            row, column = contact_nodes[left], contact_nodes[right]
                            if row < self.grid.layout[1] and row <= column:
                                at = find_column(
                                    self.data.metadata,
                                    self.data.rows[4 * row],
                                    self.data.rows[4 * row + 1],
                                    column,
                                )
                                if (
                                    at < self.data.rows[4 * row + 1]
                                    and self.data.metadata[at, 0] == column
                                ):
                                    for a in T.unroll(3):
                                        for b in T.unroll(3):
                                            value = T.alloc_var("float32", init=0)
                                            if column < self.grid.layout[1]:
                                                value = (
                                                    contact_jacobian[left, 0, 0]
                                                    * contact_stiffness[a, b]
                                                    * contact_jacobian[right, 0, 0]
                                                )
                                            else:
                                                for k in T.unroll(3):
                                                    value += (
                                                        contact_jacobian[left, 0, 0]
                                                        * contact_stiffness[a, k]
                                                        * contact_jacobian[right, k, b]
                                                    )
                                            T.atomic_add(
                                                self.data.coefficients[9 * at + 3 * a + b],
                                                value,
                                            )
                                else:
                                    T.atomic_or(self.data.diagnostic[0, 0], 1)
                                    T.atomic_or(self.mpm.status[0], 2048)
                        if thread < count:
                            index = contact_order[thread]
                            row = contact_nodes[index]
                            if row < self.grid.layout[1]:
                                for a in T.unroll(3):
                                    force = T.alloc_var("float32", init=0)
                                    for k in T.unroll(3):
                                        force += (
                                            contact_jacobian[index, k, a]
                                            * contact_force[k]
                                        )
                                    T.atomic_add(self.data.rhs[3 * row + a], force)
                                    for b in T.unroll(3):
                                        T.atomic_add(
                                            self.data.inverse[3 * row + a, 3 + b],
                                            contact_diagonal[index]
                                            * contact_stiffness[a, b],
                                        )
                        T.sync_threads()


globals().update(export_methods(MPMAssemblyAlgo))
