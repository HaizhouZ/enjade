"""MPM particle/material state and transfer operators for the retained coupling."""

from __future__ import annotations


from functools import partialmethod

import tilelang.language.common as T
from vertex_lab.model.particles import (
    MPMAlgo as MPMRuntime, MPMEmbeddingAlgo as MPMEmbeddingRuntime,
    MPMSettings,
)
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.math import determinant
from vertex_lab.common.views import local_arrays













class MPMEmbeddingAlgo(MPMEmbeddingRuntime):
    """Persistent surface-to-grid interpolation data."""



    @variants(
        (),
        state=lambda owner: owner.__init__(T.dynamic("count"), native=True),
        bind=True,
    )
    def embedding(self):
        with T.Kernel(T.ceildiv(self.positions.shape[0], 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                sample = _block * 128 + _lane
                if sample < self.positions.shape[0]:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    axis = T.alloc_var("int32", init=0)
                    distance = T.alloc_var("float32", init=1)
                    valid = T.alloc_var("bool", init=True)
                    for k in T.unroll(3):
                        base[k] = T.int32(
                            T.floor(
                                self.positions[sample, k] / self.settings.spacing
                            )
                        )
                        frac[k] = (
                            self.positions[sample, k] / self.settings.spacing
                            - base[k]
                        )
                        gap = T.min(frac[k], 1 - frac[k])
                        if gap < distance:
                            axis = k
                            distance = gap
                        valid = (
                            valid
                            & (base[k] >= 0)
                            & (base[k] + 1 < self.settings.nodes)
                        )
                    if not valid:
                        T.atomic_or(self.status[0], 32)
                    for corner in T.unroll(4):
                        node = T.alloc_var("int32", init=0)
                        weight = T.alloc_var("float32", init=1)
                        tangent = T.alloc_var("int32", init=0)
                        for k in T.unroll(3):
                            bit = T.alloc_var("int32", init=0)
                            if k == axis:
                                bit = T.int32(frac[k] > 0.5)
                            else:
                                bit = T.if_then_else(
                                    tangent == 0, corner // 2, corner % 2
                                )
                                weight *= T.if_then_else(bit == 0, 1 - frac[k], frac[k])
                                tangent += 1
                            node = node * self.settings.nodes + base[k] + bit
                        self.ids[sample, corner] = T.if_then_else(valid, node, 0)
                        self.weights[sample, corner] = T.if_then_else(
                            valid, weight, 0.0
                        )


class MPMAlgo(MPMRuntime):
    """Particles in SI units; no standalone grid integrator.

    The joint BSR solver owns integration and contact. Device execution encloses
    particle transfers, material history and the complete coupled solve.
    """

    _aot_prune_unused = True

    def _native(self, particle_contacts=False, *, preparation=False):
        n, cells, nodes = T.dynamic("n cells nodes")
        self.allocate_particles(n, cells, nodes, native=True)
        self.x = T.Tensor((n, 3), "float32")
        self.v = T.Tensor((n, 3), "float32")
        self.volume = T.Tensor((n,), "float32")
        self.raw_material = T.Tensor((4,), "float64")
        self.determinant = T.Tensor((n,), "float32")
        self.settings = MPMSettings(
            nodes=Var("nn", "int32"),
            spacing=Var("h", "float64" if preparation else "float32"),
            dt=Var("dt", "float32"),
            boundary=Var("boundary", "int32"),
            gravity=(
                Var("gravity0", "float32"),
                Var("gravity1", "float32"),
                Var("gravity2", "float32"),
            ),
            _validate=False,
        )
        if particle_contacts:
            self.embedding_state = MPMEmbeddingAlgo.__new__(MPMEmbeddingAlgo)
            self.embedding_state.positions = T.Tensor((n, 3), "float32")

    @partialmethod
    @T.macro
    def eig3(self, A, U):
        for i in T.unroll(3):
            for j in T.unroll(3):
                U[i, j] = T.float32(i == j)
        for sweep in T.serial(8):
            for pair in T.unroll(3):
                p = 0 if pair < 2 else 1
                q = 1 if pair == 0 else 2
                if T.abs(A[p, q]) > 1e-7 * (1 + T.abs(A[p, p]) + T.abs(A[q, q])):
                    theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                    t = T.copysign(
                        1.0 / (T.abs(theta) + T.sqrt(1 + theta * theta)), theta
                    )
                    c = 1 / T.sqrt(1 + t * t)
                    s = t * c
                    apq = A[p, q]
                    A[p, p] -= t * apq
                    A[q, q] += t * apq
                    A[p, q] = 0
                    A[q, p] = 0
                    for k in T.unroll(3):
                        if k != p and k != q:
                            ap = A[k, p]
                            aq = A[k, q]
                            A[k, p] = c * ap - s * aq
                            A[p, k] = A[k, p]
                            A[k, q] = s * ap + c * aq
                            A[q, k] = A[k, q]
                        up = U[k, p]
                        uq = U[k, q]
                        U[k, p] = c * up - s * uq
                        U[k, q] = s * up + c * uq

    @partialmethod
    @T.macro
    def particle_cell(self, particle, base, fraction):
        for k in T.unroll(3):
            coordinate = self.x[particle, k] / self.settings.spacing - 0.5
            base[k] = T.Cast("int32", T.floor(coordinate))
            fraction[k] = coordinate - base[k]

    @variants((), state=lambda owner: owner._native(), bind=True)
    def relax_material(self):
        with T.Kernel(T.ceildiv(self.F.shape[0], 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                p = _block * 128 + _lane
                if p < self.F.shape[0]:
                    f, B, U = local_arrays(3, (3, 3))
                    e, tau = local_arrays(2)
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = self.F[p, 3 * i + j]
                    J = determinant(f)
                    if J > 0 and J < 1e10:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                B[i, j] = 0
                                for k in T.unroll(3):
                                    B[i, j] += f[i, k] * f[j, k]
                        self.eig3(B, U)
                        mean = T.log(J) / 3
                        for i in T.unroll(3):
                            e[i] = 0.5 * T.log(T.max(B[i, i], 1e-20))
                        lo = T.alloc_var("float32", init=0)
                        hi = T.alloc_var("float32", init=1)
                        a = T.alloc_var("float32", init=0)
                        if mean < 0:
                            for it in T.serial(25):
                                a = T.if_then_else(it == 0, 1.0, 0.5 * (lo + hi))
                                for i in T.unroll(3):
                                    tau[i] = (
                                        self.parameters[0]
                                        * (T.exp(2 * (mean + a * (e[i] - mean))) - 1)
                                        + self.parameters[1] * 3 * mean
                                    )
                                tm = (tau[0] + tau[1] + tau[2]) / 3
                                norm = T.sqrt(
                                    (tau[0] - tm) * (tau[0] - tm)
                                    + (tau[1] - tm) * (tau[1] - tm)
                                    + (tau[2] - tm) * (tau[2] - tm)
                                )
                                if norm + self.parameters[2] * 3 * tm <= 0:
                                    lo = a
                                else:
                                    hi = a
                            a = lo
                        else:
                            a = 0
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                value = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    scale = T.exp(
                                        T.if_then_else(
                                            mean < 0, mean + a * (e[k] - mean), 0.0
                                        )
                                        - e[k]
                                    )
                                    for row in T.unroll(3):
                                        value += U[i, k] * scale * U[row, k] * f[row, j]
                                self.F[p, 3 * i + j] = value
                        if mean >= 0:
                            self.plastic_volume[p] *= J
                    else:
                        T.atomic_or(self.status[0], 4)

    @variants((), state=lambda owner: owner._native(), bind=True)
    def unload_particles(self):
        with T.Kernel(T.ceildiv(self.x.shape[0], 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                p = _block * 128 + _lane
                if p < self.x.shape[0]:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    f, tau = local_arrays(2, (3, 3))
                    self.particle_cell(p, base, frac)
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = self.F[p, 3 * i + j]
                    J = determinant(f)
                    valid = T.alloc_var("bool", init=(J > 0) & (J < 1e10))
                    for k in T.unroll(3):
                        valid = (
                            valid
                            & (base[k] >= 0)
                            & (base[k] + 1 < (self.settings.nodes - 1))
                        )
                    if valid:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                tau[i, j] = T.if_then_else(
                                    i == j,
                                    self.parameters[1] * T.log(J) - self.parameters[0],
                                    0.0,
                                )
                                for k in T.unroll(3):
                                    tau[i, j] += self.parameters[0] * f[i, k] * f[j, k]
                        for corner in T.unroll(8):
                            bits = T.alloc_local((3,), "int32")
                            bits[0], bits[1], bits[2] = (
                                corner // 4,
                                corner // 2 % 2,
                                corner % 2,
                            )
                            w = T.alloc_var("float32", init=1.0)
                            d = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                w *= T.if_then_else(bits[k] == 0, 1 - frac[k], frac[k])
                                d[k] = (
                                    base[k] + bits[k] + 0.5
                                ) * self.settings.spacing - self.x[p, k]
                            c = (
                                (
                                    (base[0] + bits[0]) * (self.settings.nodes - 1)
                                    + base[1]
                                    + bits[1]
                                )
                                * (self.settings.nodes - 1)
                                + base[2]
                                + bits[2]
                            )
                            T.atomic_add(self.centers[c, 0], w * self.mass[p])
                            T.atomic_add(self.centers[c, 1], w * self.volume[p])
                            for i in T.unroll(3):
                                velocity = T.alloc_var("float32", init=self.v[p, i])
                                for j in T.unroll(3):
                                    velocity += self.G[p, 3 * i + j] * d[j]
                                    T.atomic_add(
                                        self.centers[c, 5 + 3 * i + j],
                                        w * self.mass[p] * self.G[p, 3 * i + j],
                                    )
                                    T.atomic_add(
                                        self.centers[c, 14 + 3 * i + j],
                                        w * self.volume[p] * tau[i, j],
                                    )
                                T.atomic_add(
                                    self.centers[c, 2 + i],
                                    w * self.mass[p] * velocity,
                                )
                    else:
                        T.atomic_or(self.status[0], 1)

    @variants((), state=lambda owner: owner._native(), bind=True)
    def update_centers(self):
        with T.Kernel(T.ceildiv(self.centers.shape[0], 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                c = _block * 128 + _lane
                if c < self.centers.shape[0]:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            self.stretch[c, 3 * i + j] = T.float32(i == j)
                    if self.centers[c, 0] > 0:
                        for k in T.unroll(12):
                            self.centers[c, 2 + k] /= self.centers[c, 0]
                        if self.parameters[0] == 0:
                            mean_stress = (
                                self.centers[c, 14]
                                + self.centers[c, 18]
                                + self.centers[c, 22]
                            ) / (3 * self.centers[c, 1])
                            stretch = T.exp(mean_stress / (3 * self.parameters[1]))
                            for k in T.unroll(3):
                                self.stretch[c, 4 * k] = stretch
                        else:
                            A, U = local_arrays(2, (3, 3))
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    A[i, j] = (
                                        self.centers[c, 14 + 3 * i + j]
                                        / self.centers[c, 1]
                                    )
                            self.eig3(A, U)
                            high = T.alloc_var(
                                "float32",
                                init=T.min(A[0, 0], T.min(A[1, 1], A[2, 2]))
                                + self.parameters[0],
                            )
                            low = T.alloc_var(
                                "float32",
                                init=-T.max(
                                    T.abs(A[0, 0]),
                                    T.max(T.abs(A[1, 1]), T.abs(A[2, 2])),
                                )
                                - self.parameters[0]
                                - self.parameters[1],
                            )
                            z = T.alloc_var("float32", init=0.0)
                            for iteration in T.serial(40):
                                z = (low + high) * 0.5
                                value = T.alloc_var(
                                    "float32", init=-2 * z / self.parameters[1]
                                )
                                for k in T.unroll(3):
                                    value += T.log(
                                        T.max(
                                            (A[k, k] + self.parameters[0] - z)
                                            / self.parameters[0],
                                            1e-30,
                                        )
                                    )
                                if value > 0:
                                    low = z
                                else:
                                    high = z
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    value = T.alloc_var("float32", init=0.0)
                                    for k in T.unroll(3):
                                        value += (
                                            U[i, k]
                                            * T.sqrt(
                                                T.max(
                                                    (A[k, k] + self.parameters[0] - z)
                                                    / self.parameters[0],
                                                    1e-30,
                                                )
                                            )
                                            * U[j, k]
                                        )
                                    self.stretch[c, 3 * i + j] = value

    @variants((), state=lambda owner: owner._native(), bind=True)
    def update_nodes(self):
        nc = self.settings.nodes - 1
        with T.Kernel(T.ceildiv(self.grid_mass.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < self.grid_mass.shape[0]:
                    x, y, z = (
                        node // (self.settings.nodes * self.settings.nodes),
                        node // self.settings.nodes % self.settings.nodes,
                        node % self.settings.nodes,
                    )
                    mass = T.alloc_var("float32", init=0.0)
                    momentum = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        momentum[i] = 0
                    for corner in T.unroll(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        cx, cy, cz = x - bx, y - by, z - bz
                        if (
                            cx >= 0
                            and cy >= 0
                            and cz >= 0
                            and cx < nc
                            and cy < nc
                            and cz < nc
                        ):
                            c = (cx * nc + cy) * nc + cz
                            mass += self.centers[c, 0] / 8
                            for i in T.unroll(3):
                                speed = self.centers[
                                    c, 2 + i
                                ] + self.settings.spacing * (
                                    self.centers[c, 5 + 3 * i] * (bx - 0.5)
                                    + self.centers[c, 6 + 3 * i] * (by - 0.5)
                                    + self.centers[c, 7 + 3 * i] * (bz - 0.5)
                                )
                                momentum[i] += self.centers[c, 0] * speed / 8
                    self.grid_mass[node] = mass
                    fixed = (
                        x < self.settings.boundary
                        or y < self.settings.boundary
                        or z < self.settings.boundary
                        or x >= self.settings.nodes - self.settings.boundary
                        or y >= self.settings.nodes - self.settings.boundary
                        or z >= self.settings.nodes - self.settings.boundary
                    )
                    for i in T.unroll(3):
                        speed = T.if_then_else(
                            mass > 0,
                            momentum[i] / T.max(mass, 1e-30)
                            + self.settings.dt
                            * T.if_then_else(
                                i == 0,
                                self.settings.gravity[0],
                                T.if_then_else(
                                    i == 1,
                                    self.settings.gravity[1],
                                    self.settings.gravity[2],
                                ),
                            ),
                            0.0,
                        )
                        self.target[node, i] = speed
                        self.grid_v[node, i] = T.if_then_else(fixed, 0.0, speed)

    @variants((), state=lambda owner: owner._native(), bind=True)
    def load_grid_centers(self):
        nc = self.settings.nodes - 1
        with T.Kernel(T.ceildiv(self.loaded.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < self.loaded.shape[0]:
                    x, y, z = c // (nc * nc), c // nc % nc, c % nc
                    for k in T.unroll(12):
                        self.loaded[c, k] = 0
                    for corner in T.unroll(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        node = (
                            ((x + bx) * self.settings.nodes + y + by)
                            * self.settings.nodes
                            + z
                            + bz
                        )
                        for i in T.unroll(3):
                            self.loaded[c, i] += self.grid_v[node, i] / 8
                            self.loaded[c, 3 + 3 * i] += (
                                self.grid_v[node, i]
                                * (2 * bx - 1)
                                / (4 * self.settings.spacing)
                            )
                            self.loaded[c, 4 + 3 * i] += (
                                self.grid_v[node, i]
                                * (2 * by - 1)
                                / (4 * self.settings.spacing)
                            )
                            self.loaded[c, 5 + 3 * i] += (
                                self.grid_v[node, i]
                                * (2 * bz - 1)
                                / (4 * self.settings.spacing)
                            )

    @variants(
        (False, False),
        (True, False),
        (False, True),
        (True, True),
        state=lambda owner, volume_only, particle_contacts: owner._native(
            particle_contacts
        ),
        bind=True,
    )
    def load_particles(self, volume_only=False, particle_contacts=False):
        with T.Kernel(T.ceildiv(self.x.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < self.x.shape[0]:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    valid = T.alloc_var("int32", init=1)
                    self.particle_cell(p, base, frac)
                    for k in T.unroll(3):
                        if base[k] < 0 or base[k] + 1 >= (self.settings.nodes - 1):
                            valid = 0
                    if valid != 0:
                        values = T.alloc_local((12,), "float32")
                        newF = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(12):
                            values[k] = 0
                        for corner in T.unroll(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            c = (
                                (
                                    (base[0] + bx) * (self.settings.nodes - 1)
                                    + base[1]
                                    + by
                                )
                                * (self.settings.nodes - 1)
                                + base[2]
                                + bz
                            )
                            w = (
                                T.if_then_else(bx == 0, 1 - frac[0], frac[0])
                                * T.if_then_else(by == 0, 1 - frac[1], frac[1])
                                * T.if_then_else(bz == 0, 1 - frac[2], frac[2])
                            )
                            for k in T.unroll(12):
                                values[k] += w * self.loaded[c, k]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                newF[i, j] = self.F[p, 3 * i + j]
                                for k in T.unroll(3):
                                    newF[i, j] += (
                                        self.settings.dt
                                        * values[3 + 3 * i + k]
                                        * self.F[p, 3 * k + j]
                                    )
                        J = determinant(newF)
                        if J > 0 and J < 1e10:
                            for i in T.unroll(3):
                                if particle_contacts:
                                    self.v[p, i] = (
                                        self.embedding_state.positions[p, i]
                                        - self.x[p, i]
                                    ) / self.settings.dt
                                    self.x[p, i] = self.embedding_state.positions[p, i]
                                else:
                                    self.v[p, i] = values[i]
                                    self.x[p, i] += self.settings.dt * values[i]
                                if (
                                    self.x[p, i] < 0.5 * self.settings.spacing
                                    or self.x[p, i]
                                    >= ((self.settings.nodes - 1) - 0.5)
                                    * self.settings.spacing
                                ):
                                    T.atomic_or(self.status[0], 2)
                                for j in T.unroll(3):
                                    if volume_only:
                                        self.F[p, 3 * i + j] = T.if_then_else(
                                            i == j, T.pow(J, 1.0 / 3.0), 0.0
                                        )
                                    else:
                                        self.F[p, 3 * i + j] = newF[i, j]
                                    self.G[p, 3 * i + j] = values[3 + 3 * i + j]
                        else:
                            T.atomic_or(self.status[0], 4)
                    else:
                        T.atomic_or(self.status[0], 1)

    @variants(
        (0,),
        (1,),
        (2,),
        state=lambda owner, kind: owner._native(preparation=True),
        bind=True,
    )
    def initialize_material(self, kind=0):
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                young = self.raw_material[0]
                poisson = self.raw_material[1]
                density = self.raw_material[2]
                angle = self.raw_material[3]
                if kind == 1:
                    self.parameters[0], self.parameters[1] = 0, T.float32(young)
                else:
                    self.parameters[0] = T.float32(young / (2 * (1 + poisson)))
                    self.parameters[1] = T.float32(
                        young * poisson / ((1 + poisson) * (1 - 2 * poisson))
                    )
                sine = T.sin(angle * T.float64(3.141592653589793 / 180))
                self.parameters[2] = T.float32(
                    T.sqrt(T.float64(2 / 3)) * 2 * sine / (3 - sine)
                )
                h = self.settings.spacing
                self.parameters[3] = T.float32(density * h * h * h / 8)

    @variants(
        (False, False),
        (True, False),
        (True, True),
        state=lambda owner, report, plastic: owner._native(preparation=True),
        bind=True,
    )
    def update_particles(self, report=False, plastic=False):
        n = self.x.shape[0]
        if not report:
            h = self.settings.spacing
            nn = self.settings.nodes
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < n:
                valid = T.alloc_var("bool", init=True)
                if report:
                    f = T.alloc_local((3, 3), "float32")
                for k in T.unroll(3):
                    x = self.x[index, k]
                    valid = valid and T.isfinite(x) and T.isfinite(self.v[index, k])
                    if not report:
                        upper = T.nextafter(
                            T.float32((nn - T.float64(1.5)) * h),
                            -T.infinity("float32"),
                        )
                        valid = (
                            valid and x >= T.float32(T.float64(0.5) * h) and x <= upper
                        )
                    for j in T.unroll(3):
                        if report:
                            f[k, j] = self.F[index, 3 * k + j]
                            valid = valid and T.isfinite(f[k, j])
                        else:
                            self.F[index, 3 * k + j] = T.float32(k == j)
                            self.G[index, 3 * k + j] = 0
                if report:
                    value = T.alloc_var("float32", init=determinant(f))
                    if plastic:
                        value *= self.plastic_volume[index]
                    self.determinant[index] = value
                else:
                    volume = self.volume[index]
                    valid = valid and T.isfinite(volume) and volume > 0
                    self.mass[index] = volume * T.float32(self.raw_material[2])
                if not valid:
                    T.atomic_or(self.status[0], 1024)





globals().update(export_methods(MPMAlgo, MPMEmbeddingAlgo))
