# ruff: noqa: E741
"""Explicit pressure-dependent sand relaxation of the elastic particle history."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.math import determinant
from vertex_lab.model.data import GridState, ParticleState


@variants(())
def relax_program():
    n = T.dynamic("n")

    dimensions = dict(n=n)

    @T.prim_func
    def main():
        particles = ParticleState.declare(
            dimensions,
            (
                "deformation",
                "plastic_volume",
                "status",
            ),
        )
        inputs = arguments(Material=T.Tensor((4,), "float32"))
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    f = T.alloc_local((3, 3), "float32")
                    B = T.alloc_local((3, 3), "float32")
                    U = T.alloc_local((3, 3), "float32")
                    e = T.alloc_local((3,), "float32")
                    tau = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = particles.deformation[p, 3 * i + j]
                    J = determinant(f)
                    if J > 0 and J < 1e10:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                B[i, j] = 0
                                for k in T.unroll(3):
                                    B[i, j] += f[i, k] * f[j, k]
                        eig3(B, U)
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
                                        inputs.Material[0]
                                        * (T.exp(2 * (mean + a * (e[i] - mean))) - 1)
                                        + inputs.Material[1] * 3 * mean
                                    )
                                tm = (tau[0] + tau[1] + tau[2]) / 3
                                norm = T.sqrt(
                                    (tau[0] - tm) * (tau[0] - tm)
                                    + (tau[1] - tm) * (tau[1] - tm)
                                    + (tau[2] - tm) * (tau[2] - tm)
                                )
                                if norm + inputs.Material[2] * 3 * tm <= 0:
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
                                particles.deformation[p, 3 * i + j] = value
                        if mean >= 0:
                            particles.plastic_volume[p] *= J
                    else:
                        T.atomic_or(particles.status[0], 4)

    return main


@T.macro
def eig3(A, U):
    for i in T.unroll(3):
        for j in T.unroll(3):
            U[i, j] = T.float32(i == j)
    for sweep in T.serial(8):
        for pair in T.unroll(3):
            p = 0 if pair < 2 else 1
            q = 1 if pair == 0 else 2
            if T.abs(A[p, q]) > 1e-7 * (1 + T.abs(A[p, p]) + T.abs(A[q, q])):
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = T.copysign(1.0 / (T.abs(theta) + T.sqrt(1 + theta * theta)), theta)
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


@variants(())
def unload_program():
    n = T.dynamic("n")
    cells = T.dynamic("cells")

    dimensions = dict(n=n, cells=cells)

    @T.prim_func
    def main():
        particles = ParticleState.declare(
            dimensions,
            (
                "positions",
                "velocity",
                "deformation",
                "gradient",
                "mass",
                "volume",
            ),
        )
        grid = GridState.declare(dimensions, ("centers",))
        particles2 = ParticleState.declare(dimensions, ("status",))
        inputs = arguments(nc=T.int32, h=T.float32, Material=T.Tensor((4,), "float32"))
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    f = T.alloc_local((3, 3), "float32")
                    tau = T.alloc_local((3, 3), "float32")
                    for k in T.unroll(3):
                        base[k] = T.Cast(
                            "int32", T.floor(particles.positions[p, k] / inputs.h - 0.5)
                        )
                        frac[k] = particles.positions[p, k] / inputs.h - 0.5 - base[k]
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = particles.deformation[p, 3 * i + j]
                    J = determinant(f)
                    valid = T.alloc_var("bool", init=(J > 0) & (J < 1e10))
                    for k in T.unroll(3):
                        valid = valid & (base[k] >= 0) & (base[k] + 1 < inputs.nc)
                    if valid:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                tau[i, j] = T.if_then_else(
                                    i == j,
                                    inputs.Material[1] * T.log(J) - inputs.Material[0],
                                    0.0,
                                )
                                for k in T.unroll(3):
                                    tau[i, j] += inputs.Material[0] * f[i, k] * f[j, k]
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
                                ) * inputs.h - particles.positions[p, k]
                            c = (
                                ((base[0] + bits[0]) * inputs.nc + base[1] + bits[1])
                                * inputs.nc
                                + base[2]
                                + bits[2]
                            )
                            T.atomic_add(grid.centers[c, 0], w * particles.mass[p])
                            T.atomic_add(grid.centers[c, 1], w * particles.volume[p])
                            for i in T.unroll(3):
                                velocity = T.alloc_var(
                                    "float32", init=particles.velocity[p, i]
                                )
                                for j in T.unroll(3):
                                    velocity += particles.gradient[p, 3 * i + j] * d[j]
                                    T.atomic_add(
                                        grid.centers[c, 5 + 3 * i + j],
                                        w
                                        * particles.mass[p]
                                        * particles.gradient[p, 3 * i + j],
                                    )
                                    T.atomic_add(
                                        grid.centers[c, 14 + 3 * i + j],
                                        w * particles.volume[p] * tau[i, j],
                                    )
                                T.atomic_add(
                                    grid.centers[c, 2 + i],
                                    w * particles.mass[p] * velocity,
                                )
                    else:
                        T.atomic_or(particles2.status[0], 1)

    return main


@variants(())
def centers_program():
    cells = T.dynamic("cells")

    dimensions = dict(cells=cells)

    @T.prim_func
    def main():
        grid = GridState.declare(
            dimensions,
            (
                "centers",
                "stress",
            ),
        )
        particles = ParticleState.declare(dimensions, ("status",))  # noqa: F841 - ABI input
        inputs = arguments(Material=T.Tensor((4,), "float32"))
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            grid.stress[c, 3 * i + j] = T.float32(i == j)
                    if grid.centers[c, 0] > 0:
                        for k in T.unroll(12):
                            grid.centers[c, 2 + k] /= grid.centers[c, 0]
                        if inputs.Material[0] == 0:
                            mean_stress = (
                                grid.centers[c, 14]
                                + grid.centers[c, 18]
                                + grid.centers[c, 22]
                            ) / (3 * grid.centers[c, 1])
                            stretch = T.exp(mean_stress / (3 * inputs.Material[1]))
                            for k in T.unroll(3):
                                grid.stress[c, 4 * k] = stretch
                        else:
                            A = T.alloc_local((3, 3), "float32")
                            U = T.alloc_local((3, 3), "float32")
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    A[i, j] = (
                                        grid.centers[c, 14 + 3 * i + j]
                                        / grid.centers[c, 1]
                                    )
                            eig3(A, U)
                            high = T.alloc_var(
                                "float32",
                                init=T.min(A[0, 0], T.min(A[1, 1], A[2, 2]))
                                + inputs.Material[0],
                            )
                            low = T.alloc_var(
                                "float32",
                                init=-T.max(
                                    T.abs(A[0, 0]),
                                    T.max(T.abs(A[1, 1]), T.abs(A[2, 2])),
                                )
                                - inputs.Material[0]
                                - inputs.Material[1],
                            )
                            z = T.alloc_var("float32", init=0.0)
                            for iteration in T.serial(40):
                                z = (low + high) * 0.5
                                value = T.alloc_var(
                                    "float32", init=-2 * z / inputs.Material[1]
                                )
                                for k in T.unroll(3):
                                    value += T.log(
                                        T.max(
                                            (A[k, k] + inputs.Material[0] - z)
                                            / inputs.Material[0],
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
                                                    (A[k, k] + inputs.Material[0] - z)
                                                    / inputs.Material[0],
                                                    1e-30,
                                                )
                                            )
                                            * U[j, k]
                                        )
                                    grid.stress[c, 3 * i + j] = value

    return main


@variants(())
def nodes_program():
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")

    dimensions = dict(cells=cells, nodes=nodes)

    @T.prim_func
    def main():
        grid = GridState.declare(
            dimensions,
            (
                "centers",
                "mass",
                "target",
                "velocity",
            ),
        )
        inputs = arguments(
            nn=T.int32,
            h=T.float32,
            dt=T.float32,
            gravity0=T.float32,
            gravity1=T.float32,
            gravity2=T.float32,
            boundary=T.int32,
        )
        nc = inputs.nn - 1
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < nodes:
                    x, y, z = (
                        node // (inputs.nn * inputs.nn),
                        node // inputs.nn % inputs.nn,
                        node % inputs.nn,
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
                            mass += grid.centers[c, 0] / 8
                            for i in T.unroll(3):
                                speed = grid.centers[c, 2 + i] + inputs.h * (
                                    grid.centers[c, 5 + 3 * i] * (bx - 0.5)
                                    + grid.centers[c, 6 + 3 * i] * (by - 0.5)
                                    + grid.centers[c, 7 + 3 * i] * (bz - 0.5)
                                )
                                momentum[i] += grid.centers[c, 0] * speed / 8
                    grid.mass[node] = mass
                    fixed = (
                        x < inputs.boundary
                        or y < inputs.boundary
                        or z < inputs.boundary
                        or x >= inputs.nn - inputs.boundary
                        or y >= inputs.nn - inputs.boundary
                        or z >= inputs.nn - inputs.boundary
                    )
                    for i in T.unroll(3):
                        speed = T.if_then_else(
                            mass > 0,
                            momentum[i] / T.max(mass, 1e-30)
                            + inputs.dt
                            * T.if_then_else(
                                i == 0,
                                inputs.gravity0,
                                T.if_then_else(
                                    i == 1, inputs.gravity1, inputs.gravity2
                                ),
                            ),
                            0.0,
                        )
                        grid.target[node, i] = speed
                        grid.velocity[node, i] = T.if_then_else(fixed, 0.0, speed)

    return main


@variants(())
def load_centers_program():
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")

    dimensions = dict(nodes=nodes, cells=cells)

    @T.prim_func
    def main():
        grid = GridState.declare(
            dimensions,
            (
                "velocity",
                "center_velocity",
            ),
        )
        inputs = arguments(nn=T.int32, h=T.float32)
        nc = inputs.nn - 1
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells:
                    x, y, z = c // (nc * nc), c // nc % nc, c % nc
                    for k in T.unroll(12):
                        grid.center_velocity[c, k] = 0
                    for corner in T.unroll(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        node = ((x + bx) * inputs.nn + y + by) * inputs.nn + z + bz
                        for i in T.unroll(3):
                            grid.center_velocity[c, i] += grid.velocity[node, i] / 8
                            grid.center_velocity[c, 3 + 3 * i] += (
                                grid.velocity[node, i] * (2 * bx - 1) / (4 * inputs.h)
                            )
                            grid.center_velocity[c, 4 + 3 * i] += (
                                grid.velocity[node, i] * (2 * by - 1) / (4 * inputs.h)
                            )
                            grid.center_velocity[c, 5 + 3 * i] += (
                                grid.velocity[node, i] * (2 * bz - 1) / (4 * inputs.h)
                            )

    return main


@variants((False, False), (True, False), (False, True), (True, True))
def load_program(volume_only=False, particle_contacts=False):
    n = T.dynamic("n")
    cells = T.dynamic("cells")

    dimensions = dict(n=n, cells=cells)

    @T.prim_func
    def main():
        particles = ParticleState.declare(
            dimensions,
            (
                "positions",
                "velocity",
                "deformation",
                "gradient",
            ),
        )
        grid = GridState.declare(dimensions, ("center_velocity",))
        particles2 = ParticleState.declare(dimensions, ("status",))
        if particle_contacts:
            contact = arguments(Accepted=T.Tensor((n, 3), "float32"))
        inputs = arguments(nc=T.int32, h=T.float32, dt=T.float32)
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    valid = T.alloc_var("int32", init=1)
                    for k in T.unroll(3):
                        base[k] = T.Cast(
                            "int32", T.floor(particles.positions[p, k] / inputs.h - 0.5)
                        )
                        frac[k] = particles.positions[p, k] / inputs.h - 0.5 - base[k]
                        if base[k] < 0 or base[k] + 1 >= inputs.nc:
                            valid = 0
                    if valid != 0:
                        values = T.alloc_local((12,), "float32")
                        newF = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(12):
                            values[k] = 0
                        for corner in T.unroll(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            c = (
                                ((base[0] + bx) * inputs.nc + base[1] + by) * inputs.nc
                                + base[2]
                                + bz
                            )
                            w = (
                                T.if_then_else(bx == 0, 1 - frac[0], frac[0])
                                * T.if_then_else(by == 0, 1 - frac[1], frac[1])
                                * T.if_then_else(bz == 0, 1 - frac[2], frac[2])
                            )
                            for k in T.unroll(12):
                                values[k] += w * grid.center_velocity[c, k]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                newF[i, j] = particles.deformation[p, 3 * i + j]
                                for k in T.unroll(3):
                                    newF[i, j] += (
                                        inputs.dt
                                        * values[3 + 3 * i + k]
                                        * particles.deformation[p, 3 * k + j]
                                    )
                        J = determinant(newF)
                        if J > 0 and J < 1e10:
                            for i in T.unroll(3):
                                if particle_contacts:
                                    particles.velocity[p, i] = (
                                        contact.Accepted[p, i]
                                        - particles.positions[p, i]
                                    ) / inputs.dt
                                    particles.positions[p, i] = contact.Accepted[p, i]
                                else:
                                    particles.velocity[p, i] = values[i]
                                    particles.positions[p, i] += inputs.dt * values[i]
                                if (
                                    particles.positions[p, i] < 0.5 * inputs.h
                                    or particles.positions[p, i]
                                    >= (inputs.nc - 0.5) * inputs.h
                                ):
                                    T.atomic_or(particles2.status[0], 2)
                                for j in T.unroll(3):
                                    if volume_only:
                                        particles.deformation[p, 3 * i + j] = (
                                            T.if_then_else(
                                                i == j, T.pow(J, 1.0 / 3.0), 0.0
                                            )
                                        )
                                    else:
                                        particles.deformation[p, 3 * i + j] = newF[i, j]
                                    particles.gradient[p, 3 * i + j] = values[
                                        3 + 3 * i + j
                                    ]
                        else:
                            T.atomic_or(particles2.status[0], 4)
                    else:
                        T.atomic_or(particles2.status[0], 1)

    return main
