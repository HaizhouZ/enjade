"""Device grid compaction, embedding incidence and accepted-state transfers."""

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import determinant
from vertex_lab.model.mpm_data import MpmGrid, dimensions, parameters


@T.macro
def coordinate(node, axis, nn):
    return T.if_then_else(
        axis == 0,
        node // (nn * nn),
        T.if_then_else(axis == 1, node // nn % nn, node % nn),
    )


@T.macro
def free_node(node, nn, boundary):
    return (
        node >= 0
        and node // (nn * nn) >= boundary
        and node // nn % nn >= boundary
        and node % nn >= boundary
        and node // (nn * nn) < nn - boundary
        and node // nn % nn < nn - boundary
        and node % nn < nn - boundary
    )


@T.macro
def lift_solution(s, index):
    if index < s.solver_displacement.shape[0]:
        for k in T.unroll(3):
            value = T.alloc_var("float32", init=0)
            if index < s.layout[0]:
                value = s.solution[3 * index + k]
            elif index >= s.grid_ids.shape[0] + s.mapped.shape[0]:
                node = s.layout[0] + index - s.grid_ids.shape[0] - s.mapped.shape[0]
                value = s.solution[3 * node + k]
            elif index >= s.grid_ids.shape[0]:
                point = index - s.grid_ids.shape[0]
                for part in T.serial(4):
                    node = s.mapped[point, part]
                    if node >= 0:
                        value += s.weights[point, part] * s.solution[3 * node + k]
            s.solver_displacement[index, k, 0] = value
            if index < s.solver_displacement.shape[0] - (s.layout[2] - s.layout[1]):
                s.displacement[index, k] = value


@variants(("flags",), ("compact",), ("embedding",), ("expand",), ("lift",), ("status",))
def grid_program(mode):
    d = dimensions()
    fields = {
        "status": "status counts",
        "flags": "mass flags grid_ids",
        "compact": "mass prefix grid_map grid_ids status counts layout",
        "embedding": "ids weights grid_map mapped keys embedding_counts",
        "expand": "positions displacement grid_map full_positions full_displacement",
        "lift": "mapped weights displacement solver_displacement grid_ids layout solution",
    }[mode].split()

    @T.prim_func
    def main():
        s = MpmGrid.declare(d, fields)
        p = parameters()
        extra = arguments(fem=T.int32, bodies=T.int32) if mode == "compact" else None
        count = 4 * d["surface"] if mode == "embedding" else d["grid_n"]
        if mode == "lift":
            count = d["geometry_nodes"]
        elif mode == "status":
            count = 1
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if mode == "status":
                if index == 0 and s.status[0] != 0:
                    T.atomic_or(s.counts[0, 2], 32)
            elif mode == "flags":
                if index < d["grid_n"]:
                    s.flags[index + 1] = T.int32(s.mass[index] > 0)
                    if index == 0:
                        s.flags[0] = 0
                    if index < d["grid_capacity"]:
                        s.grid_ids[index] = -1
            elif mode == "compact":
                if index < d["grid_n"]:
                    rank = s.prefix[index]
                    live = s.mass[index] > 0 and rank < d["grid_capacity"]
                    s.grid_map[index] = T.if_then_else(live, rank, -1)
                    if live:
                        s.grid_ids[rank] = index
                    if index == 0:
                        active = T.min(s.prefix[d["grid_n"]], d["grid_capacity"])
                        s.layout[0] = active
                        s.layout[1] = active + extra.fem
                        s.layout[2] = active + extra.fem + 2 * extra.bodies
                    if index == 0 and s.prefix[d["grid_n"]] > d["grid_capacity"]:
                        T.atomic_or(s.status[0], 512)
                        T.atomic_or(s.counts[0, 2], 64)
            elif mode == "embedding":
                if index < 4 * d["surface"]:
                    point, part = index // 4, index % 4
                    node = s.grid_map[s.ids[point, part]]
                    node = T.if_then_else(s.weights[point, part] != 0, node, -1)
                    s.mapped[point, part] = node
                    s.keys[index, 0] = T.uint32(node)
                    if node >= 0:
                        T.atomic_add(s.embedding_counts[node + 1], 1)
            elif mode == "expand":
                if index < d["grid_n"]:
                    node = s.grid_map[index]
                    for k in T.unroll(3):
                        s.full_positions[index, k] = T.if_then_else(
                            node >= 0,
                            s.positions[node, k],
                            p.h * coordinate(index, k, p.nn),
                        )
                        s.full_displacement[index, k] = T.if_then_else(
                            node >= 0, s.displacement[node, k], 0.0
                        )
            else:
                lift_solution(s, index)

    return main


@variants((False,), (True,))
def state_program(finish=False):
    d = dimensions()

    @T.prim_func
    def main():
        s = MpmGrid.declare(
            d,
            (
                "integers scalars positions velocity target mass grid_ids grid_map "
                "grid_velocity grid_target ids weights initial status counts"
            ).split(),
        )
        p = parameters()
        gravity = arguments(g0=T.float32, g1=T.float32, g2=T.float32)
        with T.Kernel(
            T.ceildiv(T.max(d["grid_n"], d["surface"]), 128), threads=128
        ) as block:
            index = block * 128 + T.get_thread_binding()
            if finish:
                if index < d["grid_n"]:
                    node = s.grid_map[index]
                    for k in T.unroll(3):
                        s.grid_velocity[index, k] = T.if_then_else(
                            node >= 0,
                            (s.positions[node, k] - p.h * coordinate(index, k, p.nn))
                            / p.dt,
                            0.0,
                        )
                if index < d["surface"]:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(4):
                            grid = s.ids[index, part]
                            node = s.grid_map[grid]
                            if node >= 0:
                                value += s.weights[index, part] * (
                                    s.positions[node, k]
                                    - p.h * coordinate(grid, k, p.nn)
                                )
                        if (
                            T.abs(
                                s.positions[d["grid_capacity"] + index, k]
                                - s.initial[index, k]
                                - value
                            )
                            > 2e-5 * p.h
                        ):
                            T.atomic_or(s.status[0], 128)
                if index == 0 and s.counts[0, 2] != 0:
                    T.atomic_or(s.status[0], 256)
            else:
                if index < d["grid_capacity"]:
                    grid = s.grid_ids[index]
                    live = free_node(grid, p.nn, p.boundary)
                    s.integers[s.integers[Field.particle_flags] + index] = T.int32(live)
                    s.scalars[s.integers[Field.particle_mass] + index] = T.if_then_else(
                        grid >= 0, s.mass[grid], 0.0
                    )
                    for k in T.unroll(3):
                        value = T.if_then_else(
                            grid >= 0, p.h * coordinate(grid, k, p.nn), 0.0
                        )
                        g = T.if_then_else(
                            k == 0,
                            gravity.g0,
                            T.if_then_else(k == 1, gravity.g1, gravity.g2),
                        )
                        s.positions[index, k], s.target[index, k] = value, value
                        s.velocity[index, k] = T.if_then_else(
                            live, s.grid_target[grid, k] - p.dt * g, 0.0
                        )
                if index < d["surface"]:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(4):
                            grid = s.ids[index, part]
                            if free_node(grid, p.nn, p.boundary) and s.mass[grid] > 0:
                                value += s.weights[index, part] * s.grid_target[grid, k]
                        vertex = d["grid_capacity"] + index
                        s.initial[index, k] = s.positions[vertex, k]
                        g = T.if_then_else(
                            k == 0,
                            gravity.g0,
                            T.if_then_else(k == 1, gravity.g1, gravity.g2),
                        )
                        s.velocity[vertex, k] = value - p.dt * g

    return main


@variants(("counts",), ("inspect",), ("split",))
def surface_program(mode):
    from vertex_lab.model.mpm_data import MpmSurface

    d = dict(
        zip(
            ("vertices triangles edges output_vertices output_triangles").split(),
            T.dynamic("vertices triangles edges output_vertices output_triangles"),
        )
    )

    @T.prim_func
    def main():
        s = MpmSurface.declare(d)
        p = arguments(spacing=T.float32)
        count = {
            "counts": 3 * d["triangles"],
            "inspect": d["edges"],
            "split": T.max(d["output_vertices"], d["output_triangles"]),
        }[mode]
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if mode == "counts":
                if index < 3 * d["triangles"]:
                    T.atomic_add(s.counts[s.inverse[index]], 1)
            elif mode == "inspect":
                if index < d["edges"]:
                    representative = s.representatives[index]
                    a, b = (
                        T.int32(s.keys[representative, 0]),
                        T.int32(s.keys[representative, 1]),
                    )
                    distance = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        difference = s.positions[a, k] - s.positions[b, k]
                        distance += difference * difference
                    if distance > p.spacing * p.spacing * (1 + 2e-6):
                        T.atomic_or(s.metadata[1], 1)
                    if s.counts[index] != 2:
                        T.atomic_or(s.metadata[2], 1)
            else:
                if index < d["output_vertices"]:
                    if index < d["vertices"]:
                        for k in T.unroll(3):
                            s.output_positions[index, k] = s.positions[index, k]
                    else:
                        representative = s.representatives[index - d["vertices"]]
                        a, b = (
                            T.int32(s.keys[representative, 0]),
                            T.int32(s.keys[representative, 1]),
                        )
                        for k in T.unroll(3):
                            s.output_positions[index, k] = 0.5 * (
                                s.positions[a, k] + s.positions[b, k]
                            )
                if index < d["output_triangles"]:
                    triangle, part = index // 4, index % 4
                    a, b, c = (
                        s.triangles[triangle, 0],
                        s.triangles[triangle, 1],
                        s.triangles[triangle, 2],
                    )
                    ab = d["vertices"] + s.inverse[3 * triangle]
                    bc = d["vertices"] + s.inverse[3 * triangle + 1]
                    ca = d["vertices"] + s.inverse[3 * triangle + 2]
                    s.output_triangles[index, 0] = T.if_then_else(
                        part == 0, a, T.if_then_else(part == 2, ca, ab)
                    )
                    s.output_triangles[index, 1] = T.if_then_else(
                        part == 0, ab, T.if_then_else(part == 1, b, bc)
                    )
                    s.output_triangles[index, 2] = T.if_then_else(
                        part == 0,
                        ca,
                        T.if_then_else(part == 1, bc, T.if_then_else(part == 2, c, ca)),
                    )

    return main


@variants(())
def material_program():
    @T.prim_func
    def main(
        Raw: T.Tensor((4,), "float64"),
        Values: T.Tensor((4,), "float32"),
        h: T.float64,
        kind: T.int32,
    ):
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                young, poisson, density, angle = Raw[0], Raw[1], Raw[2], Raw[3]
                if kind == 1:
                    Values[0], Values[1] = 0, T.float32(young)
                else:
                    Values[0] = T.float32(young / (2 * (1 + poisson)))
                    Values[1] = T.float32(
                        young * poisson / ((1 + poisson) * (1 - 2 * poisson))
                    )
                sine = T.sin(angle * T.float64(3.141592653589793 / 180))
                Values[2] = T.float32(T.sqrt(T.float64(2 / 3)) * 2 * sine / (3 - sine))
                Values[3] = T.float32(density * h * h * h / 8)

    return main


@variants((False,), (True,))
def particles_program(report=False):
    from vertex_lab.model.data import ParticleState

    n = T.dynamic("n")

    @T.prim_func
    def main():
        particles = ParticleState.declare(
            dict(n=n),
            (
                "positions",
                "velocity",
                "deformation",
                "gradient",
                "mass",
                "volume",
                "status",
            ),
        )
        inputs = arguments(
            Raw=T.Tensor((4,), "float64"),
            Plastic=T.Tensor((T.dynamic("plastic_n"),), "float32"),
            Determinant=T.Tensor((n,), "float32"),
            h=T.float64,
            nn=T.int32,
        )
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < n:
                valid = T.alloc_var("bool", init=True)
                f = T.alloc_local((3, 3), "float32")
                for k in T.unroll(3):
                    x = particles.positions[index, k]
                    valid = (
                        valid
                        and T.isfinite(x)
                        and T.isfinite(particles.velocity[index, k])
                    )
                    if not report:
                        upper = T.call_extern(
                            "float32",
                            "nextafterf",
                            T.float32((inputs.nn - T.float64(1.5)) * inputs.h),
                            -T.infinity("float32"),
                        )
                        valid = (
                            valid
                            and x >= T.float32(T.float64(0.5) * inputs.h)
                            and x <= upper
                        )
                    for j in T.unroll(3):
                        if report:
                            f[k, j] = particles.deformation[index, 3 * k + j]
                            valid = valid and T.isfinite(f[k, j])
                        else:
                            particles.deformation[index, 3 * k + j] = T.float32(k == j)
                            particles.gradient[index, 3 * k + j] = 0
                if report:
                    value = T.alloc_var("float32", init=determinant(f))
                    if inputs.Plastic.shape[0] == n:
                        value *= inputs.Plastic[index]
                    inputs.Determinant[index] = value
                else:
                    volume = particles.volume[index]
                    valid = valid and T.isfinite(volume) and volume > 0
                    particles.mass[index] = volume * T.float32(inputs.Raw[2])
                if not valid:
                    T.atomic_or(particles.status[0], 1024)

    return main
