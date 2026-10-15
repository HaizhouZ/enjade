"""Direct Q1, FEM and projected contact assembly into the sole grid BSR."""

from types import SimpleNamespace
import tilelang.language as T
from vertex_lab.aot.backend import shared_or
from vertex_lab.aot.declarations import variants
from vertex_lab.assembly.bsr.data import AssemblyData, dimensions as assembly_dimensions
from vertex_lab.assembly.bsr.material import factor_add
from vertex_lab.assembly.bsr.numeric import (
    inverse_row,
    body_coefficient,
    jacobian,
    contact_point,
)
from vertex_lab.assembly.bsr.support import block_scan, find_column
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.model.mpm_data import MpmGrid, dimensions, parameters
from vertex_lab.model.mpm_preparation import coordinate
from vertex_lab.solver.data import BsrOperator


def declare(d, grid_fields, assembly_fields=()):
    grid = MpmGrid.declare(d, grid_fields.split())
    assembly = AssemblyData.declare(
        d,
        assembly_fields.split()
        if isinstance(assembly_fields, str)
        else assembly_fields,
    )
    return SimpleNamespace(**vars(grid), **vars(assembly))


def operator(d):
    return BsrOperator.declare(d)


def all_dimensions():
    return (
        assembly_dimensions()
        | dimensions()
        | dict(
            dofs=T.dynamic("dofs"),
            coefficient_count=T.dynamic("coefficient_count"),
            blocks=T.dynamic("blocks"),
        )
    )


@T.macro
def geometry_row(s, row):
    return T.if_then_else(
        row < s.layout[0], row, s.grid_ids.shape[0] + s.ids.shape[0] + row - s.layout[0]
    )


@T.macro
def mark_vertex(bits, s, vertex, soft):
    capacity = s.grid_ids.shape[0]
    if vertex >= capacity and vertex < capacity + s.ids.shape[0]:
        for part in T.serial(4):
            node = s.mapped[vertex - capacity, part]
            if node >= 0:
                shared_or(bits[node // 32], T.uint32(1) << (node % 32))
    elif vertex >= soft:
        body = s.integers[s.integers[Field.vertex_body] + vertex]
        for part in T.unroll(2):
            node = s.layout[1] + 2 * body + part
            shared_or(bits[node // 32], T.uint32(1) << (node % 32))
    elif vertex >= capacity + s.ids.shape[0]:
        node = s.layout[0] + vertex - capacity - s.ids.shape[0]
        shared_or(bits[node // 32], T.uint32(1) << (node % 32))


@T.macro
def mark_contact(bits, s, slot, lane, soft):
    capacity = s.grid_ids.shape[0]
    for corner in T.unroll(4):
        vertex = s.contact_ids[corner, slot]
        node = T.alloc_var("int32", init=-1)
        if vertex >= capacity and vertex < capacity + s.ids.shape[0]:
            if lane < 4:
                node = s.mapped[vertex - capacity, lane]
        elif vertex >= soft:
            if lane < 2:
                body = s.integers[s.integers[Field.vertex_body] + vertex]
                node = s.layout[1] + 2 * body + lane
        elif vertex >= capacity + s.ids.shape[0] and lane == 0:
            node = s.layout[0] + vertex - capacity - s.ids.shape[0]
        if node >= 0:
            shared_or(bits[node // 32], T.uint32(1) << (node % 32))


@T.macro
def mark_contacts(bits, s, vertex, thread, soft):
    for at in T.serial(
        s.contact_offsets[vertex] + thread // 4,
        s.contact_ends[vertex],
        step=32,
    ):
        mark_contact(bits, s, s.contact_sources[at] // 4, thread % 4, soft)


@variants((), policy="grouped_jit")
def support_program():
    d = all_dimensions()

    @T.prim_func
    def main():
        s = declare(
            d,
            "integers layout grid_ids grid_map ids mapped embedding_offsets embedding_sources bits degrees",
            "contact_offsets contact_ends contact_sources inputs material_rows material_cols body_ranges",
        )
        contact = AssemblyData.declare(d, ("ids",))
        s = SimpleNamespace(**vars(s), contact_ids=contact.ids)
        p = parameters()
        extra = arguments(soft=T.int32)
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, s.layout[2], step=128):
                bits = T.alloc_shared((s.bits.shape[1],), "uint32")
                totals = T.alloc_shared((4,), "int32")
                for word in T.serial(thread, T.ceildiv(s.layout[2], 32), step=128):
                    bits[word] = T.uint32(0)
                T.sync_threads()
                if row < s.layout[2]:
                    if thread == 0:
                        shared_or(bits[row // 32], T.uint32(1) << (row % 32))
                    if row < s.layout[0]:
                        grid = s.grid_ids[row]
                        if thread < 27:
                            x = coordinate(grid, 0, p.nn) + thread // 9 - 1
                            y = coordinate(grid, 1, p.nn) + thread // 3 % 3 - 1
                            z = coordinate(grid, 2, p.nn) + thread % 3 - 1
                            if (
                                x >= 0
                                and y >= 0
                                and z >= 0
                                and x < p.nn
                                and y < p.nn
                                and z < p.nn
                            ):
                                node = s.grid_map[(x * p.nn + y) * p.nn + z]
                                if node >= 0:
                                    shared_or(
                                        bits[node // 32], T.uint32(1) << (node % 32)
                                    )
                        for at in T.serial(
                            s.embedding_offsets[row] + thread // 4,
                            s.embedding_offsets[row + 1],
                            step=32,
                        ):
                            vertex = s.grid_ids.shape[0] + s.embedding_sources[at] // 4
                            for entry in T.serial(
                                s.contact_offsets[vertex], s.contact_ends[vertex]
                            ):
                                mark_contact(
                                    bits,
                                    s,
                                    s.contact_sources[entry] // 4,
                                    thread % 4,
                                    extra.soft,
                                )
                    elif row < s.layout[1]:
                        vertex = geometry_row(s, row)
                        for at in T.serial(
                            s.material_rows[vertex] + thread,
                            s.material_rows[vertex + 1],
                            step=128,
                        ):
                            mark_vertex(bits, s, s.material_cols[at], extra.soft)
                        mark_contacts(bits, s, vertex, thread, extra.soft)
                    else:
                        for column in T.serial(
                            s.layout[1] + thread, s.layout[2], step=128
                        ):
                            shared_or(bits[column // 32], T.uint32(1) << (column % 32))
                        body = (row - s.layout[1]) // 2
                        for vertex in T.serial(
                            extra.soft + s.body_ranges[body] + thread // 4,
                            extra.soft + s.body_ranges[body + 1],
                            step=32,
                        ):
                            for entry in T.serial(
                                s.contact_offsets[vertex], s.contact_ends[vertex]
                            ):
                                mark_contact(
                                    bits,
                                    s,
                                    s.contact_sources[entry] // 4,
                                    thread % 4,
                                    extra.soft,
                                )
                T.sync_threads()
                total = T.alloc_var("int32", init=0)
                for word in T.serial(thread, T.ceildiv(s.layout[2], 32), step=128):
                    s.bits[row, word] = bits[word]
                    total += T.int32(T.popcount(bits[word]))
                for level in T.unroll(5):
                    total += T.shfl_down(total, 16 >> level)
                if thread % 32 == 0:
                    totals[thread // 32] = total
                T.sync_threads()
                if thread == 0:
                    s.degrees[row + 1] = totals[0] + totals[1] + totals[2] + totals[3]
                    if row == 0:
                        s.degrees[0] = 0
                T.sync_threads()

    return main


@variants((), policy="grouped_jit")
def columns_program():
    d = all_dimensions()

    @T.prim_func
    def main():
        s = declare(d, "bits offsets layout status error")
        op = operator(d)
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, s.layout[2], step=128):
                scan = T.alloc_shared((4,), "int32")
                carry = T.alloc_shared((1,), "int32")
                offsets = T.alloc_local((2,), "int32")
                if s.offsets[s.bits.shape[0]] <= op.metadata.shape[0]:
                    if thread == 0:
                        op.rows[4 * row] = s.offsets[row]
                        op.rows[4 * row + 1] = s.offsets[row + 1]
                        op.rows[4 * row + 2] = s.offsets[row + 1] - s.offsets[row]
                        op.rows[4 * row + 3] = 0
                        carry[0] = s.offsets[row]
                    T.sync_threads()
                    if row < s.layout[2]:
                        for base in T.serial(0, T.ceildiv(s.layout[2], 32), step=128):
                            word = T.alloc_var(
                                "uint32",
                                init=T.if_then_else(
                                    base + thread < T.ceildiv(s.layout[2], 32),
                                    s.bits[row, base + thread],
                                    T.uint32(0),
                                ),
                            )
                            block_scan(
                                T.int32(T.popcount(word)), scan, offsets, thread, 128
                            )
                            at = T.alloc_var("int32", init=carry[0] + offsets[0])
                            while word != 0:
                                column = (
                                    (base + thread) * 32
                                    + T.call_extern("int32", "__ffs", word)
                                    - 1
                                )
                                word &= word - T.uint32(1)
                                op.metadata[at, 0] = column
                                op.metadata[at, 1] = (9 * at) << 2
                                at += 1
                            T.sync_threads()
                            if thread == 0:
                                carry[0] += offsets[1]
                            T.sync_threads()
                elif row == 0 and thread == 0:
                    T.atomic_or(s.error[0], 1)
                    T.atomic_or(s.status[0], 1024)
                T.sync_threads()

    return main


@variants(())
def work_program():
    d = all_dimensions()

    @T.prim_func
    def main():
        s = declare(d, "layout degrees")
        op = operator(d)
        with T.Kernel(T.ceildiv(op.unit_start.shape[0], 128), threads=128) as block:
            index = block * 128 + T.get_thread_binding()
            if index < s.degrees.shape[0]:
                s.degrees[index] = 0
            soft, nodes = s.layout[1], s.layout[2]
            units = soft + (nodes - soft) // 2
            blocks = op.bounds.shape[0] - 1
            if index <= blocks:
                unit = T.min(units, index * units // blocks)
                op.bounds[index] = 3 * T.min(unit, soft) + 6 * T.max(unit - soft, 0)
            if index < 3 * nodes:
                first = T.if_then_else(
                    index < 3 * soft,
                    index // 3 * 3,
                    3 * soft + (index - 3 * soft) // 6 * 6,
                )
                op.unit_start[index] = first
                op.unit_size[index] = T.if_then_else(index < 3 * soft, 3, 6)

    return main


@T.macro
def material_block(s, vertex, column, h, membranes):
    for at in T.serial(s.offsets[vertex], s.offsets[vertex + 1]):
        code = s.incidence[at]
        element, corner = code // 4, code % 4
        for other in T.serial(T.if_then_else(element < membranes, 3, 4)):
            if T.int32(s.elements[element, other]) == column:
                factor_add(s, element, corner, other, h, membranes)


@T.macro
def bulk_block(s, grid, other, h, p):
    nc = p.nn - 1
    for corner in T.serial(8):
        x = coordinate(grid, 0, p.nn) - corner // 4
        y = coordinate(grid, 1, p.nn) - corner // 2 % 2
        z = coordinate(grid, 2, p.nn) - corner % 2
        ox, oy, oz = (
            coordinate(other, 0, p.nn) - x,
            coordinate(other, 1, p.nn) - y,
            coordinate(other, 2, p.nn) - z,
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
            left = T.alloc_local((3,), "float32")
            right = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                left[k] = (
                    (2 * (corner // 4) - 1) * s.stretch[corner, k]
                    + (2 * (corner // 2 % 2) - 1) * s.stretch[corner, 3 + k]
                    + (2 * (corner % 2) - 1) * s.stretch[corner, 6 + k]
                ) / (4 * p.h)
                right[k] = (
                    (2 * ox - 1) * s.stretch[corner, k]
                    + (2 * oy - 1) * s.stretch[corner, 3 + k]
                    + (2 * oz - 1) * s.stretch[corner, 6 + k]
                ) / (4 * p.h)
            for a in T.unroll(3):
                for b in T.unroll(3):
                    for k in T.unroll(3):
                        for j in T.unroll(3):
                            h[a, b] += (
                                left[k]
                                * s.cache[corner, 9 + (3 * a + k) * 9 + 3 * b + j]
                                * right[j]
                            )


@T.macro
def bulk_force(s, grid, force, p):
    nc = p.nn - 1
    for corner in T.serial(8):
        x = coordinate(grid, 0, p.nn) - corner // 4
        y = coordinate(grid, 1, p.nn) - corner // 2 % 2
        z = coordinate(grid, 2, p.nn) - corner % 2
        if x >= 0 and y >= 0 and z >= 0 and x < nc and y < nc and z < nc:
            for k in T.unroll(3):
                weight = (
                    (2 * (corner // 4) - 1) * s.stretch[corner, k]
                    + (2 * (corner // 2 % 2) - 1) * s.stretch[corner, 3 + k]
                    + (2 * (corner % 2) - 1) * s.stretch[corner, 6 + k]
                ) / (4 * p.h)
                for a in T.unroll(3):
                    force[a] -= s.cache[corner, 3 * a + k] * weight


@T.macro
def numeric_block(s, op, bulk, body_data, peers, p, row, column, vertex, h):
    precondition = T.alloc_local((3, 3), "float32")
    force = T.alloc_local((3,), "float32")
    for a in T.unroll(3):
        force[a] = 0
        for b in T.unroll(3):
            h[a, b], precondition[a, b] = 0, 0
    if row < s.layout[1]:
        if row < s.layout[0]:
            if column < s.layout[0]:
                bulk_block(bulk, s.grid_ids[row], s.grid_ids[column], h, p)
            if column == row:
                bulk_force(bulk, s.grid_ids[row], force, p)
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        precondition[a, b] = h[a, b]
        else:
            if column < s.layout[1]:
                material_block(
                    s,
                    vertex,
                    geometry_row(s, column),
                    h,
                    p.membranes,
                )
            if column == row:
                for a in T.unroll(3):
                    for entry in T.serial(s.offsets[vertex], s.offsets[vertex + 1]):
                        code = s.incidence[entry]
                        force[a] += s.forces[3 * (code % 4) + a, code // 4]
                    for b in T.unroll(3):
                        precondition[a, b] = h[a, b]
        if column == row:
            mass = s.scalars[s.integers[Field.particle_mass] + vertex] / (p.dt * p.dt)
            free = s.integers[s.integers[Field.particle_flags] + vertex] & 1 != 0
            for a in T.unroll(3):
                h[a, a] += mass
                precondition[a, a] += mass
            for a in T.unroll(3):
                force[a] += mass * (
                    s.scalars[s.integers[Field.inertia] + 3 * vertex + a]
                    - s.positions[vertex, a]
                )
                s.rhs[3 * row + a] = T.if_then_else(free, force[a], 0.0)
                for b in T.unroll(3):
                    op.inverse[3 * row + a, 3 + b] = precondition[a, b]
                    if not free:
                        op.inverse[3 * row + a, b] = 0
    else:
        result = T.alloc_local((1,), "float32")
        body, part = (
            (row - s.layout[1]) // 2,
            (row - s.layout[1]) % 2,
        )
        peer, other = (
            (column - s.layout[1]) // 2,
            (column - s.layout[1]) % 2,
        )
        for a in T.unroll(3):
            for b in T.unroll(3):
                body_coefficient(
                    body_data,
                    p,
                    body,
                    3 * part + a,
                    peer,
                    3 * other + b,
                    peers,
                    result,
                    p.analytic,
                )
                h[a, b] = result[0]


@variants((False,), (True,), policy="grouped_jit")
def numeric_program(analytic=False):
    d = all_dimensions() | dict(analytic=analytic)

    @T.prim_func
    def main():
        s = declare(
            d,
            "integers scalars positions layout grid_ids ids stretch cache rhs body_rhs error status",
            "contact_offsets contact_ends contact_sources inputs pose offsets incidence elements factors forces body_mode body_mass body_inverse body_ranges body_partial joint_ids joint_jacobian joint_weight joint_offsets joint_entries joint_partial"
            + (" contact_data" if analytic else ""),
        )
        contact = AssemblyData.declare(d, ("ids", "weights"))
        body_data = SimpleNamespace(
            **(vars(s) | dict(ids=contact.ids, weights=contact.weights))
        )
        op = operator(d)
        grid_parameters = parameters()
        extra = arguments(soft=T.int32, membranes=T.int32)
        p = SimpleNamespace(**vars(grid_parameters), **vars(extra), analytic=analytic)
        with T.Kernel(128, threads=64) as block:
            thread = T.get_thread_binding()
            for row in T.serial(block, s.layout[2], step=128):
                bulk = SimpleNamespace(
                    cache=T.alloc_shared((8, 90), "float32"),
                    stretch=T.alloc_shared((8, 9), "float32"),
                )
                peers = T.alloc_shared((s.body_mode.shape[0],), "int32")
                if row < s.layout[0]:
                    grid = s.grid_ids[row]
                    for at in T.serial(thread, 8 * 99, step=64):
                        corner, entry = at // 99, at % 99
                        x = coordinate(grid, 0, p.nn) - corner // 4
                        y = coordinate(grid, 1, p.nn) - corner // 2 % 2
                        z = coordinate(grid, 2, p.nn) - corner % 2
                        if (
                            x >= 0
                            and y >= 0
                            and z >= 0
                            and x < p.nn - 1
                            and y < p.nn - 1
                            and z < p.nn - 1
                        ):
                            cell = (x * (p.nn - 1) + y) * (p.nn - 1) + z
                            if entry < 90:
                                bulk.cache[corner, entry] = s.cache[cell, entry]
                            else:
                                bulk.stretch[corner, entry - 90] = s.stretch[
                                    cell, entry - 90
                                ]
                for at in T.serial(thread, s.body_mode.shape[0], step=64):
                    peers[at] = 1
                T.sync_threads()
                if s.status[0] != 0 and row == 0 and thread == 0:
                    T.atomic_or(s.error[0], 1)
                if row < s.layout[2] and s.error[0] == 0 and s.status[0] == 0:
                    vertex = geometry_row(s, row)
                    for at in T.serial(
                        op.rows[4 * row] + thread, op.rows[4 * row + 1], step=64
                    ):
                        column = op.metadata[at, 0]
                        if column >= row:
                            h = T.alloc_local((3, 3), "float32")
                            numeric_block(
                                s, op, bulk, body_data, peers, p, row, column, vertex, h
                            )
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    op.coefficients[9 * at + 3 * a + b] = h[a, b]
                            if column != row:
                                reverse = find_column(
                                    op.metadata,
                                    op.rows[4 * column],
                                    op.rows[4 * column + 1],
                                    row,
                                )
                                if (
                                    reverse < op.rows[4 * column + 1]
                                    and op.metadata[reverse, 0] == row
                                ):
                                    op.metadata[reverse, 1] = ((9 * at) << 2) | 1
                                else:
                                    T.atomic_or(s.status[0], 2048)
                                    T.atomic_or(s.error[0], 1)
                    if row >= s.layout[1] and thread < 3:
                        body, part = (row - s.layout[1]) // 2, (row - s.layout[1]) % 2
                        s.rhs[3 * row + thread] = s.body_rhs[
                            3 * p.soft + 6 * body + 3 * part + thread
                        ]
                        for b in T.unroll(6):
                            op.inverse[3 * row + thread, b] = s.body_inverse[
                                body, 3 * part + thread, b
                            ]
                T.sync_threads()

    return main


@T.macro
def contact_nodes(s, p, slot, thread, tile, analytic):
    """One contact's independent Jacobians, combined entirely inside its CTA."""
    point = T.alloc_local((3,), "float32")
    if thread < 16:
        corner, part = thread // 4, thread % 4
        vertex = T.reinterpret(s.inputs[slot, corner], "int32")
        weight = T.alloc_var("float32", init=0)
        first = T.alloc_var("bool", init=True)
        for other in T.unroll(4):
            if T.reinterpret(s.inputs[slot, other], "int32") == vertex:
                weight += s.inputs[slot, 4 + other]
                if other < corner:
                    first = False
        if not first:
            weight = 0
        node = T.alloc_var("int32", init=-1)
        scale = T.alloc_var("float32", init=0)
        for a in T.unroll(3):
            for b in T.unroll(3):
                tile.jacobian[thread, a, b] = 0
        if vertex >= 0:
            if vertex < p.soft:
                if vertex < s.grid_ids.shape[0] + s.ids.shape[0]:
                    proxy = vertex - s.grid_ids.shape[0]
                    node = s.mapped[proxy, part]
                    scale = weight * s.weights[proxy, part]
                elif part == 0:
                    node = s.layout[0] + vertex - s.grid_ids.shape[0] - s.ids.shape[0]
                    scale = weight
                for a in T.unroll(3):
                    tile.jacobian[thread, a, a] = scale
            elif part < 2:
                body = s.integers[s.integers[Field.vertex_body] + vertex]
                node = s.layout[1] + 2 * body + part
                contact_point(s, slot, corner, vertex, point, analytic)
                for a in T.unroll(3):
                    point[a] = weight * (point[a] - s.pose[body, a])
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        tile.jacobian[thread, a, b] = T.if_then_else(
                            part == 0,
                            weight * T.float32(a == b),
                            jacobian(point, a, b + 3),
                        )
        tile.nodes[thread] = node
        tile.diagonal[thread] = scale * scale
    T.sync_threads()
    combined = T.alloc_local((3, 3), "float32")
    diagonal = T.alloc_var("float32", init=0)
    unique = T.alloc_var("bool", init=thread < 16)
    for a in T.unroll(3):
        for b in T.unroll(3):
            combined[a, b] = 0
    if thread < 16:
        own = tile.nodes[thread]
        unique = own >= 0
        for other in T.serial(16):
            if tile.nodes[other] == own:
                if other < thread:
                    unique = False
                diagonal += tile.diagonal[other]
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        combined[a, b] += tile.jacobian[other, a, b]
        if own >= s.layout[0] and own < s.layout[1]:
            diagonal = combined[0, 0] * combined[0, 0]
    T.sync_threads()
    scan = T.alloc_local((2,), "int32")
    block_scan(T.int32(unique), tile.scan, scan, thread, 32)
    if unique:
        tile.order[scan[0]] = thread
        tile.diagonal[thread] = diagonal
        for a in T.unroll(3):
            for b in T.unroll(3):
                tile.jacobian[thread, a, b] = combined[a, b]
    if thread == 0:
        tile.count[0] = scan[1]
    T.sync_threads()


@T.macro
def scatter_contact(s, op, p, tile, slot, thread):
    count = tile.count[0]
    for item in T.serial(thread, count * count, step=32):
        left, right = tile.order[item // count], tile.order[item % count]
        row, column = tile.nodes[left], tile.nodes[right]
        if row < s.layout[1] and row <= column:
            at = find_column(
                op.metadata, op.rows[4 * row], op.rows[4 * row + 1], column
            )
            if at < op.rows[4 * row + 1] and op.metadata[at, 0] == column:
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        if column < s.layout[1]:
                            value = (
                                tile.jacobian[left, 0, 0]
                                * tile.stiffness[a, b]
                                * tile.jacobian[right, 0, 0]
                            )
                        else:
                            for k in T.unroll(3):
                                value += (
                                    tile.jacobian[left, 0, 0]
                                    * tile.stiffness[a, k]
                                    * tile.jacobian[right, k, b]
                                )
                        T.atomic_add(op.coefficients[9 * at + 3 * a + b], value)
            else:
                T.atomic_or(s.error[0], 1)
                T.atomic_or(s.status[0], 2048)
    if thread < count:
        index = tile.order[thread]
        row = tile.nodes[index]
        if row < s.layout[1]:
            for a in T.unroll(3):
                force = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    force += tile.jacobian[index, k, a] * tile.force[k]
                T.atomic_add(s.rhs[3 * row + a], force)
                for b in T.unroll(3):
                    T.atomic_add(
                        op.inverse[3 * row + a, 3 + b],
                        tile.diagonal[index] * tile.stiffness[a, b],
                    )


@variants((False,), (True,), policy="grouped_jit")
def contact_program(analytic=False):
    d = all_dimensions() | dict(analytic=analytic)

    @T.prim_func
    def main():
        s = declare(
            d,
            "integers positions layout grid_ids ids weights mapped counts rhs error status",
            "inputs contact_rows pose control" + (" contact_data" if analytic else ""),
        )
        op = operator(d)
        p = arguments(soft=T.int32)
        with T.Kernel(128, threads=32) as block:
            thread = T.get_thread_binding()
            tile = SimpleNamespace(
                nodes=T.alloc_shared((16,), "int32"),
                order=T.alloc_shared((16,), "int32"),
                jacobian=T.alloc_shared((16, 3, 3), "float32"),
                diagonal=T.alloc_shared((16,), "float32"),
                stiffness=T.alloc_shared((3, 3), "float32"),
                force=T.alloc_shared((3,), "float32"),
                scan=T.alloc_shared((1,), "int32"),
                count=T.alloc_shared((1,), "int32"),
            )
            if s.error[0] == 0:
                for item in T.serial(
                    block, T.min(s.control[1], s.inputs.shape[0]), step=128
                ):
                    slot = s.contact_rows[item]
                    if slot >= 0:
                        if thread < 9:
                            tile.stiffness[thread // 3, thread % 3] = s.inputs[
                                slot, 11 + sym_index(thread // 3, thread % 3, 3)
                            ]
                        if thread < 3:
                            tile.force[thread] = s.inputs[slot, 8 + thread]
                        contact_nodes(s, p, slot, thread, tile, analytic)
                        scatter_contact(s, op, p, tile, slot, thread)
                        T.sync_threads()

    return main


@variants(())
def finish_program():
    d = all_dimensions()

    @T.prim_func
    def main():
        s = declare(d, "integers layout grid_ids ids rhs offsets error")
        op = operator(d)
        with T.Kernel(128, threads=128) as block:
            thread = T.get_thread_binding()
            if block == 0 and thread == 0:
                nodes, soft = s.layout[2], s.layout[1]
                blocks = op.bounds.shape[0] - 1
                previous = T.alloc_var("int32", init=0)
                op.bounds[0] = 0
                for part in T.serial(1, blocks):
                    target = T.int32(T.int64(s.offsets[nodes]) * part // blocks)
                    low = T.alloc_var("int32", init=previous)
                    high = T.alloc_var("int32", init=nodes)
                    while low < high:
                        middle = (low + high) // 2
                        if s.offsets[middle] < target:
                            low = middle + 1
                        else:
                            high = middle
                    # Reserve room for every remaining row. Two nodes form
                    # one rigid unit; the two-node headroom preserves alignment.
                    boundary = T.max(
                        T.max(previous, nodes - 94 * (blocks - part)),
                        T.min(low, previous + 94),
                    )
                    boundary = T.min(boundary, nodes)
                    aligned = T.if_then_else(
                        boundary <= soft,
                        boundary,
                        soft + 2 * ((boundary - soft) // 2),
                    )
                    op.bounds[part] = 3 * aligned
                    previous = aligned
                op.bounds[blocks] = 3 * nodes
            for row in T.serial(block * 128 + thread, s.layout[1], step=128 * 128):
                h = T.alloc_local((3, 3), "float32")
                vertex = geometry_row(s, row)
                free = s.integers[s.integers[Field.particle_flags] + vertex] & 1 != 0
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        h[a, b] = op.inverse[3 * row + a, 3 + b]
                for a in T.unroll(3):
                    inverse_row(h, op.inverse, row, a)
                    if not free:
                        s.rhs[3 * row + a] = 0
                    valid = T.alloc_var("bool", init=T.isfinite(s.rhs[3 * row + a]))
                    for b in T.unroll(3):
                        op.inverse[3 * row + a, 3 + b] = 0
                        if not free:
                            op.inverse[3 * row + a, b] = 0
                        valid = valid and T.isfinite(op.inverse[3 * row + a, b])
                    if not valid:
                        T.atomic_or(s.error[0], 1)

    return main
