"""Ordered material/contact/rigid BSR assembly with the existing shared tiles."""

from types import SimpleNamespace
import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import shared_or
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import cross, dot, determinant, sym_index
from vertex_lab.assembly.bsr.data import AssemblyData, dimensions
from vertex_lab.assembly.bsr.material import factor_add
from vertex_lab.solver.pcg_kernels import packed_read
from vertex_lab.assembly.bsr.support import find_column


@T.macro
def contact_point(s, slot, corner, vertex, point, analytic):
    for k in T.unroll(3):
        point[k] = s.positions[vertex, k]
    if analytic:
        body = T.int32(s.contact_data[16 + corner, slot]) - 1
        if body >= 0:
            local = T.alloc_local((3,), "float32")
            vector = T.alloc_local((3,), "float32")
            first = T.alloc_local((3,), "float32")
            second = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                local[k] = s.contact_data[20 + 3 * corner + k, slot]
                vector[k] = s.pose[body, 4 + k]
            cross(vector, local, first)
            cross(vector, first, second)
            for k in T.unroll(3):
                point[k] = s.pose[body, k] + (
                    local[k] + 2 * (s.pose[body, 3] * first[k] + second[k])
                )


@T.macro
def jacobian(lever, i, a):
    return T.if_then_else(
        a < 3,
        T.float32(i == a),
        T.if_then_else(
            a == 3 + (i + 1) % 3,
            lever[(i + 2) % 3],
            T.if_then_else(a == 3 + (i + 2) % 3, -lever[(i + 1) % 3], 0.0),
        ),
    )


@T.macro
def collect_lever(s, contact, body, result, analytic):
    point = T.alloc_local((3,), "float32")
    result.weight[0], result.first[0], result.present[0] = 0, 4, 0
    for k in T.unroll(3):
        result.lever[k] = 0
    for corner in T.unroll(4):
        vertex = contact.ids[corner, contact.index]
        if vertex >= 0:
            if s.integers[s.integers[Field.vertex_body] + vertex] == body:
                weight = contact.weights[corner, contact.index]
                result.weight[0] += weight
                result.first[0] = T.min(result.first[0], corner)
                result.present[0] = 1
                contact_point(s, contact.slot, corner, vertex, point, analytic)
                for k in T.unroll(3):
                    result.lever[k] += (point[k] - s.pose[body, k]) * weight


@T.macro
def plane_diagonal(s, p, vertex, axis, diagonal, force):
    normal = T.alloc_local((3,), "float32")
    x = T.alloc_local((3,), "float32")
    slip = T.alloc_local((3,), "float32")
    lam = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    fc = T.alloc_local((3,), "float32")
    force[0] = 0
    area = T.if_then_else(
        s.integers[Field.contact_area_enabled] != 0,
        s.scalars[s.integers[Field.contact_area] + vertex],
        1.0,
    )
    for plane in T.serial(s.plane_table.shape[0]):
        if s.plane_active[plane, vertex] != 0:
            for k in T.unroll(3):
                normal[k] = s.plane_table[plane, k]
                x[k] = s.positions[vertex, k]
                slip[k] = x[k] - s.scalars[s.integers[Field.old_q] + vertex * 3 + k]
                lam[k] = s.plane_state[plane, vertex, k]
            depth = s.plane_table[plane, 3] - dot(normal, x)
            kn = s.plane_state[plane, vertex, 3]
            eff = T.if_then_else(
                depth < 0,
                depth,
                depth - s.plane_table[plane, 10] * s.plane_depth[plane, vertex],
            )
            oldn = dot(lam, normal)
            fn = T.max(0.0, oldn + kn * eff)
            ns = dot(normal, slip)
            for k in T.unroll(3):
                tangent[k] = (lam[k] - normal[k] * oldn) - (
                    slip[k] - normal[k] * ns
                ) * kn
            length = T.sqrt(dot(tangent, tangent))
            limit = s.plane_table[plane, 8] * fn
            if length > limit and length > 0:
                for k in T.unroll(3):
                    tangent[k] *= limit / length
            for k in T.unroll(3):
                fc[k] = normal[k] * fn + tangent[k]
            active = dot(fc, normal) > 0
            alpha = T.if_then_else(active and s.plane_table[plane, 8] > 0, kn, 0.0)
            beta = T.if_then_else(
                active,
                T.if_then_else(s.plane_table[plane, 8] > 0, 0.0, kn)
                + T.if_then_else(ns < 0, s.plane_table[plane, 9], 0.0),
                0.0,
            )
            force[0] += area * (
                fc[axis]
                + T.if_then_else(
                    active and ns < 0, -s.plane_table[plane, 9] * ns * normal[axis], 0.0
                )
            )
            for k in T.unroll(3):
                diagonal[k] += area * (
                    alpha * T.float32(axis == k)
                    + beta * s.plane_table[plane, 16 + sym_index(axis, k, 3)]
                )
    mass = s.scalars[s.integers[Field.particle_mass] + vertex] / (p.dt * p.dt)
    for k in T.unroll(3):
        if axis == k:
            diagonal[k] += mass
    force[0] += mass * (
        s.scalars[s.integers[Field.inertia] + vertex * 3 + axis]
        - s.positions[vertex, axis]
    )


@T.macro
def inverse_row(h, inverse, vertex, axis):
    det = determinant(h)
    for j in T.unroll(3):
        a, b, c, e = (axis + 1) % 3, (axis + 2) % 3, (j + 1) % 3, (j + 2) % 3
        inverse[vertex * 3 + axis, j] = T.if_then_else(
            det > 0, (h[c, a] * h[e, b] - h[c, b] * h[e, a]) / det, 0.0
        )


@T.macro
def finish_vertex(s, p, vertex, h):
    diagonal = T.alloc_local((3,), "float32")
    plane_force = T.alloc_local((1,), "float32")
    for axis in T.unroll(3):
        force = T.alloc_var("float32", init=0)
        for at in T.serial(s.offsets[vertex], s.offsets[vertex + 1]):
            code = s.incidence[at]
            force += s.forces[(code % 4) * 3 + axis, code // 4]
        for j in T.unroll(3):
            diagonal[j] = h[axis, j]
        plane_diagonal(s, p, vertex, axis, diagonal, plane_force)
        force += plane_force[0]
        for j in T.unroll(3):
            h[axis, j] = diagonal[j]
        s.rhs[vertex * 3 + axis] = force
    for axis in T.unroll(3):
        for j in T.unroll(3):
            s.inverse[vertex * 3 + axis, j + 3] = h[axis, j]
        inverse_row(h, s.inverse, vertex, axis)


_plane_fields = "integers scalars positions plane_state plane_active plane_depth plane_table".split()
_material_fields = "factors forces offsets incidence contact_offsets contact_ends contributions sources destinations coefficients inverse rhs active error".split()


@variants((False,), (True,), policy="grouped_jit")
def material_program(analytic=False):
    d = dimensions() | dict(analytic=analytic)

    @T.prim_func
    def main():
        s = AssemblyData.declare(d, _plane_fields + _material_fields)
        p = arguments(membranes=T.int32, dt=T.float32)
        with T.Kernel(T.ceildiv(d["tasks"], 128), threads=128) as block:
            task = block * 128 + T.get_thread_binding()
            if s.error[0] == 0 and task < d["tasks"]:
                h = T.alloc_local((3, 3), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        h[i, j] = 0
                for at in T.serial(s.contributions[task], s.contributions[task + 1]):
                    code = s.sources[at]
                    factor_add(s, code // 16, code % 16 // 4, code % 4, h, p.membranes)
                destination = s.destinations[task, 0]
                direct = T.alloc_var("bool", init=False)
                if destination < 0:
                    vertex = (-destination - 1) // 3
                    if s.contact_offsets[vertex] == s.contact_ends[vertex]:
                        finish_vertex(s, p, vertex, h)
                        direct = True
                    else:
                        at = T.atomic_add(s.active[0], 1, return_prev=True)
                        s.active[1 + at] = vertex
                if not direct:
                    for i in T.unroll(3):
                        at = s.destinations[task, i]
                        for j in T.unroll(3):
                            if at >= 0:
                                s.coefficients[at + j] = h[i, j]
                            else:
                                s.inverse[-at - 1, 3 + j] = h[i, j]

    return main.with_attr("global_symbol", "bsr_material")


@T.macro
def contact_blocks(s, p, tile, row, thread, h, force, analytic):
    degree = s.rows[4 * row + 1] - s.rows[4 * row]
    begin, end = s.contact_offsets[row], s.contact_ends[row]
    first = T.alloc_local((1,), "int32")
    present = T.alloc_local((1,), "int32")
    weight = T.alloc_local((1,), "float32")
    lever = T.alloc_local((3,), "float32")
    result = SimpleNamespace(first=first, present=present, weight=weight, lever=lever)
    packet = T.alloc_local((4,), "float32")
    for base in T.serial(0, degree + 1, step=64):
        k = base + thread
        column = T.if_then_else(k < degree, s.metadata[s.rows[4 * row] + k, 0], row)
        owns = k <= degree and column >= row
        for a in T.unroll(3):
            for j in T.unroll(3):
                h[a, j] = 0
                if owns:
                    if k < degree:
                        reference = s.metadata[s.rows[4 * row] + k, 1]
                        if (reference & 2) == 0 and column < p.soft:
                            h[a, j] = packed_read(s.coefficients, reference, a, j)
                    else:
                        h[a, j] = s.inverse[row * 3 + a, 3 + j]
        tile.columns[thread] = T.if_then_else(k < degree, column, 0x7FFFFFFF)
        for start in T.serial(begin, end, step=64):
            tile.masks[thread, 0], tile.masks[thread, 1] = T.uint32(0), T.uint32(0)
            if start + thread < end:
                code = s.contact_sources[start + thread]
                slot = code // 4
                for j in T.vectorized(4):
                    packet[j] = s.inputs[slot, j]
                for j in T.unroll(4):
                    tile.ids[j, thread] = T.reinterpret(packet[j], "int32")
                for j in T.vectorized(4):
                    packet[j] = s.inputs[slot, 4 + j]
                for j in T.unroll(4):
                    tile.weights[j, thread] = packet[j]
                tile.wa[thread] = packet[code % 4]
                for j in T.vectorized(4):
                    packet[j] = s.inputs[slot, 8 + j]
                for j in T.unroll(3):
                    tile.response[j, thread] = packet[j]
                tile.stiffness[0, thread] = packet[3]
                for j in T.vectorized(4):
                    packet[j] = s.inputs[slot, 12 + j]
                for j in T.unroll(4):
                    tile.stiffness[1 + j, thread] = packet[j]
                tile.stiffness[5, thread] = s.inputs[slot, 16]
                tile.slots[thread] = slot
            T.sync_threads()
            if start + thread < end:
                for corner in T.unroll(4):
                    vertex = tile.ids[corner, thread]
                    if vertex >= 0:
                        body = T.if_then_else(
                            vertex < p.soft,
                            -1,
                            s.integers[s.integers[Field.vertex_body] + vertex],
                        )
                        for part in T.serial(T.if_then_else(body < 0, 1, 2)):
                            target = T.if_then_else(
                                body < 0, vertex, p.soft + 2 * body + part
                            )
                            if target > row:
                                low = T.alloc_var("int32", init=0)
                                high = T.alloc_var(
                                    "int32", init=T.max(0, T.min(64, degree - base))
                                )
                                while low < high:
                                    middle = (low + high) // 2
                                    if tile.columns[middle] < target:
                                        low = middle + 1
                                    else:
                                        high = middle
                                if (
                                    low < T.max(0, T.min(64, degree - base))
                                    and tile.columns[low] == target
                                ):
                                    shared_or(
                                        tile.masks[low, thread // 32],
                                        T.uint32(1) << (thread % 32),
                                    )
            T.sync_threads()
            if base == 0 and thread < 3:
                for j in T.serial(T.min(64, end - start)):
                    force[0] += tile.wa[j] * tile.response[thread, j]
            if owns:
                for word in T.unroll(2):
                    count = T.max(0, T.min(32, end - start - 32 * word))
                    bits = T.alloc_var(
                        "uint32",
                        init=T.if_then_else(
                            k < degree,
                            tile.masks[thread, word],
                            T.if_then_else(
                                count == 32,
                                T.uint32(0xFFFFFFFF),
                                (T.uint32(1) << count) - T.uint32(1),
                            ),
                        ),
                    )
                    while bits != 0:
                        local = 32 * word + T.call_extern("int32", "__ffs", bits) - 1
                        bits &= bits - T.uint32(1)
                        slot, wa = tile.slots[local], tile.wa[local]
                        if column < p.soft:
                            w = T.alloc_var("float32", init=0)
                            for corner in T.unroll(4):
                                if tile.ids[corner, local] == column:
                                    w += tile.weights[corner, local]
                            if w != 0:
                                scale = wa * w
                                for a in T.unroll(3):
                                    for j in T.unroll(3):
                                        h[a, j] += (
                                            scale
                                            * tile.stiffness[sym_index(a, j, 3), local]
                                        )
                        else:
                            body, part = (column - p.soft) // 2, (column - p.soft) % 2
                            contact = SimpleNamespace(
                                ids=tile.ids,
                                weights=tile.weights,
                                index=local,
                                slot=slot,
                            )
                            collect_lever(s, contact, body, result, analytic)
                            if present[0] != 0:
                                for a in T.unroll(3):
                                    for j in T.unroll(3):
                                        value = T.alloc_var("float32", init=0)
                                        for b in T.unroll(3):
                                            jac = T.if_then_else(
                                                part == 0,
                                                weight[0] * T.float32(j == b),
                                                jacobian(lever, b, j + 3),
                                            )
                                            value += (
                                                wa
                                                * tile.stiffness[
                                                    sym_index(a, b, 3), local
                                                ]
                                                * jac
                                            )
                                        h[a, j] += value
            T.sync_threads()
        if owns:
            for a in T.unroll(3):
                for j in T.unroll(3):
                    if k < degree:
                        reference = s.metadata[s.rows[4 * row] + k, 1]
                        if (reference & 2) == 0 or a <= j:
                            offset = T.if_then_else(
                                (reference & 2) != 0, sym_index(a, j, 3), a * 3 + j
                            )
                            s.coefficients[(reference >> 2) + offset] = h[a, j]
                    else:
                        s.inverse[row * 3 + a, 3 + j] = h[a, j]


@variants((False,), (True,), policy="grouped_jit")
def contact_program(analytic=False):
    d = dimensions() | dict(analytic=analytic)
    fields = (
        _plane_fields
        + "rows metadata coefficients inverse rhs active error offsets incidence forces contact_offsets contact_ends contact_sources inputs pose".split()
    )
    if analytic:
        fields += ["contact_data"]

    @T.prim_func
    def main():
        s = AssemblyData.declare(d, fields)
        p = arguments(soft=T.int32, dt=T.float32)
        with T.Kernel(d["soft"], threads=64) as task:
            thread = T.get_thread_binding()
            tile = SimpleNamespace(
                ids=T.alloc_shared((4, 64), "int32"),
                weights=T.alloc_shared((4, 64), "float32"),
                response=T.alloc_shared((3, 64), "float32"),
                stiffness=T.alloc_shared((6, 64), "float32"),
                wa=T.alloc_shared((64,), "float32"),
                slots=T.alloc_shared((64,), "int32"),
                masks=T.alloc_shared((64, 2), "uint32"),
                columns=T.alloc_shared((64,), "int32"),
            )
            diagonal = T.alloc_shared((3, 3), "float32")
            h = T.alloc_local((3, 3), "float32")
            force = T.alloc_local((1,), "float32")
            row_diagonal = T.alloc_local((3,), "float32")
            plane_force = T.alloc_local((1,), "float32")
            if s.error[0] == 0 and task < s.active[0]:
                vertex = s.active[task + 1]
                force[0] = 0
                contact_blocks(s, p, tile, vertex, thread, h, force, analytic)
                T.sync_threads()
                if thread < 3:
                    r = T.alloc_var("float32", init=0)
                    for at in T.serial(s.offsets[vertex], s.offsets[vertex + 1]):
                        code = s.incidence[at]
                        r += s.forces[(code % 4) * 3 + thread, code // 4]
                    r += force[0]
                    for j in T.unroll(3):
                        row_diagonal[j] = s.inverse[vertex * 3 + thread, 3 + j]
                    plane_diagonal(s, p, vertex, thread, row_diagonal, plane_force)
                    r += plane_force[0]
                    s.rhs[vertex * 3 + thread] = r
                    for j in T.unroll(3):
                        diagonal[thread, j] = row_diagonal[j]
                        s.inverse[vertex * 3 + thread, 3 + j] = row_diagonal[j]
                T.sync_threads()
                if thread < 3:
                    inverse_row(diagonal, s.inverse, vertex, thread)

    return main.with_attr("global_symbol", "bsr_contact")


@T.macro
def body_coefficient(s, p, body, a, peer, b, peers, result, analytic, contact_terms=True):
    result[0] = 0
    if s.body_mode[body] == 0:
        if body == peer:
            result[0] = T.if_then_else(
                a < 3,
                T.float32(a == b) * s.body_mass[body, 0],
                T.if_then_else(b < 3, 0.0, s.body_mass[body, 1 + (a - 3) * 3 + b - 3]),
            )
            channel = 6 + sym_index(a, b, 6)
            for k in T.serial(s.body_ranges[body], s.body_ranges[body + 1]):
                result[0] += s.body_partial[k, channel]
            for k in T.serial(s.joint_offsets[body], s.joint_offsets[body + 1]):
                result[0] += s.joint_partial[s.joint_entries[k], channel]
        else:
            for k in T.serial(s.joint_offsets[body], s.joint_offsets[body + 1]):
                entry = s.joint_entries[k]
                joint, side = entry // 2, entry % 2
                if s.joint_ids[joint, 1 - side] == peer:
                    result[0] += T.if_then_else(
                        body < peer,
                        s.joint_cross[joint, a, b],
                        s.joint_cross[joint, b, a],
                    )
            if contact_terms and peers[peer] != 0:
                wa = T.alloc_local((1,), "float32")
                wb = T.alloc_local((1,), "float32")
                la = T.alloc_local((3,), "float32")
                lb = T.alloc_local((3,), "float32")
                first_a = T.alloc_local((1,), "int32")
                first_b = T.alloc_local((1,), "int32")
                present_a = T.alloc_local((1,), "int32")
                present_b = T.alloc_local((1,), "int32")
                ra = SimpleNamespace(
                    weight=wa, lever=la, first=first_a, present=present_a
                )
                rb = SimpleNamespace(
                    weight=wb, lever=lb, first=first_b, present=present_b
                )
                for vertex in T.serial(
                    p.soft + s.body_ranges[body], p.soft + s.body_ranges[body + 1]
                ):
                    for at in T.serial(
                        s.contact_offsets[vertex], s.contact_ends[vertex]
                    ):
                        code = s.contact_sources[at]
                        slot = code // 4
                        relevant = T.alloc_var("bool", init=False)
                        for corner in T.unroll(4):
                            u = s.ids[corner, slot]
                            if u >= 0:
                                relevant = (
                                    relevant
                                    or s.integers[s.integers[Field.vertex_body] + u]
                                    == peer
                                )
                        if relevant:
                            contact = SimpleNamespace(
                                ids=s.ids, weights=s.weights, slot=slot, index=slot
                            )
                            collect_lever(s, contact, body, ra, analytic)
                            collect_lever(s, contact, peer, rb, analytic)
                            if code % 4 == first_a[0]:
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        left = T.if_then_else(
                                            a < 3,
                                            wa[0] * T.float32(i == a),
                                            jacobian(la, i, a),
                                        )
                                        right = T.if_then_else(
                                            b < 3,
                                            wb[0] * T.float32(j == b),
                                            jacobian(lb, j, b),
                                        )
                                        result[0] += (
                                            left
                                            * s.inputs[slot, 11 + sym_index(i, j, 3)]
                                            * right
                                        )


@T.macro
def body_cross_contacts(s, p, body, peer, thread, records, valid, analytic):
    """One shared contact record supplies all 36 ordered cross coefficients."""
    total = T.alloc_var("float32", init=0)
    destination = T.alloc_var("int32", init=0)
    a, b = thread // 6, thread % 6
    if thread < 36:
        node = p.soft + 2 * body + a // 3
        column = p.soft + 2 * peer + b // 3
        at = find_column(s.metadata, s.rows[4 * node], s.rows[4 * node + 1], column)
        destination = (s.metadata[at, 1] >> 2) + (a % 3) * 3 + b % 3
        total = s.coefficients[destination]
    for vertex in T.serial(
        p.soft + s.body_ranges[body], p.soft + s.body_ranges[body + 1]
    ):
        begin, end = s.contact_offsets[vertex], s.contact_ends[vertex]
        for base in T.serial(begin, end, step=32):
            if thread < 32:
                valid[thread] = 0
                if base + thread < end:
                    code = s.contact_sources[base + thread]
                    slot = code // 4
                    wa = T.alloc_local((1,), "float32")
                    wb = T.alloc_local((1,), "float32")
                    la = T.alloc_local((3,), "float32")
                    lb = T.alloc_local((3,), "float32")
                    first_a = T.alloc_local((1,), "int32")
                    first_b = T.alloc_local((1,), "int32")
                    present_a = T.alloc_local((1,), "int32")
                    present_b = T.alloc_local((1,), "int32")
                    ra = SimpleNamespace(
                        weight=wa, lever=la, first=first_a, present=present_a
                    )
                    rb = SimpleNamespace(
                        weight=wb, lever=lb, first=first_b, present=present_b
                    )
                    contact = SimpleNamespace(
                        ids=s.ids, weights=s.weights, slot=slot, index=slot
                    )
                    collect_lever(s, contact, body, ra, analytic)
                    collect_lever(s, contact, peer, rb, analytic)
                    if code % 4 == first_a[0] and present_b[0] != 0:
                        valid[thread] = 1
                        records[0, thread] = wa[0]
                        records[1, thread] = wb[0]
                        for k in T.unroll(3):
                            records[2 + k, thread] = la[k]
                            records[5 + k, thread] = lb[k]
                        for k in T.unroll(6):
                            records[8 + k, thread] = s.inputs[slot, 11 + k]
            T.sync_threads()
            if thread < 36:
                la = T.alloc_local((3,), "float32")
                lb = T.alloc_local((3,), "float32")
                for j in T.serial(T.min(32, end - base)):
                    if valid[j] != 0:
                        for k in T.unroll(3):
                            la[k] = records[2 + k, j]
                            lb[k] = records[5 + k, j]
                        for i in T.unroll(3):
                            for k in T.unroll(3):
                                left = T.if_then_else(
                                    a < 3,
                                    records[0, j] * T.float32(i == a),
                                    jacobian(la, i, a),
                                )
                                right = T.if_then_else(
                                    b < 3,
                                    records[1, j] * T.float32(k == b),
                                    jacobian(lb, k, b),
                                )
                                total += (
                                    left * records[8 + sym_index(i, k, 3), j] * right
                                )
            T.sync_threads()
    if thread < 36:
        s.coefficients[destination] = total


@variants((False,), (True,), policy="grouped_jit")
def body_program(analytic=False):
    d = dimensions() | dict(analytic=analytic)
    fields = "integers positions rows metadata coefficients inverse rhs residual error body_mode body_mass body_inverse body_ranges body_partial joint_ids joint_cross joint_offsets joint_entries joint_partial contact_offsets contact_ends contact_sources ids weights inputs pose".split()
    if analytic:
        fields.append("contact_data")

    @T.prim_func
    def main():
        s = AssemblyData.declare(d, fields)
        p = arguments(soft=T.int32)
        with T.Kernel(d["bodies"], threads=128) as body:
            thread = T.get_thread_binding()
            peers = T.alloc_shared((d["bodies"],), "int32")
            result = T.alloc_local((1,), "float32")
            if s.error[0] == 0:
                for j in T.serial(thread, d["bodies"], step=128):
                    peers[j] = 0
                T.sync_threads()
                for vertex in T.serial(
                    p.soft + s.body_ranges[body] + thread // 32,
                    p.soft + s.body_ranges[body + 1],
                    step=4,
                ):
                    for at in T.serial(
                        s.contact_offsets[vertex] + thread % 32,
                        s.contact_ends[vertex],
                        step=32,
                    ):
                        slot = s.contact_sources[at] // 4
                        for corner in T.unroll(4):
                            u = s.ids[corner, slot]
                            if u >= 0:
                                peer = s.integers[s.integers[Field.vertex_body] + u]
                                if peer > body:
                                    shared_or(peers[peer], 1)
                T.sync_threads()
                for part in T.unroll(2):
                    node = p.soft + body * 2 + part
                    for j in T.serial(
                        thread, (s.rows[4 * node + 1] - s.rows[4 * node]) * 9, step=128
                    ):
                        at = s.rows[4 * node] + j // 9
                        column = s.metadata[at, 0]
                        if column >= node:
                            row_dof, col_dof = node * 3 + j % 9 // 3, column * 3 + j % 3
                            body_coefficient(
                                s,
                                p,
                                body,
                                row_dof - p.soft * 3 - body * 6,
                                (col_dof - p.soft * 3) // 6,
                                (col_dof - p.soft * 3) % 6,
                                peers,
                                result,
                                analytic,
                                contact_terms=False,
                            )
                            s.coefficients[(s.metadata[at, 1] >> 2) + j % 9] = result[0]
                T.sync_threads()
                records = T.alloc_shared((14, 32), "float32")
                valid = T.alloc_shared((32,), "int32")
                if s.body_mode[body] == 0:
                    for peer in T.serial(body + 1, d["bodies"]):
                        if peers[peer] != 0:
                            body_cross_contacts(
                                s, p, body, peer, thread, records, valid, analytic
                            )
                if thread < 36:
                    row = p.soft * 3 + body * 6 + thread // 6
                    s.inverse[row, thread % 6] = s.body_inverse[
                        body, thread // 6, thread % 6
                    ]
                    if thread % 6 == 0:
                        s.rhs[row] = s.residual[row]

    return main.with_attr("global_symbol", "bsr_body")


@variants(())
def publish_program():
    d = dimensions()

    @T.prim_func
    def main():
        s = AssemblyData.declare(
            d, "integers scalars inverse rhs residual error".split()
        )
        p = arguments(soft=T.int32)
        with T.Kernel(T.ceildiv(3 * d["nodes"], 128), threads=128) as block:
            row = block * 128 + T.get_thread_binding()
            if s.error[0] == 0 and row < 3 * d["nodes"]:
                fixed = row < 3 * p.soft and (
                    (s.integers[s.integers[Field.particle_flags] + row // 3] & 1) == 0
                    or s.scalars[s.integers[Field.particle_mass] + row // 3] <= 0
                )
                if fixed:
                    s.rhs[row] = 0
                    for j in T.unroll(6):
                        s.inverse[row, j] = 0
                valid = T.alloc_var("bool", init=T.isfinite(s.rhs[row]))
                for j in T.unroll(6):
                    valid = valid and T.isfinite(s.inverse[row, j])
                if row < 3 * p.soft and not fixed and s.inverse[row, row % 3] <= 0:
                    valid = False
                if not valid:
                    T.atomic_add(s.error[0], 1)
                s.residual[row] = s.rhs[row]

    return main.with_attr("global_symbol", "bsr_publish")
