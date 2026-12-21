"""Reduce live mesh and plane contact slots on the consumer stream."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import batched_kernel, kernel_exports, tensor_arguments
from enjade.common.views import local_arrays


@cute.jit
def _add(total, positions, origins, body, vertex, force):
    for k in cutlass.range_constexpr(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        total[k] += force[k]
        total[3 + k] += (positions[vertex, a] - origins[body, a]) * force[b] - (
            positions[vertex, b] - origins[body, b]
        ) * force[a]


@cute.kernel
def _reduce_contacts(
    rows: cute.Tensor,
    control: cute.Tensor,
    ids: cute.Tensor,
    weights: cute.Tensor,
    state: cute.Tensor,
    owners: cute.Tensor,
    positions: cute.Tensor,
    active: cute.Tensor,
    plane_state: cute.Tensor,
    planes: cute.Tensor,
    assignment: cute.Tensor,
    origins: cute.Tensor,
    wrench: cute.Tensor,
    count: cute.Tensor,
    position: cute.Tensor,
):
    body = cute.arch.block_idx()[0]
    lane = cute.arch.thread_idx()[0]
    vertices = cute.size(positions, mode=[0])
    capacity = cute.size(state, mode=[0])
    (total,) = local_arrays(1, (9,))
    force, mid = local_arrays(2)
    total.fill(0.0)
    hits = cutlass.Int32(0)
    for i in range(lane, min(control[1], capacity), 32):
        slot = rows[i]
        if slot >= 0 and slot < capacity:
            mid.fill(0.0)
            hit = cutlass.Boolean(False)
            for h in cutlass.range_constexpr(4):
                v, weight = ids[h, slot], weights[h, slot]
                if v >= 0 and v < vertices and weight != 0.0:
                    for k in cutlass.range_constexpr(3):
                        mid[k] += 0.5 * abs(weight) * positions[v, k]
                    if owners[v] >= 0:
                        if assignment[owners[v]] == body:
                            for k in cutlass.range_constexpr(3):
                                force[k] = weight * state[slot, k]
                            _add(total, positions, origins, body, v, force)
                            hit = True
            if hit:
                hits += 1
                for k in cutlass.range_constexpr(3):
                    total[k + 6] += mid[k]
    for p in range(cute.size(active, mode=[0])):
        for v in range(lane, vertices, 32):
            if active[p, v] != 0 and owners[v] >= 0:
                if assignment[owners[v]] == body:
                    gap = -planes[p, 3]
                    for k in cutlass.range_constexpr(3):
                        gap += positions[v, k] * planes[p, k]
                        force[k] = plane_state[p, v, k]
                    _add(total, positions, origins, body, v, force)
                    hits += 1
                    for k in cutlass.range_constexpr(3):
                        total[k + 6] += positions[v, k] - 0.5 * gap * planes[p, k]
    hits = cute.arch.warp_reduction_sum(hits)
    for k in cutlass.range_constexpr(9):
        total[k] = cute.arch.warp_reduction_sum(total[k])
    if lane == 0:
        count[body] = hits
        for k in cutlass.range_constexpr(6):
            wrench[body, k] = total[k]
        for k in cutlass.range_constexpr(3):
            position[body, k] = total[k + 6] / max(hits, 1)


reduce_contacts = batched_kernel(_reduce_contacts, "origins", tile=None, threads=32)


def aot_exports():
    return kernel_exports("contact_wrench", reduce_contacts)


def aot_arguments(function, choices):
    def layout(name):
        vectors = {"rows", "control", "owners", "assignment", "count"}
        rank = 1 if name in vectors else 3 if name == "plane_state" else 2
        return rank, "i" if name in vectors | {"active", "ids"} else "f"

    return tensor_arguments(function, choices, layout)
