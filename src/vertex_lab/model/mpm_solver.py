"""Direct grid BSR ownership and device-only variable numbering."""
from __future__ import annotations


from dataclasses import dataclass

import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants
from vertex_lab.common.math import cofactor, determinant
from vertex_lab.common.fields import Field
from vertex_lab.model.mpm_lite import eig3
from vertex_lab.common.views import local_arrays

from vertex_lab.assembly.bsr.runtime import (
    inverse_row,
    body_coefficient,
    contact_point,
    jacobian,
)
from vertex_lab.assembly.bsr.runtime import factor_add, plane_axis_response
from vertex_lab.common.math import sym_index
from vertex_lab.assembly.bsr.runtime import bit_positions, block_scan, find_column


@dataclass(frozen=True)
class MPMBulkData:
    cache: cute.Tensor
    stretch: cute.Tensor


@cute.jit
def coordinate(node, axis, *, mpm_nodes: cutlass.Int32):
    return (node // (mpm_nodes * mpm_nodes) if axis == 0 else (node // mpm_nodes % mpm_nodes if axis == 1 else node % mpm_nodes))


@cute.jit
def free_node(node, *, mpm_nodes: cutlass.Int32, mpm_boundary: cutlass.Int32):
    return (
        node >= 0
        and node // (mpm_nodes * mpm_nodes)
        >= mpm_boundary
        and node // mpm_nodes % mpm_nodes
        >= mpm_boundary
        and node % mpm_nodes >= mpm_boundary
        and node // (mpm_nodes * mpm_nodes)
        < mpm_nodes - mpm_boundary
        and node // mpm_nodes % mpm_nodes
        < mpm_nodes - mpm_boundary
        and node % mpm_nodes
        < mpm_nodes - mpm_boundary
    )


@cute.jit
def gravity_component(axis, *, mpm_gravity_x: cutlass.Float32, mpm_gravity_y: cutlass.Float32, mpm_gravity_z: cutlass.Float32):
    return (mpm_gravity_x if axis == 0 else (mpm_gravity_y if axis == 1 else mpm_gravity_z))







@cute.jit
def geometry_row(layout, grid_ids, ids, row):
    return (row if row < layout[0] else cute.size(grid_ids, mode=[0])
        + cute.size(ids, mode=[0])
        + row
        - cutlass.Int32(layout[0]))


@cute.jit
def constitutive_psd(F, mu, lam, volume, cache, cell):

    U, V = local_arrays(2, (3, 3))
    singular = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    diagonal, basis, projected = local_arrays(3, (3, 3))
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            U[i, j], V[i, j] = F[i, j], cutlass.Float32(i == j)
    for sweep in cutlass.range(8):
        for p in cutlass.range(2):
            for q in cutlass.range(p + 1, 3):
                alpha = cutlass.Float32(0)
                beta = cutlass.Float32(0)
                gamma = cutlass.Float32(0)
                for k in cutlass.range(3):
                    alpha += U[k, p] * U[k, p]
                    beta += U[k, q] * U[k, q]
                    gamma += U[k, p] * U[k, q]
                if abs(gamma) > 1e-7 * cute.math.sqrt(alpha * beta):
                    theta = (beta - alpha) / (2 * gamma)
                    tangent = cute.math.copysign(
                        1 / (abs(theta) + cute.math.sqrt(1 + theta * theta)), theta
                    )
                    cosine = 1 / cute.math.sqrt(1 + tangent * tangent)
                    sine = tangent * cosine
                    for k in cutlass.range(3):
                        up, uq, vp, vq = U[k, p], U[k, q], V[k, p], V[k, q]
                        U[k, p], U[k, q] = (
                            cosine * up - sine * uq,
                            sine * up + cosine * uq,
                        )
                        V[k, p], V[k, q] = (
                            cosine * vp - sine * vq,
                            sine * vp + cosine * vq,
                        )
    for i in cutlass.range(3):
        singular[i] = cute.math.sqrt(
            U[0, i] * U[0, i] + U[1, i] * U[1, i] + U[2, i] * U[2, i]
        )
        for k in cutlass.range(3):
            U[k, i] /= singular[i]
    coefficient = mu - lam * cute.math.log(max(determinant(F), 1e-20))
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            diagonal[i, j] = mu * cutlass.Float32(i == j) + (
                lam + coefficient * cutlass.Float32(i == j)
            ) / (singular[i] * singular[j])
    eig3(diagonal, basis)
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            projected[i, j] = projected.element_type(0)
            for k in cutlass.range(3):
                projected[i, j] += (
                    basis[i, k] * max(diagonal[k, k], 0.0) * basis[j, k]
                )
    for row in cutlass.range(9):
        for column in cutlass.range(9):
            value = cutlass.Float32(0)
            for i in cutlass.range(3):
                for j in cutlass.range(3):
                    value += (
                        U[row // 3, i]
                        * V[row % 3, i]
                        * projected[i, j]
                        * U[column // 3, j]
                        * V[column % 3, j]
                    )
            for i in cutlass.range(2):
                for j in cutlass.range(i + 1, 3):
                    left = U[row // 3, i] * V[row % 3, j]
                    reverse_left = U[row // 3, j] * V[row % 3, i]
                    right = U[column // 3, i] * V[column % 3, j]
                    reverse_right = U[column // 3, j] * V[column % 3, i]
                    coupling = coefficient / (singular[i] * singular[j])
                    value += (
                        0.5
                        * max(mu + coupling, 0.0)
                        * (left + reverse_left)
                        * (right + reverse_right)
                    )
                    value += (
                        0.5
                        * max(mu - coupling, 0.0)
                        * (left - reverse_left)
                        * (right - reverse_right)
                    )
            cache[cell, 9 + 9 * row + column] = volume * value



@cute.jit
def gradient(full_positions, full_displacement, cell, matrix, displacement, *, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    nc = mpm_nodes - 1
    cx, cy, cz = cell // (nc * nc), cell // nc % nc, cell % nc
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            matrix[i, j] = matrix.element_type(0)
            if cutlass.const_expr(displacement is not None):
                displacement[i, j] = displacement.element_type(0)
    for corner in range(8):
        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
        node = (
            ((cx + bx) * mpm_nodes + cy + by)
            * mpm_nodes
            + cz
            + bz
        )
        for j in cutlass.range(3):
            sign = (2 * bx - 1 if j == 0 else (2 * by - 1 if j == 1 else 2 * bz - 1))
            for i in cutlass.range(3):
                matrix[i, j] += (
                    cutlass.Float32(full_positions[node, i])
                    * sign
                    / (4 * mpm_spacing)
                )
                if cutlass.const_expr(displacement is not None):
                    displacement[i, j] += (
                        cutlass.Float32(full_displacement[node, i])
                        * sign
                        / (4 * mpm_spacing)
                    )




@cute.kernel
def _grid_flags(mass: cute.Tensor, flags: cute.Tensor, grid_ids: cute.Tensor):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(mass, mode=[0]):
        flags[index + 1] = cutlass.Int32(cutlass.Float32(mass[index]) > 0)
        if index == 0:
            flags[0] = flags.element_type(0)
        if index < cute.size(grid_ids, mode=[0]):
            grid_ids[index] = grid_ids.element_type(-1)


@variants(())
@cute.jit
def grid_flags(mass: cute.Tensor, flags: cute.Tensor, grid_ids: cute.Tensor, stream: cuda.CUstream):
    count = cute.size(mass, mode=[0])
    if count > 0:
        _grid_flags(mass, flags, grid_ids).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _grid_status(mpm_status: cute.Tensor, status: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0 and cutlass.Int32(mpm_status[0]) != 0:
        cute.arch.atomic_or(status.iterator + cute.crd2idx((0, 2), status.layout), cutlass.Int32(32))


@variants(())
@cute.jit
def grid_status(mpm_status: cute.Tensor, status: cute.Tensor, stream: cuda.CUstream):
    _grid_status(mpm_status, status).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@cute.kernel
def _grid_embedding(keys: cute.Tensor, grid_map: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, mapped: cute.Tensor, embedding_counts: cute.Tensor):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(keys, mode=[0]):
        point, part = index // 4, index % 4
        node = cutlass.Int32(grid_map[cutlass.Int32(ids[point, part])])
        mapped_node = (node if cutlass.Float32(weights[point, part]) != 0 else -1)
        mapped[point, part] = mapped_node
        keys[index, 0] = cutlass.Uint32(mapped_node)
        if mapped_node >= 0:
            cute.arch.atomic_add(embedding_counts.iterator + cute.crd2idx(mapped_node + 1, embedding_counts.layout), cutlass.Int32(1))


@variants(())
@cute.jit
def grid_embedding(keys: cute.Tensor, grid_map: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, mapped: cute.Tensor, embedding_counts: cute.Tensor, stream: cuda.CUstream):
    count = cute.size(keys, mode=[0])
    if count > 0:
        _grid_embedding(keys, grid_map, ids, weights, mapped, embedding_counts).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _grid_compact(mass: cute.Tensor, grid_ids: cute.Tensor, scan: cute.Tensor, grid_map: cute.Tensor, layout: cute.Tensor, mpm_status: cute.Tensor, status: cute.Tensor, body_count: cutlass.Int32, fem_count: cutlass.Int32):
    size = cute.size(mass, mode=[0])
    capacity = cute.size(grid_ids, mode=[0])
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < size:
        rank = cutlass.Int32(scan[index])
        live = cutlass.Float32(mass[index]) > 0 and rank < capacity
        grid_map[index] = (rank if live else -1)
        if live:
            grid_ids[rank] = index
        if index == 0:
            active = min(cutlass.Int32(scan[size]), capacity)
            layout[0] = active
            layout[1] = active + fem_count
            layout[2] = active + fem_count + 2 * body_count
            if cutlass.Int32(scan[size]) > capacity:
                cute.arch.atomic_or(mpm_status.iterator, cutlass.Int32(512))
                cute.arch.atomic_or(status.iterator + cute.crd2idx((0, 2), status.layout), cutlass.Int32(64))


@variants(())
@cute.jit
def grid_compact(mass: cute.Tensor, grid_ids: cute.Tensor, scan: cute.Tensor, grid_map: cute.Tensor, layout: cute.Tensor, mpm_status: cute.Tensor, status: cute.Tensor, body_count: cutlass.Int32, fem_count: cutlass.Int32, stream: cuda.CUstream):
    count = cute.size(mass, mode=[0])
    if count > 0:
        _grid_compact(mass, grid_ids, scan, grid_map, layout, mpm_status, status, body_count, fem_count).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _grid_lift(displacement: cute.Tensor, layout: cute.Tensor, solution: cute.Tensor, grid_ids: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, world_displacement: cute.Tensor):
    count = cute.size(displacement, mode=[0])
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < count:
        for k in cutlass.range_constexpr(3):
            value = cutlass.Float32(0)
            if index < cutlass.Int32(layout[0]):
                value = cutlass.Float32(solution[index, k, 0])
            elif (
                index >= cute.size(grid_ids, mode=[0]) + cute.size(mapped, mode=[0])
            ):
                node = (
                    cutlass.Int32(layout[0])
                    + index
                    - cute.size(grid_ids, mode=[0])
                    - cute.size(mapped, mode=[0])
                )
                value = cutlass.Float32(solution[node, k, 0])
            elif index >= cute.size(grid_ids, mode=[0]):
                point = index - cute.size(grid_ids, mode=[0])
                for part in range(4):
                    node = cutlass.Int32(mapped[point, part])
                    if node >= 0:
                        value += (
                            cutlass.Float32(weights[point, part])
                            * cutlass.Float32(solution[node, k, 0])
                        )
            displacement[index, k, 0] = value
            if index < count - (cutlass.Int32(layout[2]) - cutlass.Int32(layout[1])):
                world_displacement[index, k] = value


@variants(())
@cute.jit
def grid_lift(displacement: cute.Tensor, layout: cute.Tensor, solution: cute.Tensor, grid_ids: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, world_displacement: cute.Tensor, stream: cuda.CUstream):
    count = cute.size(displacement, mode=[0])
    if count > 0:
        _grid_lift(displacement, layout, solution, grid_ids, mapped, weights, world_displacement).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _grid_expand(grid_map: cute.Tensor, full_positions: cute.Tensor, position_data: cute.Tensor, full_displacement: cute.Tensor, displacement: cute.Tensor, mpm_spacing: cutlass.Float32, mpm_nodes: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(grid_map, mode=[0]):
        node = cutlass.Int32(grid_map[index])
        for k in cutlass.range_constexpr(3):
            full_positions[index, k] = (cutlass.Float32(position_data[node, k]) if node >= 0 else mpm_spacing * coordinate(index, k, mpm_nodes=mpm_nodes))
            full_displacement[index, k] = (cutlass.Float32(displacement[node, k]) if node >= 0 else 0.0)



@variants(())
@cute.jit
def grid_expand(grid_map: cute.Tensor, full_positions: cute.Tensor, position_data: cute.Tensor, full_displacement: cute.Tensor, displacement: cute.Tensor, mpm_spacing: cutlass.Float32, mpm_nodes: cutlass.Int32, stream: cuda.CUstream):
    count = cute.size(grid_map, mode=[0])
    if count > 0:
        _grid_expand(grid_map, full_positions, position_data, full_displacement, displacement, mpm_spacing, mpm_nodes).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _grid_state(grid_v: cute.Tensor, mass: cute.Tensor, grid_map: cute.Tensor, position_data: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, grid_ids: cute.Tensor, surface_initial: cute.Tensor, mpm_status: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, world_target: cute.Tensor, velocity: cute.Tensor, mpm_target: cute.Tensor, finish: cutlass.Boolean, mpm_spacing: cutlass.Float32, mpm_dt: cutlass.Float32, mpm_nodes: cutlass.Int32, mpm_boundary: cutlass.Int32, mpm_gravity_x: cutlass.Float32, mpm_gravity_y: cutlass.Float32, mpm_gravity_z: cutlass.Float32):
    grid_n = cute.size(grid_v, mode=[0]) if finish else cute.size(mass, mode=[0])
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if finish:
        if index < grid_n:
            node = cutlass.Int32(grid_map[index])
            for k in cutlass.range_constexpr(3):
                grid_v[index, k] = ((
                        cutlass.Float32(position_data[node, k])
                        - mpm_spacing * coordinate(index, k, mpm_nodes=mpm_nodes)
                    )
                    / mpm_dt if node >= 0 else 0.0)
        if index < cute.size(ids, mode=[0]):
            for k in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for part in range(4):
                    grid = cutlass.Int32(ids[index, part])
                    node = cutlass.Int32(grid_map[grid])
                    if node >= 0:
                        value += weights[
                            index, part
                        ] * (
                            cutlass.Float32(position_data[node, k])
                            - mpm_spacing
                            * coordinate(grid, k, mpm_nodes=mpm_nodes)
                        )
                if (
                    abs(
                        cutlass.Float32(position_data[
                            cute.size(grid_ids, mode=[0]) + index, k
                        ])
                        - cutlass.Float32(surface_initial[index, k])
                        - value
                    )
                    > 2e-5 * mpm_spacing
                ):
                    cute.arch.atomic_or(mpm_status.iterator, cutlass.Int32(128))
        if index == 0 and cutlass.Int32(status[0, 2]) != 0:
            cute.arch.atomic_or(mpm_status.iterator, cutlass.Int32(256))
    else:
        if index < cute.size(grid_ids, mode=[0]):
            grid = cutlass.Int32(grid_ids[index])
            live = free_node(grid, mpm_nodes=mpm_nodes, mpm_boundary=mpm_boundary)
            integers[
                cutlass.Int32(integers[Field.particle_flags]) + index
            ] = cutlass.Int32(live)
            scalars[
                cutlass.Int32(integers[Field.particle_mass]) + index
            ] = (cutlass.Float32(mass[grid]) if grid >= 0 else 0.0)
            for k in cutlass.range_constexpr(3):
                value = (mpm_spacing * coordinate(grid, k, mpm_nodes=mpm_nodes) if grid >= 0 else 0.0)
                g = gravity_component(k, mpm_gravity_x=mpm_gravity_x, mpm_gravity_y=mpm_gravity_y, mpm_gravity_z=mpm_gravity_z)
                (
                    position_data[index, k],
                    world_target[index, k],
                ) = value, value
                velocity[index, k] = (mpm_target[grid, k] - mpm_dt * g if live else 0.0)
        if index < cute.size(ids, mode=[0]):
            vertex = cute.size(grid_ids, mode=[0]) + index
            live = cutlass.Int32(0)
            for part in range(4):
                grid = cutlass.Int32(ids[index, part])
                if cutlass.Float32(weights[index, part]) != 0 and free_node(grid, mpm_nodes=mpm_nodes, mpm_boundary=mpm_boundary):
                    if cutlass.Float32(mass[grid]) > 0:
                        live = cutlass.Int32(1)
            integers[cutlass.Int32(integers[Field.particle_flags]) + vertex] = live
            for k in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for part in range(4):
                    grid = cutlass.Int32(ids[index, part])
                    if free_node(grid, mpm_nodes=mpm_nodes, mpm_boundary=mpm_boundary):
                        if cutlass.Float32(mass[grid]) > 0:
                            value += (
                                cutlass.Float32(weights[index, part])
                                * cutlass.Float32(mpm_target[grid, k])
                            )
                vertex = cute.size(grid_ids, mode=[0]) + index
                surface_initial[index, k] = position_data[
                    vertex, k
                ]
                g = gravity_component(k, mpm_gravity_x=mpm_gravity_x, mpm_gravity_y=mpm_gravity_y, mpm_gravity_z=mpm_gravity_z)
                velocity[vertex, k] = (
                    value - mpm_dt * g
                )


@variants(())
@cute.jit
def grid_state(grid_v: cute.Tensor, mass: cute.Tensor, grid_map: cute.Tensor, position_data: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, grid_ids: cute.Tensor, surface_initial: cute.Tensor, mpm_status: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, world_target: cute.Tensor, velocity: cute.Tensor, mpm_target: cute.Tensor, finish: cutlass.Boolean, mpm_spacing: cutlass.Float32, mpm_dt: cutlass.Float32, mpm_nodes: cutlass.Int32, mpm_boundary: cutlass.Int32, mpm_gravity_x: cutlass.Float32, mpm_gravity_y: cutlass.Float32, mpm_gravity_z: cutlass.Float32, stream: cuda.CUstream):
    count = max(cute.size(grid_v, mode=[0]) if finish else cute.size(mass, mode=[0]), cute.size(ids, mode=[0]))
    if count > 0:
        _grid_state(grid_v, mass, grid_map, position_data, ids, weights, grid_ids, surface_initial, mpm_status, status, integers, scalars, world_target, velocity, mpm_target, finish, mpm_spacing, mpm_dt, mpm_nodes, mpm_boundary, mpm_gravity_x, mpm_gravity_y, mpm_gravity_z).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _scale_step(integration_displacement: cute.Tensor, displacement: cute.Tensor, fraction: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        v = _block * 128 + _lane
        for k in cutlass.range_constexpr(3):
            if v < cute.size(integration_displacement, mode=[1]):
                integration_displacement[0, v, k] *= cutlass.Float32(fraction[0])
            if v < cute.size(displacement, mode=[0]):
                displacement[v, k, 0] *= cutlass.Float32(fraction[0])


@variants(())
@cute.jit
def scale_step(integration_displacement: cute.Tensor, displacement: cute.Tensor, fraction: cute.Tensor, stream: cuda.CUstream):
    count = max(cute.size(integration_displacement, mode=[1]), cute.size(displacement, mode=[0]))
    if count > 0:
        _scale_step(integration_displacement, displacement, fraction).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _work(degrees: cute.Tensor, layout: cute.Tensor, bounds: cute.Tensor, unit_start: cute.Tensor, unit_size: cute.Tensor):
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(degrees, mode=[0]):
        degrees[index] = degrees.element_type(0)
    soft, nodes = cutlass.Int32(layout[1]), cutlass.Int32(layout[2])
    units = soft + (nodes - soft) // 2
    blocks = cute.size(bounds, mode=[0]) - 1
    if index <= blocks:
        unit = min(units, index * units // blocks)
        bounds[index] = 3 * min(unit, soft) + 6 * max(unit - soft, 0)
    if index < 3 * nodes:
        first = (index // 3 * 3 if index < 3 * soft else 3 * soft + (index - 3 * soft) // 6 * 6)
        unit_start[index] = first
        unit_size[index] = (3 if index < 3 * soft else 6)


@variants(())
@cute.jit
def work(degrees: cute.Tensor, layout: cute.Tensor, bounds: cute.Tensor, unit_start: cute.Tensor, unit_size: cute.Tensor, stream: cuda.CUstream):
    count = cute.size(unit_start, mode=[0])
    if count > 0:
        _work(degrees, layout, bounds, unit_start, unit_size).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _finish(layout: cute.Tensor, bounds: cute.Tensor, row_scan: cute.Tensor, grid_ids: cute.Tensor, ids: cute.Tensor, integers: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, diagnostic: cute.Tensor):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    if block == 0 and thread == 0:
        nodes, soft = cutlass.Int32(layout[2]), cutlass.Int32(layout[1])
        blocks = cute.size(bounds, mode=[0]) - 1
        previous = cutlass.Int32(0)
        bounds[0] = bounds.element_type(0)
        for part in range(1, blocks):
            target = cutlass.Int32(
                cutlass.Int64(cutlass.Int32(row_scan[nodes])) * part // blocks
            )
            low = cutlass.Int32(previous)
            high = cutlass.Int32(nodes)
            while low < high:
                middle = (low + high) // 2
                if cutlass.Int32(row_scan[middle]) < target:
                    low = middle + 1
                else:
                    high = middle
                    # Reserve room for every remaining row. Two nodes form
                    # one rigid unit; the two-node headroom preserves alignment.
            boundary = min(
                max(
                    max(previous, nodes - 94 * (blocks - part)),
                    min(low, previous + 94),
                ),
                nodes,
            )
            aligned = (boundary if boundary <= soft else soft + 2 * ((boundary - soft) // 2))
            bounds[part] = 3 * aligned
            previous = aligned
        bounds[blocks] = 3 * nodes
    for row in range(
        block * 128 + thread, cutlass.Int32(layout[1]),  128 * 128
    ):
        h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        vertex = geometry_row(layout, grid_ids, ids, row)
        free = (
            cutlass.Int32(integers[
                cutlass.Int32(integers[Field.particle_flags]) + vertex
            ])
            & 1
            != 0
        )
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                h[a, b] = inverse[3 * row + a, 3 + b]
        for a in cutlass.range_constexpr(3):
            inverse_row(h, inverse, row, a)
            if not free:
                rhs[3 * row + a] = 0.0
            valid = cutlass.Boolean(cute.math.isfinite(rhs[3 * row + a]))
            for b in cutlass.range_constexpr(3):
                inverse[3 * row + a, 3 + b] = 0.0
                if not free:
                    inverse[3 * row + a, b] = 0.0
                valid = valid and cute.math.isfinite(inverse[3 * row + a, b])
            if not valid:
                cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))


@variants(())
@cute.jit
def finish(layout: cute.Tensor, bounds: cute.Tensor, row_scan: cute.Tensor, grid_ids: cute.Tensor, ids: cute.Tensor, integers: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, diagnostic: cute.Tensor, stream: cuda.CUstream):
    _finish(layout, bounds, row_scan, grid_ids, ids, integers, inverse, rhs, diagnostic).launch(grid=(128, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _hex_tangent(parameters: cute.Tensor, centers: cute.Tensor, full_positions: cute.Tensor, full_displacement: cute.Tensor, stretch: cute.Tensor, status: cute.Tensor, cache: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    block = cute.arch.block_idx()[0]
    mu, lam = cutlass.Float32(parameters[0]), cutlass.Float32(parameters[1])
    for lane in range(cute.arch.thread_idx()[0], 64, cute.arch.block_dim()[0]):
        c = block * 64 + lane
        if c < cute.size(centers, mode=[0]):
            if cutlass.Float32(centers[c, 1]) > 0:
                L, F, A = local_arrays(3, (3, 3))
                gradient(full_positions, full_displacement, c, L, None, mpm_nodes=mpm_nodes, mpm_spacing=mpm_spacing)
                for i in cutlass.range(3):
                    for j in cutlass.range(3):
                        F[i, j] = F.element_type(0)
                        for k in cutlass.range(3):
                            F[i, j] += L[i, k] * cutlass.Float32(stretch[c, 3 * k + j])
                J = determinant(F)
                if not (J > 0 and J < 1e10):
                    cute.arch.atomic_or(status.iterator, cutlass.Int32(64))
                for i in cutlass.range(3):
                    for j in cutlass.range(3):
                        A[i, j] = cofactor(F, i, j) / max(J, 1e-20)
                        cache[c, 3 * i + j] = centers[
                            c, 1
                        ] * (
                            mu * F[i, j]
                            + (lam * cute.math.log(max(J, 1e-20)) - mu) * A[i, j]
                        )
                constitutive_psd(
                    F, mu, lam, cutlass.Float32(centers[c, 1]), cache, c
                )
            else:
                for k in range(90):
                    cache[c, k] = cache.element_type(0)


@variants(())
@cute.jit
def hex_tangent(parameters: cute.Tensor, centers: cute.Tensor, full_positions: cute.Tensor, full_displacement: cute.Tensor, stretch: cute.Tensor, status: cute.Tensor, cache: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(centers, mode=[0])
    if count > 0:
        _hex_tangent(parameters, centers, full_positions, full_displacement, stretch, status, cache, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(count, 64), 1, 1), block=(64, 1, 1), stream=stream)


@cute.kernel
def _hex_step_bound(centers: cute.Tensor, full_positions: cute.Tensor, full_displacement: cute.Tensor, fraction: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        c = block * 128 + lane
        if c < cute.size(centers, mode=[0]):
            if cutlass.Float32(centers[c, 1]) > 0:
                L, Delta = local_arrays(2, (3, 3))
                gradient(full_positions, full_displacement, c, L, Delta, mpm_nodes=mpm_nodes, mpm_spacing=mpm_spacing)
                det = determinant(L)
                norm2 = cutlass.Float32(0)
                for i in cutlass.range(3):
                    for j in cutlass.range(3):
                        value = cutlass.Float32(0)
                        for k in cutlass.range(3):
                            inv = cofactor(L, k, i) / max(det, 1e-20)
                            value += inv * Delta[k, j]
                        norm2 += value * value
                bound = min(1.0, 0.9 / max(cute.math.sqrt(norm2), 1e-20))
                cute.arch.atomic_fmin(fraction.iterator, bound)



@variants(())
@cute.jit
def hex_step_bound(centers: cute.Tensor, full_positions: cute.Tensor, full_displacement: cute.Tensor, fraction: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(centers, mode=[0])
    if count > 0:
        _hex_step_bound(centers, full_positions, full_displacement, fraction, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _columns(layout: cute.Tensor, row_scan: cute.Tensor, bits: cute.Tensor, metadata: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor):
    smem = SmemAllocator()
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    scan = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    carry = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    offsets = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
    for row in range(block, cutlass.Int32(layout[2]),  128):
        if (
            row_scan[cute.size(bits, mode=[0])]
            <= cute.size(metadata, mode=[0])
        ):
            if thread == 0:
                rows[4 * row] = cutlass.Int32(row_scan[row])
                rows[4 * row + 1] = cutlass.Int32(row_scan[row + 1])
                rows[4 * row + 2] = (
                    cutlass.Int32(row_scan[row + 1]) - cutlass.Int32(row_scan[row])
                )
                rows[4 * row + 3] = rows.element_type(0)
                carry[0] = cutlass.Int32(row_scan[row])
            cute.arch.sync_threads()
            if row < cutlass.Int32(layout[2]):
                for base in range(
                    0, cute.ceil_div(cutlass.Int32(layout[2]), 32),  128
                ):
                    initial_word, initial_at = bit_positions(
                        bits,
                        row,
                        base + thread,
                        cute.ceil_div(cutlass.Int32(layout[2]), 32),
                        scan,
                        offsets,
                        carry,
                        thread,
                    )
                    word = cutlass.Uint32(initial_word)
                    at = cutlass.Int32(initial_at)
                    while word != 0:
                        column = (base + thread) * 32 + cute.arch.popc((word & (cutlass.Uint32(0) - word)) - cutlass.Uint32(1))
                        word &= word - cutlass.Uint32(1)
                        metadata[at, 0] = column
                        metadata[at, 1] = (9 * at) << 2
                        at += 1
                    cute.arch.sync_threads()
                    if thread == 0:
                        carry[0] += offsets[1]
                    cute.arch.sync_threads()
        elif row == 0 and thread == 0:
            cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
            cute.arch.atomic_or(status.iterator, cutlass.Int32(1024))
        cute.arch.sync_threads()





@variants(())
@cute.jit
def columns(layout: cute.Tensor, row_scan: cute.Tensor, bits: cute.Tensor, metadata: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor, stream: cuda.CUstream):
    _columns(layout, row_scan, bits, metadata, rows, diagnostic, status).launch(grid=(128, 1, 1), block=(128, 1, 1), stream=stream)


@cute.jit
def mark_vertex(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, bits, vertex, *, solver_soft: cutlass.Int32):
    capacity = cute.size(grid_ids, mode=[0])
    if (
        vertex >= capacity
        and vertex < capacity + cute.size(ids, mode=[0])
    ):
        for part in range(4):
            node = cutlass.Int32(mapped[vertex - capacity, part])
            if node >= 0:
                cute.arch.atomic_or(bits.iterator + (node // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (node % 32))
    elif vertex >= solver_soft:
        body = cutlass.Int32(integers[cutlass.Int32(integers[Field.vertex_body]) + vertex])
        for part in cutlass.range_constexpr(2):
            node = cutlass.Int32(layout[1]) + 2 * body + part
            cute.arch.atomic_or(bits.iterator + (node // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (node % 32))
    elif vertex >= capacity + cute.size(ids, mode=[0]):
        node = (
            cutlass.Int32(layout[0])
            + vertex
            - capacity
            - cute.size(ids, mode=[0])
        )
        cute.arch.atomic_or(bits.iterator + (node // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (node % 32))


@cute.jit
def mark_contact(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, contact_ids: cute.Tensor, bits, slot, lane, *, solver_soft: cutlass.Int32):
    capacity = cute.size(grid_ids, mode=[0])
    for corner in cutlass.range_constexpr(4):
        vertex = cutlass.Int32(contact_ids[0, corner, slot])
        node = cutlass.Int32(-1)
        if (
            vertex >= capacity
            and vertex < capacity + cute.size(ids, mode=[0])
        ):
            if lane < 4:
                node = cutlass.Int32(mapped[vertex - capacity, lane])
        elif vertex >= solver_soft:
            if lane < 2:
                body = cutlass.Int32(integers[
                    cutlass.Int32(integers[Field.vertex_body]) + vertex
                ])
                node = cutlass.Int32(layout[1]) + 2 * body + lane
        elif (
            vertex >= capacity + cute.size(ids, mode=[0]) and lane == 0
        ):
            node = (
                cutlass.Int32(layout[0])
                + vertex
                - capacity
                - cute.size(ids, mode=[0])
            )
        if node >= 0:
            cute.arch.atomic_or(bits.iterator + (node // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (node % 32))


@cute.jit
def mark_contacts(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, contact_ids: cute.Tensor, contact_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, bits, vertex, thread, *, solver_soft: cutlass.Int32):
    for at in range(
        cutlass.Int32(contact_offsets[0, vertex]) + thread // 4,
        cutlass.Int32(contact_ends[0, vertex]),
         32,
    ):
        mark_contact(grid_ids, ids, mapped, integers, layout, contact_ids, bits, cutlass.Int32(contact_sources[0, at]) // 4, thread % 4, solver_soft=solver_soft)


@cute.jit
def mark_vertex_contacts(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, contact_ids: cute.Tensor, contact_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, bits, vertex, lane, *, solver_soft: cutlass.Int32):
    for entry in range(
        cutlass.Int32(contact_offsets[0, vertex]),
        cutlass.Int32(contact_ends[0, vertex]),
    ):
        mark_contact(grid_ids, ids, mapped, integers, layout, contact_ids, bits, cutlass.Int32(contact_sources[0, entry]) // 4, lane, solver_soft=solver_soft)


@cute.kernel
def _support(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, contact_ids: cute.Tensor, contact_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, grid_bits: cute.Tensor, grid_map: cute.Tensor, embedding_scan: cute.Tensor, embedding_order: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, body_ranges: cute.Tensor, degrees: cute.Tensor, mpm_nodes: cutlass.Int32, solver_soft: cutlass.Int32):
    smem = SmemAllocator()
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    # The first 16 bytes belong to the warp totals.
    bits = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Uint32) + 4, cute.make_layout(cute.size(grid_bits, mode=[1])))
    totals = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    for row in range(block, cutlass.Int32(layout[2]),  128):
        for word in range(
            thread, cute.ceil_div(cutlass.Int32(layout[2]), 32),  128
        ):
            bits[word] = cutlass.Uint32(0)
        cute.arch.sync_threads()
        if row < cutlass.Int32(layout[2]):
            if thread == 0:
                cute.arch.atomic_or(bits.iterator + (row // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (row % 32))
            if row < cutlass.Int32(layout[0]):
                grid = cutlass.Int32(grid_ids[row])
                if thread < 27:
                    x = coordinate(grid, 0, mpm_nodes=mpm_nodes) + thread // 9 - 1
                    y = coordinate(grid, 1, mpm_nodes=mpm_nodes) + thread // 3 % 3 - 1
                    z = coordinate(grid, 2, mpm_nodes=mpm_nodes) + thread % 3 - 1
                    if (
                        x >= 0
                        and y >= 0
                        and z >= 0
                        and x < mpm_nodes
                        and y < mpm_nodes
                        and z < mpm_nodes
                    ):
                        node = cutlass.Int32(grid_map[
                            (x * mpm_nodes + y)
                            * mpm_nodes
                            + z
                        ])
                        if node >= 0:
                            cute.arch.atomic_or(bits.iterator + (node // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (node % 32)
                            )
                for at in range(
                    cutlass.Int32(embedding_scan[row]) + thread // 4,
                    cutlass.Int32(embedding_scan[row + 1]),
                     32,
                ):
                    embedded_vertex = (
                        cute.size(grid_ids, mode=[0])
                        + cutlass.Int32(embedding_order[at]) // 4
                    )
                    mark_vertex_contacts(grid_ids, ids, mapped, integers, layout, contact_ids, contact_offsets, contact_ends, contact_sources, bits, embedded_vertex, thread % 4, solver_soft=solver_soft)
            elif row < cutlass.Int32(layout[1]):
                material_vertex = geometry_row(layout, grid_ids, ids, row)
                for at in range(
                    cutlass.Int32(material_rows[material_vertex]) + thread,
                    cutlass.Int32(material_rows[material_vertex + 1]),
                     128,
                ):
                    mark_vertex(grid_ids, ids, mapped, integers, layout, bits, material_columns[at], solver_soft=solver_soft)
                mark_contacts(grid_ids, ids, mapped, integers, layout, contact_ids, contact_offsets, contact_ends, contact_sources, bits, material_vertex, thread, solver_soft=solver_soft)
            else:
                for column in range(
                    cutlass.Int32(layout[1]) + thread,
                    cutlass.Int32(layout[2]),
                     128,
                ):
                    cute.arch.atomic_or(bits.iterator + (column // 32) * cute.get(bits.stride, mode=[0]), cutlass.Uint32(1) << (column % 32)
                    )
                body = (row - cutlass.Int32(layout[1])) // 2
                for body_vertex in range(
                    solver_soft + body_ranges[body] + thread // 4,
                    solver_soft + body_ranges[body + 1],
                     32,
                ):
                    mark_vertex_contacts(grid_ids, ids, mapped, integers, layout, contact_ids, contact_offsets, contact_ends, contact_sources, bits, body_vertex, thread % 4, solver_soft=solver_soft)
        cute.arch.sync_threads()
        total = cutlass.Int32(0)
        for word in range(
            thread, cute.ceil_div(cutlass.Int32(layout[2]), 32),  128
        ):
            grid_bits[row, word] = bits[word]
            total += cutlass.Int32(cute.arch.popc(bits[word]))
        for level in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_down(total, 16 >> level)
        if thread % 32 == 0:
            totals[thread // 32] = total
        cute.arch.sync_threads()
        if thread == 0:
            degrees[row + 1] = (
                totals[0] + totals[1] + totals[2] + totals[3]
            )
            if row == 0:
                degrees[0] = degrees.element_type(0)
        cute.arch.sync_threads()



@variants(())
@cute.jit
def support(grid_ids: cute.Tensor, ids: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, layout: cute.Tensor, contact_ids: cute.Tensor, contact_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, grid_bits: cute.Tensor, grid_map: cute.Tensor, embedding_scan: cute.Tensor, embedding_order: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, body_ranges: cute.Tensor, degrees: cute.Tensor, mpm_nodes: cutlass.Int32, solver_soft: cutlass.Int32, stream: cuda.CUstream):
    shared = cute.ceil_div(cute.size(grid_bits, mode=[1]) * 4, 16) * 16 + 16
    _support(grid_ids, ids, mapped, integers, layout, contact_ids, contact_offsets, contact_ends, contact_sources, grid_bits, grid_map, embedding_scan, embedding_order, material_rows, material_columns, body_ranges, degrees, mpm_nodes, solver_soft).launch(grid=(128, 1, 1), block=(128, 1, 1), smem=shared, stream=stream)


@cute.kernel
def _contact(trial: cute.Tensor, control: cute.Tensor, history_data: cute.Tensor, history_rows: cute.Tensor, contact_inputs: cute.Tensor, coefficients: cute.Tensor, diagnostic: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor, rhs: cute.Tensor, rows: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, status: cute.Tensor, analytic: cutlass.Boolean, solver_soft: cutlass.Int32):
    smem = SmemAllocator()
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    contact_nodes = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((16,), order=(0,)))
    contact_order = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((16,), order=(0,)))
    contact_jacobian = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((16, 3, 3), order=(2, 1, 0)))
    contact_diagonal = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((16,), order=(0,)))
    contact_stiffness = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 3), order=(1, 0)))
    contact_force = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    contact_scan = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    contact_count = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    if diagnostic[0, 0] == 0:
        for item in range(
            block,
            min(
                control[0, 1],
                cute.size(contact_inputs, mode=[1]),
            ),
             128,
        ):
            slot = cutlass.Int32(history_rows[0, item])
            if slot >= 0:
                if thread < 9:
                    contact_stiffness[thread // 3, thread % 3] = (
                        contact_inputs
                    )[0, slot, 11 + sym_index(thread // 3, thread % 3, 3)]
                if thread < 3:
                    contact_force[thread] = contact_inputs[
                        0, slot, 8 + thread
                    ]
                point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                if thread < 16:
                    corner, part = thread // 4, thread % 4
                    vertex = cutlass.Float32(contact_inputs[0, slot, corner]).bitcast(cutlass.Int32)
                    weight = cutlass.Float32(0)
                    first = cutlass.Boolean(True)
                    for other in cutlass.range_constexpr(4):
                        if (
                            cutlass.Float32(contact_inputs[0, slot, other]).bitcast(cutlass.Int32)
                            == vertex
                        ):
                            weight += contact_inputs[0, slot, 4 + other]
                            if other < corner:
                                first = False
                    if not first:
                        weight = cutlass.Float32(0)
                    node = cutlass.Int32(-1)
                    scale = cutlass.Float32(0)
                    for a in cutlass.range_constexpr(3):
                        for b in cutlass.range_constexpr(3):
                            contact_jacobian[thread, a, b] = contact_jacobian.element_type(0)
                    if vertex >= 0:
                        if vertex < solver_soft:
                            if (
                                vertex
                                < cute.size(grid_ids, mode=[0])
                                + cute.size(ids, mode=[0])
                            ):
                                proxy = vertex - cute.size(grid_ids, mode=[0])
                                node = cutlass.Int32(mapped[proxy, part])
                                scale = (
                                    weight
                                    * cutlass.Float32(weights[
                                        proxy, part
                                    ])
                                )
                            elif part == 0:
                                node = (
                                    cutlass.Int32(layout[0])
                                    + vertex
                                    - cute.size(grid_ids, mode=[0])
                                    - cute.size(ids, mode=[0])
                                )
                                scale = weight
                            for a in cutlass.range_constexpr(3):
                                contact_jacobian[thread, a, a] = scale
                        elif part < 2:
                            body = cutlass.Int32(integers[
                                0,
                                cutlass.Int32(integers[0, Field.vertex_body])
                                + vertex,
                            ])
                            node = cutlass.Int32(layout[1]) + 2 * body + part
                            contact_point(
                                positions, history_data, trial,
                                slot, corner, vertex, point, analytic
                            )
                            for a in cutlass.range_constexpr(3):
                                point[a] = weight * (
                                    point[a] - trial[0, body, a]
                                )
                            for a in cutlass.range_constexpr(3):
                                for b in cutlass.range_constexpr(3):
                                    contact_jacobian[thread, a, b] = (
                                        (weight * cutlass.Float32(a == b) if part == 0 else jacobian(point, a, b + 3))
                                    )
                    contact_nodes[thread] = node
                    contact_diagonal[thread] = scale * scale
                cute.arch.sync_threads()
                combined = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                diagonal = cutlass.Float32(0)
                unique = cutlass.Boolean(thread < 16)
                for a in cutlass.range_constexpr(3):
                    for b in cutlass.range_constexpr(3):
                        combined[a, b] = combined.element_type(0)
                if thread < 16:
                    own = contact_nodes[thread]
                    unique = own >= 0
                    for other in range(16):
                        if contact_nodes[other] == own:
                            if other < thread:
                                unique = False
                            diagonal += contact_diagonal[other]
                            for a in cutlass.range_constexpr(3):
                                for b in cutlass.range_constexpr(3):
                                    combined[a, b] += contact_jacobian[
                                        other, a, b
                                    ]
                    if own >= cutlass.Int32(layout[0]) and own < cutlass.Int32(layout[1]):
                        diagonal = combined[0, 0] * combined[0, 0]
                cute.arch.sync_threads()
                scan = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
                block_scan(cutlass.Int32(unique), contact_scan, scan, thread, 32)
                if unique:
                    contact_order[scan[0]] = thread
                    contact_diagonal[thread] = diagonal
                    for a in cutlass.range_constexpr(3):
                        for b in cutlass.range_constexpr(3):
                            contact_jacobian[thread, a, b] = combined[a, b]
                if thread == 0:
                    contact_count[0] = scan[1]
                cute.arch.sync_threads()
                count = contact_count[0]
                for pair_index in range(thread, count * count,  32):
                    left = contact_order[pair_index // count]
                    right = contact_order[pair_index % count]
                    row, column = contact_nodes[left], contact_nodes[right]
                    if row < cutlass.Int32(layout[1]) and row <= column:
                        at = find_column(
                            metadata,
                            cutlass.Int32(rows[4 * row]),
                            cutlass.Int32(rows[4 * row + 1]),
                            column,
                        )
                        found = cutlass.Boolean(False)
                        if at < cutlass.Int32(rows[4 * row + 1]):
                            found = metadata[at, 0] == column
                        if found:
                            for a in cutlass.range_constexpr(3):
                                for b in cutlass.range_constexpr(3):
                                    value = cutlass.Float32(0)
                                    if column < cutlass.Int32(layout[1]):
                                        value = (
                                            contact_jacobian[left, 0, 0]
                                            * contact_stiffness[a, b]
                                            * contact_jacobian[right, 0, 0]
                                        )
                                    else:
                                        for k in cutlass.range_constexpr(3):
                                            value += (
                                                contact_jacobian[left, 0, 0]
                                                * contact_stiffness[a, k]
                                                * contact_jacobian[right, k, b]
                                            )
                                    cute.arch.atomic_add(coefficients.iterator + (9 * at + 3 * a + b) * cute.get(coefficients.stride, mode=[0]),
                                        value,
                                    )
                        else:
                            cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
                            cute.arch.atomic_or(status.iterator, cutlass.Int32(2048))
                if thread < count:
                    index = contact_order[thread]
                    row = contact_nodes[index]
                    if row < cutlass.Int32(layout[1]):
                        for a in cutlass.range_constexpr(3):
                            force = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                force += (
                                    contact_jacobian[index, k, a]
                                    * contact_force[k]
                                )
                            cute.arch.atomic_add(rhs.iterator + (3 * row + a) * cute.get(rhs.stride, mode=[0]), force)
                            for b in cutlass.range_constexpr(3):
                                cute.arch.atomic_add(inverse.iterator + (3 * row + a) * cute.get(inverse.stride, mode=[0]) + (3 + b) * cute.get(inverse.stride, mode=[1]),
                                    contact_diagonal[index]
                                    * contact_stiffness[a, b],
                                )
                cute.arch.sync_threads()



@variants(())
@cute.jit
def contact(trial: cute.Tensor, control: cute.Tensor, history_data: cute.Tensor, history_rows: cute.Tensor, contact_inputs: cute.Tensor, coefficients: cute.Tensor, diagnostic: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor, rhs: cute.Tensor, rows: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, status: cute.Tensor, analytic: cutlass.Boolean, solver_soft: cutlass.Int32, stream: cuda.CUstream):
    _contact(trial, control, history_data, history_rows, contact_inputs, coefficients, diagnostic, inverse, metadata, rhs, rows, grid_ids, layout, mapped, integers, positions, ids, weights, status, analytic, solver_soft).launch(grid=(128, 1, 1), block=(32, 1, 1), smem=1024, stream=stream)


@cute.jit
def material_block(factors: cute.Tensor, elements: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, vertex, column, h, *, tri_count: cutlass.Int32):
    for at in range(
        cutlass.Int32(material_offsets[vertex]), cutlass.Int32(material_offsets[vertex + 1])
    ):
        code = cutlass.Int32(incidence[at])
        element, corner = code // 4, code % 4
        for other in range(
            (3 if element < tri_count else 4)
        ):
            if cutlass.Int32(elements[element, other]) == column:
                factor_add(
                    factors,
                    element,
                    corner,
                    other,
                    h,
                    tri_count,
                )


@cute.jit
def bulk_gradient(bulk, corner, axis, x, y, z, *, mpm_spacing: cutlass.Float32):
    return (
        (2 * x - 1) * bulk.stretch[corner, axis]
        + (2 * y - 1) * bulk.stretch[corner, 3 + axis]
        + (2 * z - 1) * bulk.stretch[corner, 6 + axis]
    ) / (4 * mpm_spacing)


@cute.jit
def bulk_block(bulk, grid, other, h, *, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    nc = mpm_nodes - 1
    for corner in range(8):
        x = coordinate(grid, 0, mpm_nodes=mpm_nodes) - corner // 4
        y = coordinate(grid, 1, mpm_nodes=mpm_nodes) - corner // 2 % 2
        z = coordinate(grid, 2, mpm_nodes=mpm_nodes) - corner % 2
        ox, oy, oz = (
            coordinate(other, 0, mpm_nodes=mpm_nodes) - x,
            coordinate(other, 1, mpm_nodes=mpm_nodes) - y,
            coordinate(other, 2, mpm_nodes=mpm_nodes) - z,
        )
        if (
            (x >= 0) & (y >= 0) & (z >= 0)
            & (x < nc) & (y < nc) & (z < nc)
            & (ox >= 0) & (oy >= 0) & (oz >= 0)
            & (ox < 2) & (oy < 2) & (oz < 2)
        ):
            left, right = local_arrays(2)
            for k in cutlass.range_constexpr(3):
                left[k] = bulk_gradient(
                    bulk, corner, k, corner // 4, corner // 2 % 2, corner % 2
                , mpm_spacing=mpm_spacing)
                right[k] = bulk_gradient(bulk, corner, k, ox, oy, oz, mpm_spacing=mpm_spacing)
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            h[a, b] += (
                                left[k]
                                * bulk.cache[
                                    corner, 9 + (3 * a + k) * 9 + 3 * b + j
                                ]
                                * right[j]
                            )


@cute.jit
def bulk_force(bulk, grid, force, *, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    nc = mpm_nodes - 1
    for corner in range(8):
        x = coordinate(grid, 0, mpm_nodes=mpm_nodes) - corner // 4
        y = coordinate(grid, 1, mpm_nodes=mpm_nodes) - corner // 2 % 2
        z = coordinate(grid, 2, mpm_nodes=mpm_nodes) - corner % 2
        if x >= 0 and y >= 0 and z >= 0 and x < nc and y < nc and z < nc:
            for k in cutlass.range_constexpr(3):
                weight = bulk_gradient(
                    bulk, corner, k, corner // 4, corner // 2 % 2, corner % 2
                , mpm_spacing=mpm_spacing)
                for a in cutlass.range_constexpr(3):
                    force[a] -= bulk.cache[corner, 3 * a + k] * weight


@cute.jit
def _numeric_soft(forces, factors, inverse, rhs, grid_ids, layout, integers, positions, scalars, elements, incidence, material_offsets, ids, mpm_nodes, mpm_dt, mpm_spacing, tri_count, bulk, row, vertex, column, h, block_precondition, block_force):
    if row < cutlass.Int32(layout[0]):
        if column < cutlass.Int32(layout[0]):
            bulk_block(
                bulk,
                cutlass.Int32(grid_ids[row]),
                cutlass.Int32(grid_ids[column]),
                h,
             mpm_nodes=mpm_nodes, mpm_spacing=mpm_spacing)
        if column == row:
            bulk_force(
                bulk, cutlass.Int32(grid_ids[row]), block_force
            , mpm_nodes=mpm_nodes, mpm_spacing=mpm_spacing)
            for block_a in cutlass.range_constexpr(3):
                for block_b in cutlass.range_constexpr(3):
                    block_precondition[block_a, block_b] = (
                        h[block_a, block_b]
                    )
    else:
        if column < cutlass.Int32(layout[1]):
            material_block(factors, elements, incidence, material_offsets,
                vertex, geometry_row(layout, grid_ids, ids, column), h
            , tri_count=tri_count)
        if column == row:
            for block_a in cutlass.range_constexpr(3):
                for block_entry in range(
                    cutlass.Int32(material_offsets[vertex]),
                    cutlass.Int32(material_offsets[vertex + 1]),
                ):
                    block_code = cutlass.Int32(incidence[block_entry])
                    block_force[block_a] += forces[
                        3 * (block_code % 4) + block_a,
                        block_code // 4,
                    ]
                for block_b in cutlass.range_constexpr(3):
                    block_precondition[block_a, block_b] = (
                        h[block_a, block_b]
                    )
    if column == row:
        block_mass = cutlass.Float32(scalars[
            0,
            cutlass.Int32(integers[
                0, Field.particle_mass
            ])
            + vertex,
        ]) / (mpm_dt * mpm_dt)
        block_free = (
            cutlass.Int32(integers[
                0,
                cutlass.Int32(integers[
                    0, Field.particle_flags
                ])
                + vertex,
            ])
            & 1
            != 0
        )
        for block_a in cutlass.range_constexpr(3):
            h[block_a, block_a] += block_mass
            block_precondition[block_a, block_a] += (
                block_mass
            )
        for block_a in cutlass.range_constexpr(3):
            block_force[block_a] += block_mass * (
                cutlass.Float32(scalars[
                    0,
                    cutlass.Int32(integers[
                        0, Field.inertia
                    ])
                    + 3 * vertex
                    + block_a,
                ])
                - cutlass.Float32(positions[
                    0, vertex, block_a
                ])
            )
            rhs[3 * row + block_a] = (block_force[block_a] if block_free else 0.0)
            for block_b in cutlass.range_constexpr(3):
                inverse[
                    3 * row + block_a, 3 + block_b
                ] = block_precondition[block_a, block_b]
                if not block_free:
                    inverse[
                        3 * row + block_a, block_b
                    ] = cutlass.Float32(0)


@cute.jit
def _numeric_rigid(mass_matrix, body_mode, body_partial, body_ranges, trial, history_data, history_ids, history_weights, contact_inputs, contact_ends, contact_sources, layout, integers, positions, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, contact_offsets, analytic, solver_soft, peers, row, column, h):
    block_result = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    block_body, block_part = (
        (row - cutlass.Int32(layout[1])) // 2,
        (row - cutlass.Int32(layout[1])) % 2,
    )
    block_peer, block_other = (
        (column - cutlass.Int32(layout[1])) // 2,
        (column - cutlass.Int32(layout[1])) % 2,
    )
    for block_a in cutlass.range_constexpr(3):
        for block_b in cutlass.range_constexpr(3):
            body_coefficient(
                body_mode, mass_matrix, body_ranges, body_partial, joint_offsets, joint_partial, joint_entries, joint_ids, joint_cross, contact_offsets, contact_ends, contact_sources, history_ids, integers, contact_inputs, positions, history_data, trial, history_weights,
                solver_soft,
                block_body,
                3 * block_part + block_a,
                block_peer,
                3 * block_other + block_b,
                peers,
                block_result,
                analytic,
            )
            h[block_a, block_b] = block_result[0]



@cute.jit
def _numeric_block(mass_matrix, body_mode, body_partial, body_ranges, trial, history_data, history_ids, history_weights, contact_inputs, coefficients, contact_ends, contact_sources, diagnostic, forces, factors, inverse, metadata, rhs, rows, grid_ids, layout, integers, positions, scalars, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, contact_offsets, elements, incidence, material_offsets, ids, status, analytic, mpm_nodes, mpm_dt, solver_soft, mpm_spacing, tri_count, bulk, peers, row, vertex, at, column):
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    block_precondition = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    block_force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for block_a in cutlass.range_constexpr(3):
        block_force[block_a] = block_force.element_type(0)
        for block_b in cutlass.range_constexpr(3):
            (
                h[block_a, block_b],
                block_precondition[block_a, block_b],
            ) = cutlass.Float32(0), cutlass.Float32(0)
    if row < cutlass.Int32(layout[1]):
        _numeric_soft(forces, factors, inverse, rhs, grid_ids, layout, integers, positions, scalars, elements, incidence, material_offsets, ids, mpm_nodes, mpm_dt, mpm_spacing, tri_count, bulk, row, vertex, column, h, block_precondition, block_force)
    else:
        _numeric_rigid(mass_matrix, body_mode, body_partial, body_ranges, trial, history_data, history_ids, history_weights, contact_inputs, contact_ends, contact_sources, layout, integers, positions, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, contact_offsets, analytic, solver_soft, peers, row, column, h)
    for a in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            coefficients[9 * at + 3 * a + b] = h[a, b]
    if column != row:
        reverse = find_column(
            metadata,
            cutlass.Int32(rows[4 * column]),
            cutlass.Int32(rows[4 * column + 1]),
            row,
        )
        found = cutlass.Boolean(False)
        if reverse < cutlass.Int32(rows[4 * column + 1]):
            found = metadata[reverse, 0] == row
        if found:
            metadata[reverse, 1] = ((9 * at) << 2) | 1
        else:
            cute.arch.atomic_or(status.iterator, cutlass.Int32(2048))
            cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))



@cute.kernel
def _numeric(body_inverse: cute.Tensor, mass_matrix: cute.Tensor, body_mode: cute.Tensor, body_partial: cute.Tensor, body_ranges: cute.Tensor, trial: cute.Tensor, history_data: cute.Tensor, history_ids: cute.Tensor, history_weights: cute.Tensor, contact_inputs: cute.Tensor, coefficients: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, diagnostic: cute.Tensor, forces: cute.Tensor, factors: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, rows: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor, joint_cross: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_offsets: cute.Tensor, joint_partial: cute.Tensor, contact_offsets: cute.Tensor, elements: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, cache: cute.Tensor, ids: cute.Tensor, status: cute.Tensor, stretch: cute.Tensor, analytic: cutlass.Boolean, mpm_nodes: cutlass.Int32, mpm_dt: cutlass.Float32, solver_soft: cutlass.Int32, mpm_spacing: cutlass.Float32, tri_count: cutlass.Int32):
    smem = SmemAllocator()

    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    bulk = MPMBulkData(
        cache=smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 90), order=(1, 0))),
        stretch=smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 9), order=(1, 0))),
    )
    # Bulk cache and stretch occupy the first 3168 shared bytes.
    peers = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + 792, cute.make_layout(cute.size(body_mode, mode=[0])))
    for row in range(block, cutlass.Int32(layout[2]), 128):
        if row < cutlass.Int32(layout[0]):
            grid = cutlass.Int32(grid_ids[row])
            for at in range(thread, 8 * 99,  64):
                corner, entry = at // 99, at % 99
                x = coordinate(grid, 0, mpm_nodes=mpm_nodes) - corner // 4
                y = coordinate(grid, 1, mpm_nodes=mpm_nodes) - corner // 2 % 2
                z = coordinate(grid, 2, mpm_nodes=mpm_nodes) - corner % 2
                if (
                    x >= 0
                    and y >= 0
                    and z >= 0
                    and x < mpm_nodes - 1
                    and y < mpm_nodes - 1
                    and z < mpm_nodes - 1
                ):
                    cell = (x * (mpm_nodes - 1) + y) * (
                        mpm_nodes - 1
                    ) + z
                    if entry < 90:
                        bulk.cache[corner, entry] = cache[cell, entry]
                    else:
                        bulk.stretch[corner, entry - 90] = stretch[
                            cell, entry - 90
                        ]
        for at in range(thread, cute.size(body_mode, mode=[0]),  64):
            peers[at] = peers.element_type(1)
        cute.arch.sync_threads()
        if cutlass.Int32(status[0]) != 0 and row == 0 and thread == 0:
            cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
        if (
            row < cutlass.Int32(layout[2])
            and diagnostic[0, 0] == 0
            and cutlass.Int32(status[0]) == 0
        ):
            vertex = geometry_row(layout, grid_ids, ids, row)
            for at in range(
                cutlass.Int32(rows[4 * row]) + thread,
                cutlass.Int32(rows[4 * row + 1]),
                 64,
            ):
                column = cutlass.Int32(metadata[at, 0])
                if column >= row:
                    _numeric_block(mass_matrix, body_mode, body_partial, body_ranges, trial, history_data, history_ids, history_weights, contact_inputs, coefficients, contact_ends, contact_sources, diagnostic, forces, factors, inverse, metadata, rhs, rows, grid_ids, layout, integers, positions, scalars, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, contact_offsets, elements, incidence, material_offsets, ids, status, analytic, mpm_nodes, mpm_dt, solver_soft, mpm_spacing, tri_count, bulk, peers, row, vertex, at, column)
            if row >= cutlass.Int32(layout[1]) and thread < 3:
                body, part = (
                    (row - cutlass.Int32(layout[1])) // 2,
                    (row - cutlass.Int32(layout[1])) % 2,
                )
                rhs[3 * row + thread] = residual[
                    solver_soft + 2 * body + part, thread, 0
                ]
                for b in cutlass.range_constexpr(6):
                    inverse[3 * row + thread, b] = body_inverse[
                        body, 3 * part + thread, b, 0
                    ]
        cute.arch.sync_threads()



@variants(())
@cute.jit
def numeric(body_inverse: cute.Tensor, mass_matrix: cute.Tensor, body_mode: cute.Tensor, body_partial: cute.Tensor, body_ranges: cute.Tensor, trial: cute.Tensor, history_data: cute.Tensor, history_ids: cute.Tensor, history_weights: cute.Tensor, contact_inputs: cute.Tensor, coefficients: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, diagnostic: cute.Tensor, forces: cute.Tensor, factors: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, rows: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor, joint_cross: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_offsets: cute.Tensor, joint_partial: cute.Tensor, contact_offsets: cute.Tensor, elements: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, cache: cute.Tensor, ids: cute.Tensor, status: cute.Tensor, stretch: cute.Tensor, analytic: cutlass.Boolean, mpm_nodes: cutlass.Int32, mpm_dt: cutlass.Float32, solver_soft: cutlass.Int32, mpm_spacing: cutlass.Float32, tri_count: cutlass.Int32, stream: cuda.CUstream):
    shared = cute.ceil_div(cute.size(body_mode, mode=[0]) * 4, 16) * 16 + 3168
    _numeric(body_inverse, mass_matrix, body_mode, body_partial, body_ranges, trial, history_data, history_ids, history_weights, contact_inputs, coefficients, contact_ends, contact_sources, diagnostic, forces, factors, inverse, metadata, residual, rhs, rows, grid_ids, layout, integers, positions, scalars, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, contact_offsets, elements, incidence, material_offsets, cache, ids, status, stretch, analytic, mpm_nodes, mpm_dt, solver_soft, mpm_spacing, tri_count).launch(grid=(128, 1, 1), block=(64, 1, 1), smem=shared, stream=stream)




from cutlass.runtime import make_fake_stream



@cute.kernel
def _bulk_diagonal(forces: cute.Tensor, factors: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor, elements: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, cache: cute.Tensor, ids: cute.Tensor, stretch: cute.Tensor, diagonal: cute.Tensor, diagnostic: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_dt: cutlass.Float32, mpm_spacing: cutlass.Float32, tri_count: cutlass.Int32):
    smem = SmemAllocator()
    bulk = MPMBulkData(cache=smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 90), order=(1, 0))), stretch=smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((8, 9), order=(1, 0))))
    thread = cute.arch.thread_idx()[0]
    for row in range(cute.arch.block_idx()[0], cutlass.Int32(layout[1]), 128):
        if row < cutlass.Int32(layout[0]):
            grid = cutlass.Int32(grid_ids[row])
            for at in range(thread, 8 * 99, 64):
                corner, entry = at // 99, at % 99
                x = coordinate(grid, 0, mpm_nodes=mpm_nodes) - corner // 4
                y = coordinate(grid, 1, mpm_nodes=mpm_nodes) - corner // 2 % 2
                z = coordinate(grid, 2, mpm_nodes=mpm_nodes) - corner % 2
                if x >= 0 and y >= 0 and z >= 0 and x < mpm_nodes - 1 and y < mpm_nodes - 1 and z < mpm_nodes - 1:
                    cell = (x * (mpm_nodes - 1) + y) * (mpm_nodes - 1) + z
                    if entry < 90:
                        bulk.cache[corner, entry] = cache[cell, entry]
                    else:
                        bulk.stretch[corner, entry - 90] = stretch[cell, entry - 90]
        cute.arch.sync_threads()
        if thread == 0:
            vertex = geometry_row(layout, grid_ids, ids, row)
            h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            pre = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for a in cutlass.range_constexpr(3):
                force[a] = 0.0
                for b in cutlass.range_constexpr(3):
                    h[a, b], pre[a, b] = 0.0, 0.0
            _numeric_soft(forces, factors, inverse, rhs, grid_ids, layout, integers, positions, scalars, elements, incidence, material_offsets, ids, mpm_nodes, mpm_dt, mpm_spacing, tri_count, bulk, row, vertex, row, h, pre, force)
            free = (cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + vertex]) & 1) != 0
            for a in cutlass.range_constexpr(3):
                value = h[a, a] if free else cutlass.Float32(0.0)
                diagonal[0, 3 * row + a] = value
                if free and (value <= 0 or not cute.math.isfinite(value)):
                    cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()

@variants(())
@cute.jit
def bulk_diagonal(forces: cute.Tensor, factors: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor, elements: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, cache: cute.Tensor, ids: cute.Tensor, stretch: cute.Tensor, diagonal: cute.Tensor, diagnostic: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_dt: cutlass.Float32, mpm_spacing: cutlass.Float32, tri_count: cutlass.Int32, stream: cuda.CUstream):
    _bulk_diagonal(forces, factors, inverse, rhs, grid_ids, layout, integers, positions, scalars, elements, incidence, material_offsets, cache, ids, stretch, diagonal, diagnostic, mpm_nodes, mpm_dt, mpm_spacing, tri_count).launch(grid=(128, 1, 1), block=(64, 1, 1), stream=stream)

@cute.kernel
def _compact_body_bulk(diagonal: cute.Tensor, layout: cute.Tensor, geometry_soft: cutlass.Int32, bodies: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        for i in range(6 * bodies):
            diagonal[0, 3 * cutlass.Int32(layout[1]) + i] = diagonal[0, 3 * geometry_soft + i]

@variants(())
@cute.jit
def compact_body_bulk(diagonal: cute.Tensor, layout: cute.Tensor, geometry_soft: cutlass.Int32, bodies: cutlass.Int32, stream: cuda.CUstream):
    if bodies > 0:
        _compact_body_bulk(diagonal, layout, geometry_soft, bodies).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@cute.kernel
def _plane_blocks(integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_tangent: cute.Tensor, plane_compliance: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, diagnostic: cute.Tensor, soft: cutlass.Int32):
    # Rigid plane terms are already in the rigid partials. Embedded vertices
    # contribute through the four compact grid nodes of their material cell.
    first = cute.size(grid_ids, mode=[0])
    index = cute.arch.block_idx()[0]*cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]
    vertex, axis = first + index // 3, index % 3
    if vertex < soft:
        live = cutlass.Boolean(False)
        for plane in cutlass.range(cute.size(plane_table, mode=[1])):
            live = live or plane_active[plane, vertex, 0] != 0
        if live:
            h = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            force = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            for j in cutlass.range_constexpr(3):
                h[j] = 0.0
            plane_axis_response(integers, scalars, positions, plane_table, plane_active,
                                plane_state, plane_tangent, plane_compliance, vertex, axis, h, force)
            ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
            ws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            embedded = cute.size(mapped, mode=[0])
            for i in cutlass.range_constexpr(4):
                ids[i], ws[i] = -1, 0.0
                if vertex < first + embedded:
                    ids[i] = mapped[vertex-first,i]
                    ws[i] = weights[vertex-first,i]
                elif i == 0:
                    ids[i] = layout[0] + vertex - first - embedded
                    ws[i] = 1.0
                if ids[i] >= 0:
                    geometry = ids[i] if vertex < first + embedded else vertex
                    flags = cutlass.Int32(integers[0, Field.particle_flags])
                    if (cutlass.Int32(integers[0, flags + geometry]) & 1) == 0:
                        ws[i] = 0.0
            for i in cutlass.range_constexpr(4):
                row = ids[i]
                if row >= 0 and ws[i] != 0:
                    cute.arch.atomic_add(rhs.iterator+3*row+axis, ws[i]*force[0])
                    for j in cutlass.range_constexpr(4):
                        col = ids[j]
                        if col >= row and ws[j] != 0:
                            at = find_column(metadata, rows[4*row], rows[4*row+1], col)
                            if at < rows[4*row+1] and metadata[at,0] == col:
                                for k in cutlass.range_constexpr(3):
                                    entry = ws[i]*ws[j]*h[k]
                                    cute.arch.atomic_add(coefficients.iterator+9*at+3*axis+k,entry)
                                    if row == col:
                                        cute.arch.atomic_add(inverse.iterator+(3*row+axis)*cute.get(inverse.stride,mode=[0])+3+k,entry)
                            else:
                                cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))


@variants(())
@cute.jit
def plane_blocks(integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_tangent: cute.Tensor, plane_compliance: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, diagnostic: cute.Tensor, soft: cutlass.Int32, stream: cuda.CUstream):
    _plane_blocks(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, grid_ids, layout, mapped, weights, rows, metadata, coefficients, inverse, rhs, diagnostic, soft).launch(grid=[cute.ceil_div(3*(soft-cute.size(grid_ids,mode=[0])), 128),1,1],
                                     block=[128,1,1], stream=stream)


_AOT_ENTRIES = (
    (plane_blocks, (('int32', 2), ('float32', 2), ('float32', 3), ('float32', 3), ('int32', 3), ('float32', 4), ('float32', 4), ('float32', 3), ('int32', 1), ('int32', 1), ('int32', 2), ('float32', 2), ('int32', 1), ('int32', 2), ('float32', 1), ('float32', 2), ('float32', 1), ('int32', 2), cutlass.Int32)),
    (bulk_diagonal, (('float32', 2), ('float32', 2), ('float32', 2), ('float32', 1), ('int32', 1), ('int32', 1), ('int32', 2), ('float32', 3), ('float32', 2), ('uint32', 2), ('int32', 1), ('int32', 1), ('float32', 2), ('int32', 2), ('float32', 2), ('float32', 2), ('int32', 2), cutlass.Int32, cutlass.Float32, cutlass.Float32, cutlass.Int32)),
    (compact_body_bulk, (('float32', 2), ('int32', 1), cutlass.Int32, cutlass.Int32)),
    (grid_flags, (('float32', 1), ('int32', 1), ('int32', 1),)),
    (grid_status, (('int32', 1), ('int32', 2),)),
    (grid_embedding, (('uint32', 2), ('int32', 1), ('int32', 2), ('float32', 2), ('int32', 2), ('int32', 1),)),
    (grid_compact, (('float32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 2), cutlass.Int32, cutlass.Int32,)),
    (grid_lift, (('float32', 3), ('int32', 1), ('float32', 3), ('int32', 1), ('int32', 2), ('float32', 2), ('float32', 2),)),
    (grid_expand, (('int32', 1), ('float32', 2), ('float32', 2), ('float32', 2), ('float32', 2), cutlass.Float32, cutlass.Int32,)),
    (grid_state, (('float32', 2), ('float32', 1), ('int32', 1), ('float32', 2), ('int32', 2), ('float32', 2), ('int32', 1), ('float32', 2), ('int32', 1), ('int32', 2), ('int32', 1), ('float32', 1), ('float32', 2), ('float32', 2), ('float32', 2), cutlass.Boolean, cutlass.Float32, cutlass.Float32, cutlass.Int32, cutlass.Int32, cutlass.Float32, cutlass.Float32, cutlass.Float32,)),
    (scale_step, (('float32', 3), ('float32', 3), ('float32', 1),)),
    (work, (('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1),)),
    (finish, (('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 2), ('int32', 1), ('float32', 2), ('float32', 1), ('int32', 2),)),
    (hex_tangent, (('float32', 1), ('float32', 2), ('float32', 2), ('float32', 2), ('float32', 2), ('int32', 1), ('float32', 2), cutlass.Int32, cutlass.Float32,)),
    (hex_step_bound, (('float32', 2), ('float32', 2), ('float32', 2), ('float32', 1), cutlass.Int32, cutlass.Float32,)),
    (columns, (('int32', 1), ('int32', 1), ('uint32', 2), ('int32', 2), ('int32', 1), ('int32', 2), ('int32', 1),)),
    (support, (('int32', 1), ('int32', 2), ('int32', 2), ('int32', 1), ('int32', 1), ('int32', 3), ('int32', 2), ('int32', 2), ('int32', 2), ('uint32', 2), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 1), cutlass.Int32, cutlass.Int32,)),
    (contact, (('float32', 3), ('int32', 2), ('float32', 3), ('int32', 2), ('float32', 3), ('float32', 1), ('int32', 2), ('float32', 2), ('int32', 2), ('float32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 2), ('int32', 2), ('float32', 3), ('int32', 2), ('float32', 2), ('int32', 1), cutlass.Boolean, cutlass.Int32,)),
    (numeric, (('float32', 4), ('float32', 3), ('int32', 1), ('float32', 3), ('int32', 1), ('float32', 3), ('float32', 3), ('int32', 3), ('float32', 3), ('float32', 3), ('float32', 1), ('int32', 2), ('int32', 2), ('int32', 2), ('float32', 2), ('float32', 2), ('float32', 2), ('int32', 2), ('float32', 3), ('float32', 1), ('int32', 1), ('int32', 1), ('int32', 1), ('int32', 2), ('float32', 3), ('float32', 2), ('float32', 4), ('int32', 1), ('int32', 2), ('int32', 1), ('float32', 3), ('int32', 2), ('uint32', 2), ('int32', 1), ('int32', 1), ('float32', 2), ('int32', 2), ('int32', 1), ('float32', 2), cutlass.Boolean, cutlass.Int32, cutlass.Float32, cutlass.Int32, cutlass.Float32, cutlass.Int32,)),
)


def aot_exports():
    for function, _ in _AOT_ENTRIES:
        for choices in function.aot_choices:
            yield function, choices, "model_mpm_solver_" + function.__name__


def aot_arguments(function, choices):
    dtypes = {"int32": cutlass.Int32, "uint32": cutlass.Uint32, "float32": cutlass.Float32}
    descriptors = dict(_AOT_ENTRIES)[function]
    arguments = []
    for descriptor in descriptors:
        if isinstance(descriptor, tuple):
            dtype, rank = descriptor
            shape = tuple(cute.sym_int32() for _ in range(rank))
            strides = tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,)
            arguments.append(cute.runtime.make_fake_tensor(dtypes[dtype], shape, strides))
        else:
            arguments.append(descriptor(0))
    return (*arguments, make_fake_stream())
