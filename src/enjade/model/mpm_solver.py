"""Particle state, contact embedding and mixed FEM/rigid assembly for MPM."""
from typing import Optional

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.fields import Field
from enjade.common.views import local_arrays
from enjade.contact.response import affine_point_jacobian

from enjade.assembly.bsr.runtime import (
    add_inertia, block_scan, body_coefficient, contact_point, find_column, jacobian,
    joint_affine_cross, material_pair_sum, plane_axis_response, vertex_force,
)
from enjade.common.math import determinant as determinant3, nextafter, sym_index


@cute.kernel
def _embedding(continuous: cutlass.Constexpr, samples: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, status: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32, workers: cutlass.Int32):
    first = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for sample in range(first, cute.size(samples, mode=[0]), cute.arch.grid_dim()[0] * 128):
        base = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
        frac = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        axis = cutlass.Int32(0)
        distance = cutlass.Float32(1)
        valid = cutlass.Boolean(True)
        for k in cutlass.range_constexpr(3):
            base[k] = cutlass.Int32(
                cute.math.floor(
                    samples[sample, k] / mpm_spacing
                )
            )
            frac[k] = (
                samples[sample, k] / mpm_spacing
                - base[k]
            )
            gap = min(frac[k], 1 - frac[k])
            if gap < distance:
                axis = k
                distance = gap
            valid = (
                valid
                & (base[k] >= 0)
                & (base[k] + 1 < mpm_nodes)
            )
        if not valid:
            cute.arch.atomic_or(status.iterator, cutlass.Int32(32))
        if cutlass.const_expr(continuous):
            # Freudenthal interpolation uses four nodes as before. Sorting
            # only the fractional coordinates keeps the interpolant C0 on
            # both simplex and cell boundaries, including equal fractions.
            strides = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            strides[0], strides[1], strides[2] = mpm_nodes * mpm_nodes, mpm_nodes, 1
            for i in cutlass.range_constexpr(3):
                a = i % 2
                b = a + 1
                if frac[a] < frac[b]:
                    frac[a], frac[b] = frac[b], frac[a]
                    strides[a], strides[b] = strides[b], strides[a]
            node = (base[0] * mpm_nodes + base[1]) * mpm_nodes + base[2]
            previous = cutlass.Float32(1)
            for corner in cutlass.range_constexpr(4):
                current = cutlass.Float32(0)
                if cutlass.const_expr(corner < 3):
                    current = frac[corner]
                ids[sample, corner] = node if valid else 0
                weights[sample, corner] = previous - current if valid else 0.0
                previous = current
                if cutlass.const_expr(corner < 3):
                    node += strides[corner]
        else:
            for corner in cutlass.range_constexpr(4):
                node = cutlass.Int32(0)
                weight = cutlass.Float32(1)
                tangent = cutlass.Int32(0)
                for k in cutlass.range_constexpr(3):
                    bit = cutlass.Int32(0)
                    if k == axis:
                        bit = cutlass.Int32(frac[k] > 0.5)
                    else:
                        bit = corner // 2 if tangent == 0 else corner % 2
                        weight *= (1 - frac[k] if bit == 0 else frac[k])
                        tangent += 1
                    node = node * mpm_nodes + base[k] + bit
                ids[sample, corner] = (node if valid else 0)
                weights[sample, corner] = weight if valid else 0.0


@cute.kernel
def _update_particles(plastic: cutlass.Constexpr, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor, G: cute.Tensor, volume: cute.Tensor, mass: cute.Tensor, parameters: cute.Tensor, young: cutlass.Float64, poisson: cutlass.Float64, density: cutlass.Float64, angle: cutlass.Float64, status: cute.Tensor, labels: cute.Tensor, plastic_volume: Optional[cute.Tensor], determinant: cute.Tensor, report: cutlass.Boolean, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float64, workers: cutlass.Int32):
    n = cute.size(x, mode=[0])
    h = mpm_spacing
    nn = mpm_nodes
    block = cute.arch.block_idx()[0]
    for index in range(block * 128 + cute.arch.thread_idx()[0], n, cute.arch.grid_dim()[0] * 128):
        valid = cutlass.Boolean(True)
        cell = cutlass.Int32(0)
        f = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            coordinate = cutlass.Float32(x[index, k])
            valid = valid and cute.math.isfinite(coordinate) and cute.math.isfinite(cutlass.Float32(v[index, k]))
            if not report:
                upper = nextafter(
                    cutlass.Float32((nn - cutlass.Float64(1.5)) * h),
                    -cutlass.Float32(float("inf")),
                )
                valid = (
                    valid and coordinate >= cutlass.Float32(cutlass.Float64(0.5) * h) and coordinate <= upper
                )
                if valid:
                    cell = cell * (nn - 1) + cutlass.Int32(coordinate / cutlass.Float32(h) - 0.5)
            for j in cutlass.range_constexpr(3):
                if report:
                    f[k, j] = cutlass.Float32(F[index, 3 * k + j])
                    valid = valid and cute.math.isfinite(f[k, j])
                else:
                    F[index, 3 * k + j] = cutlass.Float32(k == j)
                    G[index, 3 * k + j] = cutlass.Float32(0)
        if report:
            value = cutlass.Float32(determinant3(f))
            if cutlass.const_expr(plastic):
                assert plastic_volume is not None
                value *= cutlass.Float32(plastic_volume[index])
            determinant[index] = value
        else:
            if index == 0:
                parameters[0] = cutlass.Float32(young / (2 * (1 + poisson)))
                parameters[1] = cutlass.Float32(young * poisson / ((1 + poisson) * (1 - 2 * poisson)))
                parameters[3] = cutlass.Float32(density * h * h * h / 8)
                sine = cute.math.sin(angle * cutlass.Float64(3.141592653589793 / 180))
                parameters[2] = cutlass.Float32(cute.math.sqrt(cutlass.Float64(2 / 3)) * 2 * sine / (3 - sine))
            # Count distinct transfer bins across all material spans in
            # the validation pass. The bitmap is discarded before stepping.
            if valid:
                field = labels[min(index, cute.size(labels, mode=[0]) - 1)]
                cell += field * (nn - 1) * (nn - 1) * (nn - 1)
                bit = cutlass.Int32(1) << (cell % 32)
                old = cute.arch.atomic_or(status.iterator + 2 + cell // 32, bit)
                if (old & bit) == 0:
                    cute.arch.atomic_add(status.iterator + 1, cutlass.Int32(1))
            particle_volume = cutlass.Float32(volume[index])
            valid = valid and cute.math.isfinite(particle_volume) and particle_volume > 0
            mass[index] = particle_volume * cutlass.Float32(density)
        if not valid:
            cute.arch.atomic_or(status.iterator, cutlass.Int32(1024))


@variants((False,), (True,))
@kernel_launcher(_embedding)
@cute.jit
def embedding(*args):
    a = embedding.arguments(*args)
    if cute.size(a.samples, mode=[0]) > 0:
        _embedding(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1), stream=a.stream)


@variants((False,), (True,))
@kernel_launcher(_update_particles)
@cute.jit
def update_particles(*args):
    a = update_particles.arguments(*args)
    if cute.size(a.x, mode=[0]) > 0:
        _update_particles(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1), stream=a.stream)


@cute.kernel
def _particle_radii(volume: cute.Tensor, radius: cute.Tensor, ratio: cutlass.Float32, workers: cutlass.Int32):
    p = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for p in range(p, cute.size(volume, mode=[0]), cute.arch.grid_dim()[0] * 128):
        radius[p] = ratio * cute.math.pow(cutlass.Float32(volume[p]), 1.0 / 3.0)


particle_radii = worker_kernel(_particle_radii, 128)


@cute.jit
def geometry_row(layout, grid_ids, ids, row):
    return (row if row < layout[0] else cute.size(grid_ids, mode=[0])
        + cute.size(ids, mode=[0])
        + row
        - cutlass.Int32(layout[0]))


@cute.kernel
def _grid_status(mpm_status: cute.Tensor, world_status: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0 and cutlass.Int32(mpm_status[0]) != 0:
        # An earlier solver failure is already latched. Do not relabel
        # transfer-domain or determinant failures as a DAT rejection.
        if world_status[0, 2] == 0:
            cute.arch.atomic_or(world_status.iterator + cute.crd2idx((0, 2), world_status.layout), cutlass.Int32(64))


@variants(())
@kernel_launcher(_grid_status)
@cute.jit
def grid_status(*args):
    a = grid_status.arguments(*args)
    _grid_status(*args[:-1]).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=a.stream)


@cute.kernel
def _grid_lift(displacement: cute.Tensor, layout: cute.Tensor, solution: cute.Tensor, grid_ids: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, world_displacement: cute.Tensor, workers: cutlass.Int32):
    count = cute.size(displacement, mode=[0])
    block = cute.arch.block_idx()[0]
    for index in range(block * 128 + cute.arch.thread_idx()[0], count, cute.arch.grid_dim()[0] * 128):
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
@kernel_launcher(_grid_lift)
@cute.jit
def grid_lift(*args):
    a = grid_lift.arguments(*args)
    count = cute.size(a.displacement, mode=[0])
    if count > 0:
        _grid_lift(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1), stream=a.stream)


@cute.kernel
def _contact(width: cutlass.Constexpr, body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], trial: cute.Tensor, control: cute.Tensor, history_data: cute.Tensor, history_rows: cute.Tensor, contact_inputs: cute.Tensor, coefficients: cute.Tensor, diagnostic: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor, rhs: cute.Tensor, rows: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, status: cute.Tensor, analytic: cutlass.Boolean, solver_soft: cutlass.Int32, workers: cutlass.Int32):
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
            cute.arch.grid_dim()[0],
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
                        elif part < width // 3:
                            body = cutlass.Int32(integers[
                                0,
                                cutlass.Int32(integers[0, Field.vertex_body])
                                + vertex,
                            ])
                            node = cutlass.Int32(layout[1]) + (width // 3) * body + part
                            if cutlass.const_expr(width == 12):
                                for k in cutlass.range_constexpr(3):
                                    point[k] = body_points[vertex - solver_soft, k, 0]
                                    if analytic:
                                        if history_data[0, 16 + corner, slot] > 0:
                                            point[k] = history_data[0, 20 + 3 * corner + k, slot]
                                for a in cutlass.range_constexpr(3):
                                    for b in cutlass.range_constexpr(3):
                                        contact_jacobian[thread, a, b] = weight * affine_point_jacobian(
                                            body_basis, 0, body, point, a, b + 3 * part)
                            else:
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
                            for a in cutlass.range_constexpr(3):
                                for b in cutlass.range_constexpr(3):
                                    combined[a, b] += contact_jacobian[
                                        other, a, b
                                    ]
                    # Sum repeated grid weights before squaring, just as
                    # in J^T K J. Cross terms belong in the inverse as well.
                    if own >= 0 and own < cutlass.Int32(layout[1]):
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
                    soft = cutlass.Int32(layout[1])
                    # Self blocks already include body contact. All cross
                    # blocks use the same aggregated endpoint Jacobians.
                    emit = row < soft or (row - soft) // (width // 3) != (column - soft) // (width // 3)
                    if emit and row <= column:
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
                                    if row >= soft:
                                        for k in cutlass.range_constexpr(3):
                                            for l in cutlass.range_constexpr(3):
                                                value += (contact_jacobian[left, k, a] * contact_stiffness[k, l]
                                                          * contact_jacobian[right, l, b])
                                    elif column < soft:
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


@variants((6,), (12,))
@kernel_launcher(_contact)
@cute.jit
def contact(*args):
    a = contact.arguments(*args)
    _contact(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(32, 1, 1), smem=1024, stream=a.stream)


@cute.jit
def _numeric_block(reinforced: cutlass.Constexpr, body_diagonal, mass_matrix, body_mode, body_partial, body_ranges, coefficients, diagnostic, factors, inverse, metadata, rows, grid_ids, layout, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, pairs, pair_rows, contributions, sources, ids, status, tri_count, row, vertex, at, column):
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    for a in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            h[a, b] = cutlass.Float32(0)
    # Only FEM and rigid blocks have assembled bulk coefficients.
    if layout[0] <= row and row < layout[1]:
        if row == column:
            # prepare_bulk already computed the contact-free diagonal and
            # RHS for compliance. Contact accumulation follows this launch.
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    h[a, b] = inverse[3 * row + a, 3 + b]
        elif column < cutlass.Int32(layout[1]):
            peer = geometry_row(layout, grid_ids, ids, column)
            end = pair_rows[vertex + 1]
            task = find_column(pairs, pair_rows[vertex], end, peer, 1)
            if task < end:
                if pairs[task, 1] == peer:
                    material_pair_sum(factors, contributions, sources, task, h, tri_count, True, reinforced, 0, 1)
    elif row >= layout[1]:
        if cutlass.const_expr(body_diagonal is not None):
            i, j = row - layout[1], column - layout[1]
            if i // 4 == j // 4:
                for a in cutlass.range_constexpr(3):
                    for b in cutlass.range_constexpr(3):
                        h[a, b] = body_diagonal[0, i // 4, i % 4, j % 4, a, b]
        else:
            i, j = row - layout[1], column - layout[1]
            result, = local_arrays(1, (1,))
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    body_coefficient(
                        body_mode, mass_matrix, body_ranges, body_partial, joint_offsets,
                        joint_partial, joint_entries, joint_ids, joint_cross,
                        i // 2, 3 * (i % 2) + a, j // 2, 3 * (j % 2) + b, result,
                    )
                    h[a, b] = result[0]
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
def _numeric(
    width: cutlass.Constexpr, reinforced: cutlass.Constexpr,
    diagnostic: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor,
    rhs: cute.Tensor, residual: cute.Tensor,
    body_mode: cute.Tensor, body_ranges: cute.Tensor, body_inverse: cute.Tensor, mass_matrix: Optional[cute.Tensor], body_partial: Optional[cute.Tensor],
    body_diagonal: Optional[cute.Tensor], body_rhs: Optional[cute.Tensor], body_basis: Optional[cute.Tensor],
    joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_partial: cute.Tensor, joint_cross: cute.Tensor,
    factors: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, pairs: cute.Tensor, pair_rows: cute.Tensor, contributions: cute.Tensor, sources: cute.Tensor,
    ids: cute.Tensor, status: cute.Tensor, solver_soft: cutlass.Int32, tri_count: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.thread_idx()[0]
    # Each contact contributes up to 16 lifted endpoints. Longer rows
    # traverse the remaining columns in the same half warp.
    thread = tid % 16
    first = 8 * cute.arch.block_idx()[0] + tid // 16
    for row in range(first, cutlass.Int32(layout[2]), 8 * cute.arch.grid_dim()[0]):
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
                16,
            ):
                column = cutlass.Int32(metadata[at, 0])
                if column >= row:
                    _numeric_block(reinforced, body_diagonal, mass_matrix, body_mode, body_partial, body_ranges, coefficients, diagnostic, factors, inverse, metadata, rows, grid_ids, layout, joint_cross, joint_entries, joint_ids, joint_offsets, joint_partial, pairs, pair_rows, contributions, sources, ids, status, tri_count, row, vertex, at, column)
            if row >= cutlass.Int32(layout[1]) and thread < 3:
                body, part = (
                    (row - cutlass.Int32(layout[1])) // (width // 3),
                    (row - cutlass.Int32(layout[1])) % (width // 3),
                )
                if cutlass.const_expr(width == 12):
                    rhs[3 * row + thread] = body_rhs[0, body, 3 * part + thread]
                else:
                    rhs[3 * row + thread] = residual[solver_soft + 2 * body + part, thread, 0]
                for b in cutlass.range_constexpr(width):
                    inverse[3 * row + thread, b] = body_inverse[
                        body, 3 * part + thread, b, 0
                    ]


@cute.kernel
def _compact_cross(rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, layout: cute.Tensor,
                   mode: cute.Tensor, basis: cute.Tensor, offsets: cute.Tensor, entries: cute.Tensor,
                   ids: cute.Tensor, cross: cute.Tensor):
    joint_affine_cross(rows, metadata, coefficients, layout[1], mode, basis, offsets, entries,
                       ids, cross, cute.arch.block_idx()[0], cute.arch.thread_idx()[0])


@variants((6, False), (6, True), (12, False), (12, True))
@kernel_launcher(_numeric)
@cute.jit
def numeric(*args):
    a = numeric.arguments(*args)
    _numeric(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1), stream=a.stream)
    if cutlass.const_expr(a.width == 12):
        if cute.size(a.joint_entries, mode=[0]) > 0:
            _compact_cross(a.rows, a.metadata, a.coefficients, a.layout, a.body_mode, a.body_basis,
                           a.joint_offsets, a.joint_entries, a.joint_ids, a.joint_cross).launch(
                grid=(cute.size(a.body_mode, mode=[0]), 1, 1), block=(256, 1, 1), smem=576, stream=a.stream)


@cute.kernel
def _bulk_diagonal(reinforced: cutlass.Constexpr, forces: cute.Tensor, factors: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor, incidence: cute.Tensor, material_offsets: cute.Tensor, ids: cute.Tensor, diagonal: cute.Tensor, diagnostic: cute.Tensor, mpm_dt: cutlass.Float32, tri_count: cutlass.Int32, workers: cutlass.Int32):
    # The grid prefix is matrix-free. Only FEM rows need these factors.
    lane = cute.arch.block_idx()[0] * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]
    for row in range(cutlass.Int32(layout[0]) + lane, cutlass.Int32(layout[1]), cute.arch.grid_dim()[0] * 64):
        vertex = geometry_row(layout, grid_ids, ids, row)
        h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                h[a, b] = 0.0
        vertex_force(material_offsets, incidence, forces, vertex, force, factors, h, tri_count, reinforced)
        free = (cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + vertex]) & 1) != 0
        for a in cutlass.range_constexpr(3):
            force[a] += add_inertia(integers, scalars, positions, vertex, a, h, mpm_dt)
            rhs[3 * row + a] = force[a] if free else 0.0
            for b in cutlass.range_constexpr(3):
                inverse[3 * row + a, 3 + b] = h[a, b]
            value = h[a, a] if free else cutlass.Float32(0.0)
            diagonal[0, 3 * row + a] = value
            if free and (value <= 0 or not cute.math.isfinite(value)):
                cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))

@variants((False,), (True,))
@kernel_launcher(_bulk_diagonal)
@cute.jit
def bulk_diagonal(*args):
    a = bulk_diagonal.arguments(*args)
    _bulk_diagonal(*args[:-1]).launch(grid=(a.workers, 1, 1),
                                      block=(64, 1, 1), stream=a.stream)

@cute.kernel
def _compact_body_bulk(diagonal: cute.Tensor, layout: cute.Tensor, geometry_soft: cutlass.Int32, dofs: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        for i in range(dofs):
            diagonal[0, 3 * cutlass.Int32(layout[1]) + i] = diagonal[0, 3 * geometry_soft + i]

@variants(())
@kernel_launcher(_compact_body_bulk)
@cute.jit
def compact_body_bulk(*args):
    a = compact_body_bulk.arguments(*args)
    if a.dofs > 0:
        _compact_body_bulk(*args[:-1]).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=a.stream)


@cute.kernel
def _plane_blocks(integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_tangent: cute.Tensor, plane_compliance: cute.Tensor, grid_ids: cute.Tensor, layout: cute.Tensor, mapped: cute.Tensor, weights: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, diagnostic: cute.Tensor, soft: cutlass.Int32, workers: cutlass.Int32):
    # Rigid plane terms are already in the rigid partials. Embedded vertices
    # contribute through the four compact grid nodes of their material cell.
    first = cute.size(grid_ids, mode=[0])
    index = cute.arch.block_idx()[0]*cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]
    for index in range(index, 3 * (soft - first), cute.arch.grid_dim()[0] * 128):
        vertex, axis = first + index // 3, index % 3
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
@kernel_launcher(_plane_blocks)
@cute.jit
def plane_blocks(*args):
    a = plane_blocks.arguments(*args)
    _plane_blocks(*args[:-1]).launch(grid=[a.workers,1,1],
                                     block=[128,1,1], stream=a.stream)


def aot_exports():
    return kernel_exports(
        "model_mpm_solver", embedding, update_particles, particle_radii,
        grid_status, grid_lift, contact, numeric, bulk_diagonal,
        compact_body_bulk, plane_blocks,
    )


# Rank and scalar type by argument name. Shared buffers use one ABI
# across all kernels.
_LAYOUT = {
    name: (rank, kind)
    for rank, kind, fields in (
        (6, "f", "body_diagonal"),
        (1, "i", "body_mode body_ranges grid_ids incidence contributions sources joint_entries joint_offsets layout material_offsets mpm_status rows status labels"),
        (2, "i", "contact_ends contact_offsets contact_sources control diagnostic history_rows ids integers joint_ids mapped metadata world_status"),
        (3, "i", "history_ids plane_active"),
        (2, "i", "pairs"),
        (1, "i", "pair_rows"),
        (1, "f", "coefficients rhs parameters volume mass plastic_volume determinant radius"),
        (2, "f", "diagonal factors forces inverse scalars weights world_displacement samples x v F G"),
        (3, "f", "body_points body_rhs body_partial contact_inputs displacement history_data history_weights joint_partial mass_matrix plane_compliance plane_table positions residual solution trial"),
        (4, "f", "body_basis body_inverse joint_cross plane_state plane_tangent"),
    )
    for name in fields.split()
}


def aot_arguments(function, choices):
    def enabled(name):
        if name in ("mass_matrix", "body_partial"):
            return choices[0] == 6
        if name in ("body_diagonal", "body_rhs", "body_basis", "body_points"):
            return choices[0] == 12
        return choices[0]
    return tensor_arguments(function, choices, _LAYOUT.__getitem__, enabled)
