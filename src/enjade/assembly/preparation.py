"""Device preparation of compact material and BSR input data."""
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
import cuda.bindings.driver as cuda
from enjade.aot.declarations import worker_kernel, descriptor_arguments, kernel_exports, linear_kernel, variants
from enjade.common.fields import Field
from enjade.common.math import ilogbf, ldexp, signed_floor
from enjade.common.preparation import unique_start

@cute.jit
def validate_material(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, edge_angles: cute.Tensor, material_error: cute.Tensor, kind: cutlass.Constexpr, e: cutlass.Int32):
    for w in range(cute.size(scalars, mode=[0])):
        invalid = cutlass.Boolean(False)
        for c in cutlass.range_constexpr(5 if kind == 0 else 2):
            value = cutlass.Float32(0)
            if kind == 0:
                value = (
                    cutlass.Float32(scalars[
                        w,
                        cutlass.Int32(integers[0, Field.tri_poses])
                        + 4 * e
                        + c,
                    ])
                    / cutlass.Float32(scales_data[0])
                    if c < 4
                    else cutlass.Float32(scalars[
                        w, cutlass.Int32(integers[0, Field.tri_areas]) + e
                    ])
                    / cutlass.Float32(scales_data[1])
                )
            else:
                value = (
                    cutlass.Float32(scalars[
                        w,
                        cutlass.Int32(integers[0, Field.edge_rest_length])
                        + e,
                    ])
                    / cutlass.Float32(scales_data[2])
                    if c == 0
                    else cutlass.Float32(scalars[
                        w,
                        cutlass.Int32(integers[0, Field.edge_rest_angle])
                        + e,
                    ])
                    / cutlass.Float32(scales_data[3])
                )
                if c == 1:
                    edge_angles[e, w] = value
            invalid = invalid or (not cute.math.isfinite(value))
        header = Field.tri_materials if kind == 0 else Field.edge_bending_properties
        stride = 5 if kind == 0 else 2
        base = cutlass.Int32(integers[0, header]) + stride * e
        for c in cutlass.range_constexpr(3 if kind == 0 else 2):
            normalized = (
                cutlass.Float32(scalars[w, base + c])
                / cutlass.Float32(scales_data[4 + kind * 6 + c])
            )
            invalid = invalid or (not cute.math.isfinite(normalized))
        if kind == 0:
            m0 = cutlass.Float32(scalars[w, base])
            ln = m0 + cutlass.Float32(scalars[w, base + 1])
            normalized_ln = ln / cutlass.Float32(scales_data[7])
            normalized_ratio = (
                1.0 + m0 / signed_floor(ln, 1e-6) - 1.0
            ) / cutlass.Float32(scales_data[8])
            invalid = invalid or (not cute.math.isfinite(normalized_ln))
            invalid = invalid or (not cute.math.isfinite(normalized_ratio))
        if invalid:
            cute.arch.atomic_max(material_error.iterator, cutlass.Int32(1))


@cute.jit
def write_element(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, elements: cute.Tensor, kind: cutlass.Constexpr, original: cutlass.Int32, row: cutlass.Int32):
    vertex_field = Field.tri_indices if kind == 0 else Field.edge_indices
    width = 3 if kind == 0 else 4
    field = Field.tri_materials if kind == 0 else Field.edge_bending_properties
    stride = 5 if kind == 0 else 2
    base = cutlass.Int32(integers[0, field]) + stride * original
    m0 = cutlass.Float32(scalars[0, base])
    m1 = cutlass.Float32(scalars[0, base + 1])
    if kind == 1:
        for k in cutlass.range_constexpr(2):
            elements[row, 9 + k] = 0
            elements[row, 13 + k] = 0
        elements[row, 15] = 0
    for k in cutlass.range_constexpr(4):
        if kind == 0 and k == 3:
            elements[row, k] = 0
        else:
            elements[row, k] = cutlass.Uint32(
                cutlass.Int32(integers[
                    0,
                    integers[0, vertex_field]
                    + original * width
                    + k,
                ]),
            )
    elements[row, 4], elements[row, 5] = (
        cutlass.Uint32(kind),
        cutlass.Uint32( original),
    )
    flags = cutlass.Uint32(cutlass.Uint32(cutlass.Int32(m0 > 0)))
    if kind == 0:
        reinforced = scalars[0, base + 3] > 0 or scalars[0, base + 4] > 0
        flags = cutlass.Uint32(
            cutlass.Int32(m0 > 0 or m1 > 0 or reinforced)
            | (cutlass.Int32(reinforced) << 3)
            | (cutlass.Int32(cutlass.Float32(scalars[0, base + 2]) > 0) << 1)
        )
    else:
        flags = cutlass.Uint32(cutlass.Int32(m0 > 0) | (cutlass.Int32(m1 > 0) << 1))
    elements[row, 6] = flags
    for k in cutlass.range_constexpr(4 if kind == 0 else 2):
        geometry_raw = cutlass.Float32(0)
        if kind == 0:
            geometry_raw = cutlass.Float32(scalars[
                0,
                cutlass.Int32(integers[0, Field.tri_poses])
                + 4 * original
                + k,
            ])
        elif k == 0:
            geometry_raw = cutlass.Float32(scalars[
                0,
                cutlass.Int32(integers[0, Field.edge_rest_length])
                + original,
            ])
        else:
            geometry_raw = cutlass.Float32(scalars[
                0,
                cutlass.Int32(integers[0, Field.edge_rest_angle])
                + original,
            ])
        geometry_scale = cutlass.Float32(scales_data[0 if kind == 0 else 2 + k])
        geometry_normalized = cutlass.Float32(geometry_raw / geometry_scale
        )
        geometry_value = cute.math.mul(geometry_normalized, geometry_scale, rounding=cute.math.RoundingMode.NEAREST_EVEN)
        elements[row, 7 + k] = (geometry_value).bitcast(cutlass.Uint32)
        raw = cutlass.Float32(0)
        if kind == 0 and k == 3:
            raw = m0 + m1
        else:
            raw = cutlass.Float32(scalars[0, base + k])
        normalized = cutlass.Float32(raw / cutlass.Float32(scales_data[4 + kind * 6 + k])
        )
        material_value = cute.math.mul(normalized, cutlass.Float32(scales_data[4 + kind * 6 + k]), rounding=cute.math.RoundingMode.NEAREST_EVEN)
        elements[row, 11 + k] = (material_value).bitcast(cutlass.Uint32)
    measure = cutlass.Float32(1)
    if kind == 0:
        ln = cutlass.Float32(m0 + m1)
        normalized_ratio = cutlass.Float32((1.0 + m0 / signed_floor(ln, 1e-6) - 1.0) / cutlass.Float32(scales_data[8]),
        )
        ratio = cute.math.mul(normalized_ratio, cutlass.Float32(scales_data[8]), rounding=cute.math.RoundingMode.NEAREST_EVEN)
        elements[row, 15] = ((cutlass.Float32(1) + ratio)).bitcast(cutlass.Uint32)
        normalized_area = cutlass.Float32(cutlass.Float32(scalars[
                0, cutlass.Int32(integers[0, Field.tri_areas]) + original
            ])
            / cutlass.Float32(scales_data[1]),
        )
        measure = normalized_area * cutlass.Float32(scales_data[1])
    elements[row, 16] = (measure).bitcast(cutlass.Uint32)


@cute.jit
def power_scale(value, clamp):
    exponent = cutlass.Int32(0)
    if value != 0:
        exponent = ilogbf(cutlass.Float32(value)) + 1
        if clamp:
            exponent = min(127, max(-126, exponent))
    return cutlass.Float32(ldexp(cutlass.Float32(1), exponent))


@cute.jit
def material_pair(tri_count: cutlass.Int32, job: cutlass.Int32):
    membrane_pairs = 6 * tri_count
    triangle = job < membrane_pairs
    element = (job // 6 if triangle else tri_count + (job - membrane_pairs) // 10)
    pair = (job % 6 if triangle else (job - membrane_pairs) % 10)
    arity = (3 if triangle else 4)
    first = cutlass.Int32(0)
    for row in cutlass.range_constexpr(1, 4):
        if pair >= row * arity - row * (row - 1) // 2:
            first = row
    second = first + pair - (first * arity - first * (first - 1) // 2)
    return element * 16 + first * 4 + second


@cute.kernel
def _scales(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, tri_count: cutlass.Int32, edge_count: cutlass.Int32):
    field = cute.arch.block_idx()[0]
    values = cute.make_rmem_tensor(cute.make_ordered_layout((128,), order=(0,)), cutlass.Float32)
    second = cute.make_rmem_tensor(cute.make_ordered_layout((128,), order=(0,)), cutlass.Float32)
    total = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    other = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    offset = cutlass.Int32(0)
    count = cutlass.Int32(0)
    stride = cutlass.Int32(1)
    column = cutlass.Int32(0)
    kind = cutlass.Int32(0)
    component = cutlass.Int32(0)
    if field < 4:
        header = (Field.tri_poses if field == 0 else (Field.tri_areas if field == 1 else (Field.edge_rest_length if field == 2 else Field.edge_rest_angle)))
        offset = cutlass.Int32(integers[0, header])
        count = (tri_count * 4 if field == 0 else (tri_count if field == 1 else edge_count))
    else:
        kind = (field - 4) // 6
        component = (field - 4) % 6
        column = (0 if component == 3 else component)
        stride = (5 if kind == 0 else 2)
        offset = cutlass.Int32(integers[
            0,
            (Field.tri_materials if kind == 0 else Field.edge_bending_properties),
        ])
        if (kind == 0 and component < 4) or (kind == 1 and component < 2):
            count = (tri_count if kind == 0 else edge_count)
    count = cutlass.Int32(count)
    values.fill(0)
    second.fill(0)
    for block in range(
        cute.ceil_div(count * cute.size(scalars, mode=[0]), 128)
    ):
        for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            index = block * 128 + lane
            if index < count * cute.size(scalars, mode=[0]):
                at = offset + (index % count) * stride + column
                value = cutlass.Float32(
                    scalars[index // count, at]
                )
                values[lane] = max(values[lane], abs(value))
                if field == 7:
                    value2 = cutlass.Float32(
                        scalars[index // count, at + 1]
                    )
                    second[lane] = max(second[lane], abs(value2))
    thread = cute.arch.thread_idx()[0]
    reduction = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((2, 4), order=(1, 0)))
    value, value2 = values[thread], second[thread]
    for level in cutlass.range_constexpr(5):
        value = max(value, cute.arch.shuffle_sync_down(value, 16 >> level))
        value2 = max(value2, cute.arch.shuffle_sync_down(value2, 16 >> level))
    if thread % 32 == 0:
        reduction[0, thread // 32] = value
        reduction[1, thread // 32] = value2
    cute.arch.sync_threads()
    if thread == 0:
        total[0], other[0] = reduction[0, 0], reduction[1, 0]
        for warp in cutlass.range_constexpr(1, 4):
            total[0] = max(total[0], reduction[0, warp])
            other[0] = max(other[0], reduction[1, warp])
    for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        value = cutlass.Float32(total[0])
        if field == 7:
            value += other[0]
        elif field == 8:
            value = cutlass.Float32(1)
        scales_data[field] = power_scale(value, field < 4)


@cute.kernel
def _triangle_elements(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, edge_angles: cute.Tensor, material_error: cute.Tensor, elements: cute.Tensor, tri_count: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        e = block * 128 + lane
        if e < tri_count:
            validate_material(integers, scalars, scales_data, edge_angles, material_error, 0, e)
            write_element(integers, scalars, scales_data, elements, 0, e, e)


@cute.kernel
def _edge_inputs(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, edge_angles: cute.Tensor, material_error: cute.Tensor, edge_flags: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        e = block * 128 + lane
        if e < cute.size(edge_flags, mode=[0]):
            valid = cutlass.Boolean(True)
            for k in cutlass.range_constexpr(4):
                valid = (
                    valid
                    and cutlass.Int32(integers[
                        0,
                        cutlass.Int32(integers[0, Field.edge_indices])
                        + 4 * e
                        + k,
                    ])
                    >= 0
                )
            edge_flags[e] = cutlass.Int32( valid)
            validate_material(integers, scalars, scales_data, edge_angles, material_error, 1, e)


@cute.kernel
def _edge_elements(integers: cute.Tensor, scalars: cute.Tensor, scales_data: cute.Tensor, elements: cute.Tensor, edge_flags: cute.Tensor, tri_count: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        e = block * 128 + lane
        if e < cute.size(edge_flags, mode=[0]):
            if edge_flags[e] != (edge_flags[max(0, e - 1)] if e > 0 else 0):
                write_element(
                    integers, scalars, scales_data, elements, 1, e, tri_count + edge_flags[e] - 1
                )


@cute.kernel
def _tetrahedron_elements(integers: cute.Tensor, elements: cute.Tensor, tri_count: cutlass.Int32, valid_edge_count: cutlass.Int32, tetrahedra_count: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        element = block * 128 + lane
        if element < tetrahedra_count:
            row = cutlass.Int32(tri_count) + cutlass.Int32(valid_edge_count) + element
            for corner in cutlass.range_constexpr(4):
                elements[row, corner] = cutlass.Uint32(
                    integers[
                        0,
                        integers[0, Field.tet_indices]
                        + 4 * element
                        + corner,
                    ],
                )
            elements[row, 4] = cutlass.Uint32(2)
            elements[row, 5] = cutlass.Uint32( element)


@cute.jit
def _material_key(elements, tri_count, job):
    code = material_pair(tri_count, job)
    e, a, b = code // 16, (code // 4) % 4, code % 4
    v, u = elements[e, a], elements[e, b]
    return min(v, u), max(v, u)


@cute.jit
def _enqueue(v, dirty, queue):
    if cute.arch.atomic_exch(dirty.iterator + v, cutlass.Int32(1)) == 0:
        at = cute.arch.atomic_add(queue.iterator, cutlass.Int32(1))
        queue[at+1] = v


@cute.kernel
def _partition(elements: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor,
               scratch: cute.Tensor, dirty: cute.Tensor, queue: cute.Tensor,
               events: cute.Tensor, count: cute.Tensor, first: cutlass.Int32,
               triangles: cutlass.Int32, workers: cutlass.Int32):
    """A split only partitions the old star. Retain the original summation order."""
    tid = cute.arch.block_idx()[0]*128 + cute.arch.thread_idx()[0]
    for slot in range(events[0]-count[0]+tid, events[0], 128*workers):
        a, b = first+events[slot+2], first+events[1]+slot
        lo, hi = offsets[a,0], offsets[a,1]
        left, right = lo, hi
        _enqueue(a, dirty, queue)
        _enqueue(b, dirty, queue)
        for i in range(lo, hi):
            code = incidence[i]
            e = code//4
            if elements[e,code%4] == b:
                right -= 1
                scratch[right] = code
            else:
                scratch[left] = code
                left += 1
            for k in range(3 if e < triangles else 4):
                _enqueue(elements[e,k], dirty, queue)
        for i in range(lo, hi):
            incidence[i] = scratch[i if i < left else hi-1-(i-left)]
        offsets[a,1], offsets[b,0], offsets[b,1] = left, left, hi


@cute.kernel
def _publish_rows(elements: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor,
                  dirty: cute.Tensor, queue: cute.Tensor, rows: cute.Tensor, columns: cute.Tensor,
                  pair_rows: cute.Tensor, pairs: cute.Tensor, contributions: cute.Tensor,
                  sources: cute.Tensor, tiles: cute.Tensor, degrees: cute.Tensor,
                  triangles: cutlass.Int32, workers: cutlass.Int32):
    """Four slots per incident corner cover every local block, including the diagonal."""
    I = cutlass.Int32
    tid = cute.arch.block_idx()[0]*128 + cute.arch.thread_idx()[0]
    for idx in range(tid, queue[0], 128*workers):
        v = queue[idx+1]
        dirty[v] = I(0)
        if cute.size(degrees) > 0:
            degrees[v] = I(-1)
        lo, hi = offsets[v,0], offsets[v,1]
        # An isolated vertex still owns a diagonal for inertia or contact.
        spare = 4*cute.size(incidence)+v
        base = 4*lo if lo < hi else spare
        if cute.size(tiles) > 0:
            tiles[0,spare] = I(-1)
            for t in range(4*lo, 4*hi):
                tiles[0,t] = I(-1)
        # Gather sorted neighbours. Only the upper triangle owns coefficients.
        stop = base
        for i in range(lo, hi):
            e = incidence[i]//4
            for k in range(3 if e < triangles else 4):
                peer = elements[e,k]
                pos = base
                while pos < stop and columns[pos] < peer:
                    pos += 1
                fresh = pos == stop
                if not fresh:
                    fresh = columns[pos] != peer
                if fresh:
                    j = stop
                    while j > pos:
                        columns[j] = columns[j-1]
                        j -= 1
                    columns[pos] = peer
                    stop += 1
        rows[v,0], rows[v,1] = base, stop
        task, cursor = base, 4*lo
        # Diagonal first, followed by higher-numbered columns in canonical order.
        for j in range(base, max(base+1, stop)):
            peer = columns[j] if j < stop else v
            if peer >= v:
                pairs[task,0], pairs[task,1] = v, peer
                contributions[task,0] = cursor
                for i in range(lo, hi):
                    corner = incidence[i]
                    e = corner//4
                    for k in range(3 if e < triangles else 4):
                        if elements[e,k] == peer:
                            sources[cursor] = 4*corner+k
                            cursor += 1
                contributions[task,1] = cursor
                if cute.size(tiles) > 0:
                    tiles[0,task] = task
                    tiles[1,task] = v if peer == v else I(-1)
                task += 1
        pair_rows[v,0], pair_rows[v,1] = base, task


@cute.kernel
def _topology_keys(keys: cute.Tensor, rows: cute.Tensor, elements: cute.Tensor, metadata: cute.Tensor, tri_count: cutlass.Int32):
    material_pairs = cute.size(keys, mode=[0]) - (cute.size(rows, mode=[0]) - 2)
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        job = block * 128 + lane
        if job < cute.size(rows, mode=[0]):
            rows[job] = 0
        if job < tri_count:
            if (elements[job, 6] & cutlass.Uint32(8)) != 0:
                cute.arch.atomic_or(metadata.iterator + 3, cutlass.Int32(1))
        if job < material_pairs:
            keys[job, 0], keys[job, 1] = _material_key(elements, tri_count, job)
        if job < (cute.size(rows, mode=[0]) - 2):
            keys[material_pairs + job, 0] = cutlass.Uint32( job)
            keys[material_pairs + job, 1] = cutlass.Uint32( job)


@cute.kernel
def _pair_source_flags(keys: cute.Tensor, order: cute.Tensor, flags: cute.Tensor, rows: cute.Tensor, diagonals: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        i = block * 128 + lane
        if i < cute.size(keys, mode=[0]):
            raw = order[i]
            first = unique_start(keys, order, i, raw)
            material = raw < (cute.size(keys, mode=[0]) - (cute.size(rows, mode=[0]) - 2))
            flags[0, i] = cutlass.Int32( first)
            flags[1, i] = cutlass.Int32( material and keys[raw, 0] == keys[raw, 1]
            )
            if first and keys[raw, 0] == keys[raw, 1]:
                # Every row has a synthetic diagonal, including isolated nodes.
                diagonals[cutlass.Int32(keys[raw, 0])] = i
            if first and material:
                a = cutlass.Int32( keys[raw, 0])
                b = cutlass.Int32( keys[raw, 1])
                cute.arch.atomic_add(rows.iterator + (a + 2), cutlass.Int32(1))
                if a != b:
                    cute.arch.atomic_add(rows.iterator + (b + 2), cutlass.Int32(1))


@cute.kernel
def _pair_source_publish(keys: cute.Tensor, order: cute.Tensor, flags: cute.Tensor, rows: cute.Tensor, elements: cute.Tensor, source_storage: cute.Tensor, offsets: cute.Tensor, contributions: cute.Tensor, pairs: cute.Tensor, columns: cute.Tensor, tri_count: cutlass.Int32):
    source_capacity = cute.size(keys, mode=[0]) - (cute.size(rows, mode=[0]) - 2)
    incidence_count = cute.size(source_storage, mode=[0]) - source_capacity
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        i = block * 128 + lane
        if i < cute.size(keys, mode=[0]):
            raw = order[i]
            valid = raw < source_capacity
            a = cutlass.Int32( keys[raw, 0])
            b = cutlass.Int32( keys[raw, 1])
            # Each earlier vertex has one synthetic diagonal; the current
            # diagonal follows all material entries with the same key.
            synthetic = a + cutlass.Int32( a != b or not valid)
            material_prefix = i + 1 - synthetic
            group = cutlass.Int32(flags[0, i]) - 1
            if valid:
                local_pair = material_pair(tri_count, raw)
                element = local_pair // 16
                first, second = (local_pair // 4) % 4, local_pair % 4
                code = (element * 16 + second * 4 + first if cutlass.Int32( elements[element, first])
                    != a else local_pair)
                source_storage[incidence_count + material_prefix - 1] = (
                    code
                )
                if a == b:
                    source_storage[cutlass.Int32(flags[1, i]) - 1] = code // 4
            if i == 0 or flags[0, max(0, i - 1)] != flags[0, i]:
                if a == b:
                    offsets[a] = flags[1, i] - cutlass.Int32( valid)
                if group <= cute.size(pairs, mode=[0]):
                    contributions[group] = material_prefix - cutlass.Int32( valid
                    )
                if group < cute.size(pairs, mode=[0]):
                    for k in cutlass.range_constexpr(2):
                        pairs[group, k] = cutlass.Int32( keys[raw, k]
                        )
                    if valid:
                        first_at = cute.arch.atomic_add(rows.iterator + (a + 1), cutlass.Int32(1))
                        columns[cutlass.Int32(first_at)] = b
                        if a != b:
                            second_at = cute.arch.atomic_add(rows.iterator + (b + 1), cutlass.Int32(1))
                            columns[cutlass.Int32(second_at)] = a
            if i == cute.size(keys, mode=[0]) - 1:
                contributions[group+1] = source_capacity
                offsets[(cute.size(rows, mode=[0]) - 2)] = flags[1, i]


@cute.kernel
def _capacity(rows: cute.Tensor, flags: cute.Tensor, metadata: cute.Tensor):
    totals = cute.make_rmem_tensor(cute.make_ordered_layout((128,), order=(0,)), cutlass.Int32)
    reduced = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
    columns = cute.make_rmem_tensor(cute.make_ordered_layout((128,), order=(0,)), cutlass.Int32)
    column_total = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
    totals.fill(0)
    columns.fill(0)
    for block in range(cute.ceil_div((cute.size(rows, mode=[0]) - 2), 128)):
        for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            row = block * 128 + lane
            if row < (cute.size(rows, mode=[0]) - 2):
                columns[lane] += rows[row + 2]
                degree = max(8, cutlass.Int32(rows[row + 2]))
                shift = 32 - cute.arch.clz(cutlass.Uint32(degree - 1))
                totals[lane] += cutlass.Int32(cutlass.Uint32(1) << shift)
    thread = cute.arch.thread_idx()[0]
    reduction = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((2, 4), order=(1, 0)))
    value, value2 = totals[thread], columns[thread]
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_down(value, 16 >> level)
        value2 += cute.arch.shuffle_sync_down(value2, 16 >> level)
    if thread % 32 == 0:
        reduction[0, thread // 32], reduction[1, thread // 32] = value, value2
    cute.arch.sync_threads()
    if thread == 0:
        reduced[0], column_total[0] = 0, 0
        for warp in cutlass.range_constexpr(4):
            reduced[0] += reduction[0, warp]
            column_total[0] += reduction[1, warp]
    for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        metadata[0] = flags[0, cute.size(flags, mode=[1]) - 1]
        metadata[1] = column_total[0]
        metadata[2] = reduced[0]


@variants(())
@cute.jit
def scales(
    integers: cute.Tensor,
    scalars: cute.Tensor,
    scales_data: cute.Tensor,
    tri_count: cutlass.Int32,
    edge_count: cutlass.Int32,
    stream: cuda.CUstream):
    _scales(integers, scalars, scales_data, tri_count, edge_count).launch(grid=(16, 1, 1), block=(128, 1, 1), stream=stream)


triangle_elements = linear_kernel(_triangle_elements, lambda a: a.tri_count)
edge_inputs = linear_kernel(_edge_inputs, "edge_flags")
edge_elements = linear_kernel(_edge_elements, "edge_flags")
tetrahedron_elements = linear_kernel(_tetrahedron_elements, lambda a: a.tetrahedra_count)


@variants(())
@cute.jit
def topology_keys(
    keys: cute.Tensor,
    rows: cute.Tensor,
    elements: cute.Tensor,
    metadata: cute.Tensor,
    tri_count: cutlass.Int32,
    stream: cuda.CUstream):
    if max(cute.size(keys, mode=[0]), cute.size(rows, mode=[0])) > 0:
        _topology_keys(keys, rows, elements, metadata, tri_count).launch(grid=(cute.ceil_div(max(cute.size(keys, mode=[0]), cute.size(rows, mode=[0])), 128), 1, 1), block=(128, 1, 1), stream=stream)


partition = worker_kernel(_partition, 128)
publish_rows = worker_kernel(_publish_rows, 128)
pair_source_flags = linear_kernel(_pair_source_flags, "keys")
pair_source_publish = linear_kernel(_pair_source_publish, "keys")


@variants(())
@cute.jit
def capacity(
    rows: cute.Tensor,
    flags: cute.Tensor,
    metadata: cute.Tensor,
    stream: cuda.CUstream):
    _capacity(rows, flags, metadata).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _tile_counts(diagonals: cute.Tensor, prefix: cute.Tensor, rows: cute.Tensor, counts: cute.Tensor):
    """The first diagonal is also the first pair of an upper-triangular row."""
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    n = cute.size(rows) - 1
    if row <= n:
        first, stop = row, row + 1
        if cute.size(prefix) > 0:
            first = prefix[cute.size(prefix) - 1]
            stop = first
            if row < n:
                first = prefix[diagonals[row]] - 1
            if row + 1 < n:
                stop = prefix[diagonals[row+1]] - 1
        rows[row] = first
        if row < cute.size(counts):
            counts[row] = (stop - first + 7) // 8


@variants(())
@cute.jit
def tile_counts(diagonals: cute.Tensor, prefix: cute.Tensor, rows: cute.Tensor, counts: cute.Tensor, stream: cuda.CUstream):
    _tile_counts(diagonals, prefix, rows, counts).launch(
        grid=(cute.ceil_div(cute.size(rows), 128), 1, 1),
        block=(128, 1, 1), stream=stream,
    )


@cute.kernel
def _row_tiles(pairs: cute.Tensor, rows: cute.Tensor, ends: cute.Tensor, tiles: cute.Tensor):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(ends, mode=[0]):
        first, stop = rows[row], rows[row + 1]
        segment = cutlass.Int32(0)
        if row > 0:
            segment = cutlass.Int32(ends[row - 1])
        # Preserve the original source IDs. Each warp visits four 8-block
        # segments interleaved by column position, including partial rows.
        for task in range(first, stop):
            group = segment + (task - first) // 8
            lane = (group // 4) * 32 + ((task - first) % 8) * 4 + group % 4
            tiles[0, lane] = task
            tiles[1, lane] = row if pairs[task, 1] == row else cutlass.Int32(-1)


@variants(())
@cute.jit
def row_tiles(pairs: cute.Tensor, rows: cute.Tensor, ends: cute.Tensor, tiles: cute.Tensor, stream: cuda.CUstream):
    _row_tiles(pairs, rows, ends, tiles).launch(
        grid=(cute.ceil_div(cute.size(ends, mode=[0]), 128), 1, 1),
        block=(128, 1, 1), stream=stream,
    )


_LAYOUTS = {
    scales: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 1), cutlass.Int32, cutlass.Int32,),
    triangle_elements: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 1), (cutlass.Float32, 2), (cutlass.Int32, 1), (cutlass.Uint32, 2), cutlass.Int32,),
    edge_inputs: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 1), (cutlass.Float32, 2), (cutlass.Int32, 1), (cutlass.Int32, 1),),
    edge_elements: ((cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 1), (cutlass.Uint32, 2), (cutlass.Int32, 1), cutlass.Int32,),
    tetrahedron_elements: ((cutlass.Int32, 2), (cutlass.Uint32, 2), cutlass.Int32, cutlass.Int32, cutlass.Int32,),
    topology_keys: ((cutlass.Uint32, 2), (cutlass.Int32, 1), (cutlass.Uint32, 2), (cutlass.Int32, 1), cutlass.Int32,),
    partition: ((cutlass.Int32, 2),)*2 + ((cutlass.Int32, 1),)*6 + (cutlass.Int32,)*3,
    publish_rows: tuple((cutlass.Int32, r) for r in (2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 1)) + (cutlass.Int32,)*2,
    pair_source_flags: ((cutlass.Uint32, 2), (cutlass.Int32, 1), (cutlass.Int32, 2), (cutlass.Int32, 1), (cutlass.Int32, 1)),
    pair_source_publish: ((cutlass.Uint32, 2), (cutlass.Int32, 1), (cutlass.Int32, 2), (cutlass.Int32, 1), (cutlass.Uint32, 2), (cutlass.Int32, 1), (cutlass.Int32, 1), (cutlass.Int32, 1), (cutlass.Int32, 2), (cutlass.Int32, 1), cutlass.Int32,),
    capacity: ((cutlass.Int32, 1), (cutlass.Int32, 2), (cutlass.Int32, 1),),
    tile_counts: ((cutlass.Int32, 1), (cutlass.Int32, 1), (cutlass.Int32, 1), (cutlass.Int32, 1)),
    row_tiles: ((cutlass.Int32, 2), (cutlass.Int32, 1), (cutlass.Int32, 1), (cutlass.Int32, 2)),
}


def aot_exports():
    return kernel_exports("assembly_preparation", *_LAYOUTS)


def aot_arguments(function, choices):
    return descriptor_arguments(choices, _LAYOUTS[function])
