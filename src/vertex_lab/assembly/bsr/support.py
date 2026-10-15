"""Ordered contact support and dynamic BSR rows, with block-local publication."""

from types import SimpleNamespace

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import shared_or
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.assembly.bsr.data import AssemblyData, dimensions


@T.macro
def size_order(size):
    return T.if_then_else(
        size <= 1, 0, 32 - T.call_extern("int32", "__clz", T.uint32(size - 1))
    )


@T.macro
def arena_take(tree, pool, unit, length, result):
    want, height = size_order(T.ceildiv(length, unit)), size_order(pool // unit)
    result[0] = -1
    if T.int32(tree[1]) >= want:
        level = T.alloc_var("int32", init=height)
        node = T.alloc_var("int32", init=1)
        base = T.alloc_var("int32", init=0)
        span = T.alloc_var("int32", init=pool)
        while level > want:
            if T.int32(tree[node]) == level:
                tree[2 * node] = T.int8(level - 1)
                tree[2 * node + 1] = T.int8(level - 1)
            span //= 2
            level -= 1
            if T.int32(tree[2 * node]) >= want:
                node *= 2
            else:
                node = 2 * node + 1
                base += span
        tree[node] = T.int8(-1)
        while node > 1:
            node //= 2
            tree[node] = T.max(tree[2 * node], tree[2 * node + 1])
        result[0] = base


@T.macro
def arena_release(tree, pool, unit, base, size):
    node = T.alloc_var("int32", init=pool // size + base // size)
    level = T.alloc_var("int32", init=size_order(size // unit))
    tree[node] = T.int8(level)
    while node > 1:
        node //= 2
        level += 1
        left, right = T.int32(tree[2 * node]), T.int32(tree[2 * node + 1])
        tree[node] = T.int8(
            T.if_then_else(
                left == level - 1 and right == level - 1, level, T.max(left, right)
            )
        )


@T.macro
def block_scan(value, scratch, output, thread, tile):
    lane, warp = thread % 32, thread // 32
    inclusive = T.alloc_var("int32", init=value)
    for level in T.unroll(5):
        other = T.shfl_up(inclusive, 1 << level)
        if lane >= 1 << level:
            inclusive += other
    if lane == 31:
        scratch[warp] = inclusive
    T.sync_threads()
    output[0] = inclusive - value
    output[1] = 0
    for k in T.unroll(tile // 32):
        if k < warp:
            output[0] += scratch[k]
        output[1] += scratch[k]
    T.sync_threads()


@T.macro
def source_less(a, b, keys):
    sa, sb = a // 4, b // 4
    return keys[0, sa] < keys[0, sb] or (
        keys[0, sa] == keys[0, sb]
        and (
            keys[1, sa] < keys[1, sb] or (keys[1, sa] == keys[1, sb] and a % 4 < b % 4)
        )
    )


@T.macro
def find_column(metadata, begin, end, column):
    low = T.alloc_var("int32", init=begin)
    high = T.alloc_var("int32", init=end)
    while low < high:
        middle = (low + high) // 2
        if metadata[middle, 0] < column:
            low = middle + 1
        else:
            high = middle
    return low


@T.macro
def order_sources(s, begin, end, thread):
    width = T.alloc_var("int32", init=1)
    parity = T.alloc_var("int32", init=0)
    while width < end - begin:
        for at in T.serial(begin + thread, end, step=128):
            relative = at - begin
            base = relative // (2 * width) * (2 * width)
            right = relative - base >= width
            start = begin + base + T.if_then_else(right, 0, width)
            low = T.alloc_var("int32", init=start)
            high = T.alloc_var("int32", init=T.min(start + width, end))
            value = T.if_then_else(parity == 0, s.births[at], s.corner_work[at])
            while low < high:
                middle = (low + high) // 2
                other = T.if_then_else(
                    parity == 0, s.births[middle], s.corner_work[middle]
                )
                before = source_less(other, value, s.keys)
                if before:
                    low = middle + 1
                else:
                    high = middle
            destination = begin + base + (relative - base) % width + low - start
            if parity == 0:
                s.corner_work[destination] = value
            else:
                s.births[destination] = value
        T.sync_threads()
        width *= 2
        parity = 1 - parity
    if parity != 0:
        for at in T.serial(begin + thread, end, step=128):
            s.births[at] = s.corner_work[at]
    T.sync_threads()


_fields = {
    "retire": "contact_sources control previous seen rank free free_count counts",
    "reset": "control cursor old_offsets contact_offsets contact_ends bits",
    "counts": "integers counts plane_counts control corner_counts reserve contact_offsets contact_ends corner_work arena",
    "emit": "control counts contact_rows ids rank reserve cursor births integers bits",
    "order": "control counts cursor contact_offsets contact_ends old_offsets reserve births contact_sources corner_work rank keys material_rows material_cols bits degrees ids integers",
    "prefix": "counts error control degrees rows row_arena active",
    "columns": "error control rows bits metadata",
    "destinations": "error control pairs rows metadata destinations",
    "references": "error control rows metadata",
}


@T.macro
def retire(s, p, layout, block, thread):
    for row in T.serial(block * 128 + thread, s.control[1], step=layout.jobs * 128):
        slot = s.previous[row]
        if s.seen[slot] != s.control[0]:
            rekey = s.seen[slot] == -s.control[0]
            for corner in T.unroll(4):
                at = s.rank[4 * slot + corner]
                if at >= 0:
                    s.contact_sources[at] = -1
                s.rank[4 * slot + corner] = -1
            if rekey:
                s.seen[slot] = s.control[0]
            else:
                at = T.atomic_add(s.free_count[0], 1, return_prev=True)
                if at < layout.cap:
                    s.free[at] = slot
                else:
                    T.atomic_or(s.counts[2], 1)
            T.atomic_or(s.control[3], 1)


@T.macro
def reset(s, p, layout, block, thread):
    if s.control[3] != 0 or s.control[0] == 1:
        at = block * 128 + thread
        if at < layout.n:
            s.cursor[at] = 0
            s.old_offsets[at] = s.contact_offsets[at]
            s.old_offsets[layout.n + at] = s.contact_ends[at]
        if not layout.indices_only and at < (layout.nodes - p.soft) * layout.words:
            word = at % layout.words
            lo = T.max(0, T.min(32, p.soft - word * 32))
            hi = T.max(0, T.min(32, layout.nodes - word * 32))
            low = T.if_then_else(
                lo == 32,
                T.uint32(0xFFFFFFFF),
                (T.uint32(1) << lo) - T.uint32(1),
            )
            high = T.if_then_else(
                hi == 32,
                T.uint32(0xFFFFFFFF),
                (T.uint32(1) << hi) - T.uint32(1),
            )
            s.bits[p.soft + at // layout.words, word] = high & ~low


@T.macro
def counts(s, p, layout, block, thread):
    scan = T.alloc_shared((8,), "int32")
    carry = T.alloc_shared((1,), "int32")
    requests = T.alloc_shared((1,), "int32")
    offsets = T.alloc_local((2,), "int32")
    allocated = T.alloc_local((1,), "int32")
    if thread == 0:
        s.integers[2] = T.min(s.counts[0], layout.cap)
        s.integers[3] = T.min(s.counts[1], layout.cap)
        if s.counts[1] + s.plane_counts[0] > layout.cap:
            T.atomic_or(s.counts[2], 1)
    if (s.control[3] != 0 or s.control[0] == 1) and s.counts[2] == 0:
        if thread == 0:
            carry[0], requests[0] = 0, 0
        T.sync_threads()
        for first in T.serial(0, layout.n, step=256):
            vertex = first + thread
            value = T.if_then_else(vertex < layout.n, s.corner_counts[vertex + 1], 0)
            block_scan(value, scan, offsets, thread, 256)
            if vertex < layout.n:
                s.reserve[3 * layout.n + vertex] = carry[0] + offsets[0]
                s.contact_ends[vertex] = s.contact_offsets[vertex] + value
            resize = vertex < layout.n and (
                s.reserve[2 * layout.n + vertex] > 0 or value > s.reserve[vertex]
            )
            mask = T.uint32(T.ballot_sync(resize))
            start = T.alloc_var("int32", init=0)
            if thread % 32 == 0 and mask != 0:
                start = T.atomic_add(
                    requests[0], T.int32(T.popcount(mask)), return_prev=True
                )
            start = T.shfl_sync(start, 0)
            if resize:
                at = start + T.int32(
                    T.popcount(mask & ((T.uint32(1) << (thread % 32)) - T.uint32(1)))
                )
                if at < 8 * layout.cap:
                    s.corner_work[at] = vertex
                else:
                    T.atomic_or(s.counts[2], 1)
            T.sync_threads()
            if thread == 0:
                carry[0] += offsets[1]
            T.sync_threads()
        if thread == 0:
            s.contact_offsets[layout.n] = carry[0]
            if carry[0] > 4 * layout.cap:
                T.atomic_or(s.counts[2], 1)
        T.sync_threads()
        if s.counts[2] == 0 and thread < 32:
            for first in T.serial(0, requests[0], step=32):
                vertex = T.if_then_else(
                    first + thread < requests[0],
                    s.corner_work[first + thread],
                    layout.n,
                )
                size = T.if_then_else(
                    vertex < layout.n, s.reserve[2 * layout.n + vertex], 0
                )
                pending = T.alloc_var("uint32", init=T.uint32(T.ballot_sync(size > 0)))
                while pending != 0:
                    lane = T.call_extern("int32", "__ffs", pending) - 1
                    pending &= pending - T.uint32(1)
                    base = T.shfl_sync(
                        T.if_then_else(
                            vertex < layout.n, s.reserve[layout.n + vertex], 0
                        ),
                        lane,
                    )
                    count = T.shfl_sync(size, lane)
                    if thread == 0:
                        arena_release(s.arena, p.pool, 8, base, count)
                if size > 0:
                    s.reserve[2 * layout.n + vertex] = 0
            for first in T.serial(0, requests[0], step=32):
                vertex = T.if_then_else(
                    first + thread < requests[0],
                    s.corner_work[first + thread],
                    layout.n,
                )
                length = T.if_then_else(
                    vertex < layout.n, s.corner_counts[vertex + 1], 0
                )
                capacity = T.if_then_else(vertex < layout.n, s.reserve[vertex], 0)
                resize = vertex < layout.n and length > capacity
                pending = T.alloc_var("uint32", init=T.uint32(T.ballot_sync(resize)))
                while pending != 0:
                    lane = T.call_extern("int32", "__ffs", pending) - 1
                    pending &= pending - T.uint32(1)
                    requested = T.shfl_sync(length, lane)
                    allocated[0] = 0
                    if thread == 0 and requested != 0:
                        arena_take(s.arena, p.pool, 8, requested, allocated)
                    base = T.shfl_sync(allocated[0], 0)
                    if thread == lane:
                        if base < 0:
                            T.atomic_or(s.counts[2], 1)
                        else:
                            s.reserve[layout.n + vertex] = s.contact_offsets[vertex]
                            s.reserve[2 * layout.n + vertex] = capacity
                            s.reserve[vertex] = T.if_then_else(
                                requested != 0,
                                8 << size_order(T.ceildiv(requested, 8)),
                                0,
                            )
                            s.contact_offsets[vertex] = base
                if vertex < layout.n:
                    s.contact_ends[vertex] = s.contact_offsets[vertex] + length


@T.macro
def emit(s, p, layout, block, thread):
    if (s.control[3] != 0 or s.control[0] == 1) and s.counts[2] == 0:
        for row in T.serial(
            block * 128 + thread, T.min(s.counts[1], layout.cap), step=128 * 128
        ):
            slot = s.contact_rows[row]
            if slot >= 0:
                ids = T.alloc_local((4,), "int32")
                rigid = T.alloc_var("bool", init=False)
                for corner in T.unroll(4):
                    ids[corner] = s.ids[corner, slot]
                    rigid = rigid or ids[corner] >= p.soft
                fresh = s.rank[slot * 4] < 0
                if fresh or rigid:
                    targets = T.alloc_local((8,), "int32")
                    count = T.alloc_var("int32", init=0)
                    for corner in T.unroll(4):
                        vertex = ids[corner]
                        if vertex >= 0:
                            code = 4 * slot + corner
                            if fresh and s.rank[code] < 0:
                                at = s.reserve[3 * layout.n + vertex] + T.atomic_add(
                                    s.cursor[vertex], 1, return_prev=True
                                )
                                s.births[at] = code
                            if rigid and not layout.indices_only:
                                body = T.if_then_else(
                                    vertex < p.soft,
                                    -1,
                                    s.integers[s.integers[Field.vertex_body] + vertex],
                                )
                                targets[count] = T.if_then_else(
                                    body < 0, vertex, p.soft + 2 * body
                                )
                                count += 1
                                if body >= 0:
                                    targets[count] = p.soft + 2 * body + 1
                                    count += 1
                    if not layout.indices_only:
                        for a in T.serial(count):
                            node = targets[a]
                            duplicate = T.alloc_var("bool", init=False)
                            for k in T.serial(a):
                                duplicate = duplicate or targets[k] == node
                            if node >= p.soft and not duplicate:
                                for b in T.serial(count):
                                    column = targets[b]
                                    word = column // 32
                                    if column != node and column < p.soft:
                                        prior = T.alloc_var("bool", init=False)
                                        for k in T.serial(b):
                                            prior = prior or (
                                                targets[k] // 32 == word
                                                and targets[k] != node
                                                and targets[k] < p.soft
                                            )
                                        if not prior:
                                            bits = T.alloc_var("uint32", init=0)
                                            for k in T.serial(b, count):
                                                if (
                                                    targets[k] // 32 == word
                                                    and targets[k] != node
                                                    and targets[k] < p.soft
                                                ):
                                                    bits |= T.uint32(1) << (
                                                        targets[k] % 32
                                                    )
                                            T.atomic_or(s.bits[node, word], bits)


@T.macro
def order(s, p, layout, block, thread):
    bits = T.alloc_shared((T.max(1, layout.words),), "uint32")
    scratch = T.alloc_shared((4,), "int32")
    kept = T.alloc_shared((1,), "int32")
    scan = T.alloc_local((2,), "int32")
    if (s.control[3] != 0 or s.control[0] == 1) and s.counts[2] == 0:
        row = block
        changed = row < layout.n and (
            s.control[0] <= 1
            or s.cursor[row] > 0
            or s.contact_ends[row] - s.contact_offsets[row]
            != s.old_offsets[layout.n + row] - s.old_offsets[row]
        )
        rebuild = not layout.indices_only and row < p.soft and changed
        if changed:
            begin, births = s.contact_offsets[row], s.cursor[row]
            old_begin, old_end = s.old_offsets[row], s.old_offsets[layout.n + row]
            temporary = s.reserve[3 * layout.n + row]
            if thread == 0:
                kept[0] = 0
            T.sync_threads()
            for base in T.serial(old_begin, old_end, step=128):
                code = T.if_then_else(
                    base + thread < old_end,
                    s.contact_sources[base + thread],
                    -1,
                )
                block_scan(T.int32(code >= 0), scratch, scan, thread, 128)
                if code >= 0:
                    s.corner_work[4 * layout.cap + temporary + kept[0] + scan[0]] = code
                T.sync_threads()
                if thread == 0:
                    kept[0] += scan[1]
                T.sync_threads()
            if births > 0:
                order_sources(s, temporary, temporary + births, thread)
            for j in T.serial(thread, kept[0] + births, step=128):
                old = j < kept[0]
                own = T.if_then_else(old, j, j - kept[0])
                code = T.if_then_else(
                    old,
                    s.corner_work[4 * layout.cap + temporary + own],
                    s.births[temporary + own],
                )
                low = T.alloc_var("int32", init=0)
                high = T.alloc_var("int32", init=T.if_then_else(old, births, kept[0]))
                while low < high:
                    middle = (low + high) // 2
                    other = T.if_then_else(
                        old,
                        s.births[temporary + middle],
                        s.corner_work[4 * layout.cap + temporary + middle],
                    )
                    before = source_less(other, code, s.keys)
                    if before:
                        low = middle + 1
                    else:
                        high = middle
                at = begin + own + low
                s.contact_sources[at] = code
                s.rank[code] = at
        if not layout.indices_only:
            if rebuild:
                for word in T.serial(thread, layout.words, step=128):
                    bits[word] = T.uint32(0)
                T.sync_threads()
                for j in T.serial(
                    s.material_rows[row] + thread,
                    s.material_rows[row + 1],
                    step=128,
                ):
                    column = s.material_cols[j]
                    if column != row:
                        shared_or(bits[column // 32], T.uint32(1) << (column % 32))
                for at in T.serial(
                    s.contact_offsets[row] + thread,
                    s.contact_ends[row],
                    step=128,
                ):
                    slot = s.contact_sources[at] // 4
                    for corner in T.unroll(4):
                        vertex = s.ids[corner, slot]
                        if vertex >= 0:
                            body = T.if_then_else(
                                vertex < p.soft,
                                -1,
                                s.integers[s.integers[Field.vertex_body] + vertex],
                            )
                            if body < 0:
                                if vertex != row:
                                    shared_or(
                                        bits[vertex // 32],
                                        T.uint32(1) << (vertex % 32),
                                    )
                            else:
                                for part in T.unroll(2):
                                    column = p.soft + 2 * body + part
                                    shared_or(
                                        bits[column // 32],
                                        T.uint32(1) << (column % 32),
                                    )
                T.sync_threads()
                for word in T.serial(thread, layout.words, step=128):
                    s.bits[row, word] = bits[word]
            if not layout.indices_only and (
                rebuild or (row >= p.soft and row < layout.nodes)
            ):
                count = T.alloc_var("int32", init=0)
                for word in T.serial(thread, layout.words, step=128):
                    count += T.int32(T.popcount(s.bits[row, word]))
                for level in T.unroll(5):
                    count += T.shfl_down(count, 16 >> level)
                if thread % 32 == 0:
                    scratch[thread // 32] = count
                T.sync_threads()
                if thread == 0:
                    s.degrees[row] = ~(
                        scratch[0] + scratch[1] + scratch[2] + scratch[3]
                    )


@T.macro
def prefix(s, p, layout, block, thread):
    if thread == 0:
        s.active[0] = 0
    allocated = T.alloc_local((1,), "int32")
    if s.counts[2] != 0:
        if thread == 0:
            T.atomic_add(s.error[0], 1)
    elif s.control[3] != 0 or s.control[0] <= 1:
        grow = T.alloc_var("bool", init=False)
        for row in T.serial(thread, layout.nodes, step=256):
            dirty = s.degrees[row] < 0 or s.control[0] <= 1
            s.rows[4 * row + 3] = T.int32(dirty)
            if s.degrees[row] < 0:
                s.degrees[row] = ~s.degrees[row]
            grow = grow or s.degrees[row] > s.rows[4 * row + 2]
            s.rows[4 * row + 1] = s.rows[4 * row] + s.degrees[row]
        growing = T.syncthreads_or(grow)
        if growing != 0 and thread < 32:
            for first in T.serial(0, layout.nodes, step=32):
                row = first + thread
                count = T.if_then_else(row < layout.nodes, s.degrees[row], 0)
                capacity = T.if_then_else(row < layout.nodes, s.rows[4 * row + 2], 0)
                pending = T.alloc_var(
                    "uint32",
                    init=T.uint32(
                        T.ballot_sync(row < layout.nodes and count > capacity)
                    ),
                )
                while pending != 0:
                    lane = T.call_extern("int32", "__ffs", pending) - 1
                    pending &= pending - T.uint32(1)
                    target, size, old = (
                        T.shfl_sync(row, lane),
                        T.shfl_sync(count, lane),
                        T.shfl_sync(capacity, lane),
                    )
                    if thread == 0:
                        unit = T.min(8, p.pool)
                        if old != 0:
                            arena_release(
                                s.row_arena,
                                p.pool,
                                unit,
                                s.rows[4 * target],
                                old,
                            )
                        allocated[0] = 0
                        if size != 0:
                            arena_take(s.row_arena, p.pool, unit, size, allocated)
                        if allocated[0] < 0:
                            T.atomic_add(s.error[0], 1)
                        else:
                            s.rows[4 * target] = allocated[0]
                            s.rows[4 * target + 2] = T.if_then_else(
                                size != 0,
                                unit << size_order(T.ceildiv(size, unit)),
                                0,
                            )
                T.sync_warp()
                if row < layout.nodes:
                    s.rows[4 * row + 1] = s.rows[4 * row] + count


@T.macro
def columns(s, p, layout, block, thread):
    scan = T.alloc_shared((4,), "int32")
    carry = T.alloc_shared((1,), "int32")
    offsets = T.alloc_local((2,), "int32")
    row = block
    if (
        s.error[0] == 0
        and (s.control[3] != 0 or s.control[0] <= 1)
        and (s.rows[4 * row + 3] & 1) != 0
    ):
        if thread == 0:
            carry[0] = s.rows[4 * row]
        T.sync_threads()
        rigid = layout.nodes - p.soft
        full_floats = (9 * (p.tasks + layout.nodes * rigid) + 1) & ~1
        for base in T.serial(0, layout.words, step=128):
            word = T.alloc_var(
                "uint32",
                init=T.if_then_else(
                    base + thread < layout.words,
                    s.bits[row, base + thread],
                    T.uint32(0),
                ),
            )
            block_scan(T.int32(T.popcount(word)), scan, offsets, thread, 128)
            at = T.alloc_var("int32", init=carry[0] + offsets[0])
            while word != 0:
                column = (
                    (base + thread) * 32 + T.call_extern("int32", "__ffs", word) - 1
                )
                word &= word - T.uint32(1)
                s.metadata[at, 0] = column
                if row < p.soft and column > row and column < p.soft:
                    T.atomic_or(s.rows[4 * column + 3], 2)
                if column >= row:
                    full = column >= p.soft
                    offset = T.if_then_else(
                        full,
                        9 * (p.tasks + row * rigid + column - p.soft),
                        full_floats + 6 * at,
                    )
                    s.metadata[at, 1] = (offset << 2) | T.if_then_else(full, 0, 2)
                at += 1
            T.sync_threads()
            if thread == 0:
                carry[0] += offsets[1]
            T.sync_threads()


@T.macro
def destinations(s, p, layout, block, thread):
    k = block * 128 + thread
    if (
        s.error[0] == 0
        and (s.control[3] != 0 or s.control[0] <= 1)
        and k < layout.tasks
    ):
        vertex, peer = s.pairs[k, 0], s.pairs[k, 1]
        if (s.rows[4 * vertex + 3] & 1) != 0:
            at = T.alloc_var("int32", init=-1)
            if vertex != peer:
                at = find_column(
                    s.metadata,
                    s.rows[4 * vertex],
                    s.rows[4 * vertex + 1],
                    peer,
                )
            if vertex != peer and (
                at == s.rows[4 * vertex + 1] or s.metadata[at, 0] != peer
            ):
                T.atomic_add(s.error[0], 1)
            else:
                if vertex != peer:
                    s.metadata[at, 1] = (k * 9) << 2
                for axis in T.unroll(3):
                    s.destinations[k, axis] = T.if_then_else(
                        vertex == peer,
                        -(vertex * 3 + axis) - 1,
                        (s.metadata[at, 1] >> 2) + axis * 3,
                    )
                    s.destinations[k, axis + 3] = -1


@T.macro
def references(s, p, layout, block, thread):
    row = block
    if (
        s.error[0] == 0
        and (s.control[3] != 0 or s.control[0] <= 1)
        and (s.rows[4 * row + 3] & 3) != 0
    ):
        for at in T.serial(s.rows[4 * row] + thread, s.rows[4 * row + 1], step=128):
            column = s.metadata[at, 0]
            if column < row:
                destination = find_column(
                    s.metadata,
                    s.rows[4 * column],
                    s.rows[4 * column + 1],
                    row,
                )
                if (
                    destination == s.rows[4 * column + 1]
                    or s.metadata[destination, 0] != row
                ):
                    T.atomic_add(s.error[0], 1)
                    s.metadata[at, 1] = 0
                else:
                    s.metadata[at, 1] = s.metadata[destination, 1] | 1


_emitters = {
    "retire": retire,
    "reset": reset,
    "counts": counts,
    "emit": emit,
    "order": order,
    "prefix": prefix,
    "columns": columns,
    "destinations": destinations,
    "references": references,
}


@variants(
    *((mode,) for mode in _fields),
    *((mode, True) for mode in ("retire", "reset", "counts", "emit", "order")),
    policy="grouped_jit",
)
def support_program(mode, indices_only=False):
    d = dimensions()
    n, nodes, cap = (d[name] for name in ("geometry_n", "nodes", "cap"))
    if indices_only:
        nodes = 0
    words = T.ceildiv(nodes, 32)
    tile = 256 if mode in ("counts", "prefix") else 128
    emit = _emitters[mode]

    @T.prim_func
    def main():
        fields = _fields[mode].split()
        if indices_only:
            fields = [
                name
                for name in fields
                if name not in ("bits", "degrees", "material_rows", "material_cols")
            ]
        s = AssemblyData.declare(d, fields)
        p = arguments(
            **{
                name: T.int32
                for name in {
                    "reset": ("soft",),
                    "emit": ("soft",),
                    "order": ("soft",),
                    "counts": ("pool",),
                    "prefix": ("pool",),
                    "columns": ("soft", "tasks"),
                }.get(mode, ())
            }
        )
        jobs = {
            "retire": T.min(128, T.ceildiv(cap, 128)),
            "reset": T.ceildiv(
                T.max(n, (nodes - (p.soft if mode == "reset" else 0)) * words), 128
            ),
            "counts": 1,
            "emit": 128,
            "order": T.max(n, nodes),
            "prefix": 1,
            "columns": nodes,
            "destinations": T.ceildiv(d["tasks"], 128),
            "references": nodes,
        }[mode]

        layout = SimpleNamespace(
            n=n,
            nodes=nodes,
            cap=cap,
            words=words,
            jobs=jobs,
            tasks=d["tasks"],
            indices_only=indices_only,
        )
        with T.Kernel(jobs, threads=tile) as block:
            thread = T.get_thread_binding()
            emit(s, p, layout, block, thread)

    return main.with_attr("global_symbol", "bsr_" + mode)
