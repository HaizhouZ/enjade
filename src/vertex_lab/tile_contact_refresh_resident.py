# ruff: noqa: E741
"""One world owns contact identity refresh through ordered CSR publication."""

import tilelang.language.common as T
from .fields import Field
from .tile_types import GeometryState, ContactSlots, ContactModel
from .tile_contact_geometry import emit_pair, publish_response
from .tile_contact_persistence import persistent_contact
from .tile_contact_slots import publish_slot, slot_hash, evaluate_slot_response
from .tile_dual_local_pcg import dual_state_point
from .tile_contact_order import order_vertex


from vertex_lab.kernel_api import (
    make_resident_refresh as make_resident_refresh,
)


def resident_refresh_program(threads=512):
    worlds, n, ni, nf, cap, cache_cap, size, words = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "cap", "cache_cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        InputKeys: T.Tensor((worlds, cap, 3), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Keys: T.Tensor((worlds, 3, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, 4, cap), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Free: T.Tensor((worlds, cap), "int32"),
        FreeCount: T.Tensor((worlds,), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Table: T.Tensor((worlds, size), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        OrderRank: T.Tensor((worlds, cap * 4), "int32"),
        Heads: T.Tensor((worlds, n + 1), "int32"),
        Episode: T.Tensor((worlds, cap), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        OrderOffsets: T.Tensor((worlds, 2, n + 1), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Trial: T.Tensor((worlds, n, 3), "float32"),
        Response: T.Tensor((worlds, 5, cap), "float32"),
        first: T.int32,
        extent: T.int32,
        lookup_size: T.int32,
        colors: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            positions = T.alloc_shared((n, 3), "float32")
            prefix = T.alloc_shared((extent,), "int32")
            lookup = T.alloc_shared((lookup_size,), "int32")
            local_enabled = Control[w, 1] <= lookup_size // 2
            if local_enabled:
                for h in T.Parallel(lookup_size):
                    lookup[h] = cap
            T.sync_threads()
            if local_enabled:
                for step in T.serial(T.ceildiv(Control[w, 1], threads)):
                    for lane in T.Parallel(threads):
                        row = step * threads + lane
                        if row < Control[w, 1]:
                            value = T.alloc_var("int32", init=Previous[w, row])
                            location = T.alloc_var(
                                "int32",
                                init=slot_hash(
                                    Keys[w, 0, value],
                                    Keys[w, 1, value],
                                    Keys[w, 2, value],
                                    lookup_size,
                                ),
                            )
                            attempt = T.alloc_var("int32", init=0)
                            while value < cap and attempt < lookup_size:
                                previous = T.atomic_min(
                                    lookup[location], value, return_prev=True
                                )
                                value = T.max(value, previous)
                                location = (location + 1) & (lookup_size - 1)
                                attempt += 1
            T.sync_threads()
            ii = T.make_tensor(I.access_ptr("rw", offset=w * ni), (ni,), "int32")
            ff = T.make_tensor(F.access_ptr("rw", offset=w * nf), (nf,), "float32")
            cc = T.make_tensor(Counts.access_ptr("rw", offset=w * 3), (3,), "int32")
            kk = T.make_tensor(
                InputKeys.access_ptr("rw", offset=w * cap * 3), (cap, 3), "int32"
            )
            ss = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(ii, ff, positions, cc, kk, ss, Geometry)
            slots = ContactSlots(
                Keys,
                Ids,
                Weights,
                Data,
                State,
                Seen,
                Control,
                Rows,
                Births,
                Table,
                Mask,
                Degrees,
            )
            model = ContactModel(I, F, Settings, colors, layout)
            # Reset only live headers and per-vertex owners, never queue capacity.
            for v in T.Parallel(n + 1):
                Degrees[w, v] = 0
                Heads[w, v] = -1
                if v < n:
                    Cursor[w, v] = 0
                    I[w, layout[Field.dat_mask] + v] = 0
                    for k in T.unroll(3):
                        positions[v, k] = Q[w, v, k]
                    for k in T.unroll(6):
                        H[0, v, k, w] = 0
                if v == n:
                    Heads[w, n] = 0
                    Counts[w, 0] = 0
                    Counts[w, 1] = 0
                    I[w, Field.candidate_count] = 0
                    I[w, Field.contact_count] = 0
                    I[w, Field.dat_vertex_count] = 0
                    if Control[w, 0] < 2147483647:
                        Control[w, 0] += 1
                    else:
                        T.atomic_or(Counts[w, 2], 2)
                    Control[w, 2] = 0
                    Control[w, 3] = 0
            T.sync_threads()
            for step in T.serial(T.ceildiv(Control[w, 1], threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < Control[w, 1]:
                        persistent_contact(
                            F,
                            Q,
                            Counts,
                            Settings,
                            Keys,
                            Ids,
                            Weights,
                            Data,
                            Previous,
                            Episode,
                            Geometry,
                            Heads,
                            Raw,
                            batch,
                            slots,
                            model,
                            layout,
                            n,
                            cap,
                            True,
                            w,
                            row,
                            first,
                        )
            T.sync_threads()
            for step in T.serial(T.ceildiv(Sizes[w, 0] + Sizes[w, 1], threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < Sizes[w, 0] + Sizes[w, 1]:
                        kind = T.int32(row >= Sizes[w, 0])
                        source = T.if_then_else(
                            kind == 0, row, cache_cap - 1 - (row - Sizes[w, 0])
                        )
                        emit_pair(
                            batch,
                            kind,
                            Queue[w, source, 0],
                            Queue[w, source, 1],
                            0,
                            w,
                            None,
                            None,
                            first,
                            False,
                            (Heads, Raw),
                            (Keys, Table),
                            lookup,
                            local_enabled,
                        )
            T.sync_threads()
            for step in T.serial(T.ceildiv(T.min(Heads[w, n], cap), threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min(Heads[w, n], cap):
                        publish_response(
                            ii,
                            ff,
                            Raw,
                            Geometry,
                            Heads,
                            batch,
                            slots,
                            model,
                            cc,
                            n,
                            w,
                            row,
                            first,
                            lookup,
                            local_enabled,
                        )
            T.sync_threads()
            for step in T.serial(T.ceildiv(Control[w, 1], threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < Control[w, 1]:
                        slot = Previous[w, row]
                        if Seen[w, slot] != Control[w, 0]:
                            free = T.atomic_add(FreeCount[w], 1, return_prev=True)
                            if free < cap:
                                Free[w, free] = slot
                            else:
                                T.atomic_or(Counts[w, 2], 1)
                            T.atomic_or(Control[w, 3], 1)
            T.sync_threads()
            for step in T.serial(T.ceildiv(Control[w, 2], threads)):
                for lane in T.Parallel(threads):
                    birth = step * threads + lane
                    if birth < Control[w, 2]:
                        row = Births[w, birth]
                        available = T.atomic_add(FreeCount[w], -1, return_prev=True)
                        if available > 0:
                            slot = Free[w, available - 1]
                            Rows[w, row] = slot
                            Seen[w, slot] = Control[w, 0]
                            Episode[w, slot] = 1
                            for h in T.unroll(4):
                                OrderRank[w, 4 * slot + h] = -1
                            for k in T.unroll(3):
                                Keys[w, k, slot] = InputKeys[w, row, k]
                            publish_slot(w, row, slot, 1, first, model, slots)
                        else:
                            T.atomic_or(Counts[w, 2], 1)
            T.sync_threads()
            for v in T.Parallel(extent):
                prefix[v] = 0
                if v <= n:
                    prefix[v] = Degrees[w, v]
            T.sync_threads()
            scan = T.alloc_shared((threads,), "int32")
            carry = T.alloc_shared((1,), "int32")
            for once in T.Parallel(1):
                carry[0] = 0
            T.sync_threads()
            for block in T.serial(T.ceildiv(extent, threads)):
                for lane in T.Parallel(threads):
                    idx = block * threads + lane
                    scan[lane] = T.if_then_else(idx < extent, prefix[idx], 0)
                T.sync_threads()
                T.cumsum(scan, scan)
                T.sync_threads()
                for lane in T.Parallel(threads):
                    idx = block * threads + lane
                    if idx < extent:
                        prefix[idx] = carry[0] + scan[lane]
                T.sync_threads()
                for once in T.Parallel(1):
                    carry[0] += scan[threads - 1]
                T.sync_threads()
            T.sync_threads()
            if Control[w, 3] != 0:
                for v in T.Parallel(n + 1):
                    OrderOffsets[w, 1, v] = OrderOffsets[w, 0, v]
                for step in T.serial(T.ceildiv(OrderOffsets[w, 0, n], threads)):
                    for lane in T.Parallel(threads):
                        entry = step * threads + lane
                        if entry < OrderOffsets[w, 0, n]:
                            OrderWork[w, entry] = -1
                for step in T.serial(T.ceildiv(TableEntries[w, cap], threads)):
                    for lane in T.Parallel(threads):
                        entry = step * threads + lane
                        if entry < TableEntries[w, cap]:
                            Table[w, TableEntries[w, entry]] = cap
            T.sync_threads()
            for lane in T.Parallel(threads):
                if lane == 0:
                    I[w, Field.candidate_count] = T.min(Counts[w, 0], cap)
                    I[w, Field.contact_count] = T.min(Counts[w, 1], cap)
                    if Counts[w, 1] + PlaneCounts[w] > cap:
                        T.atomic_or(Counts[w, 2], 1)
                    if Control[w, 3] != 0:
                        TableEntries[w, cap] = 0
            T.sync_threads()
            for step in T.serial(
                T.ceildiv(
                    T.max(T.min(Counts[w, 0], cap), T.min(Counts[w, 1], cap)), threads
                )
            ):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min(Counts[w, 0], cap):
                        for h in T.unroll(4):
                            v = I[w, layout[Field.dat_candidates] + 5 * row + h + 1]
                            seen = T.atomic_max(
                                I[w, layout[Field.dat_mask] + v], 1, return_prev=True
                            )
                            if seen == 0:
                                item = T.atomic_add(
                                    I[w, Field.dat_vertex_count], 1, return_prev=True
                                )
                                I[w, layout[Field.dat_vertices] + item] = v
                    if row < T.min(Counts[w, 1], cap):
                        slot = Rows[w, row]
                        if slot >= 0:
                            for h in T.unroll(4):
                                v = Ids[w, h, slot]
                                if v >= 0:
                                    entry = 4 * slot + h
                                    previous = OrderRank[w, entry]
                                    if previous >= 0:
                                        OrderWork[w, previous] = entry
                                    else:
                                        target = T.atomic_add(
                                            Cursor[w, v], 1, return_prev=True
                                        )
                                        OrderWork[w, 4 * cap + prefix[v] + target] = (
                                            entry
                                        )
                            if Control[w, 3] != 0:
                                value = T.alloc_var("int32", init=slot)
                                location = T.alloc_var(
                                    "int32",
                                    init=slot_hash(
                                        Keys[w, 0, slot],
                                        Keys[w, 1, slot],
                                        Keys[w, 2, slot],
                                        size,
                                    ),
                                )
                                attempts = T.alloc_var("int32", init=0)
                                while value < cap and attempts < size:
                                    previous = T.atomic_min(
                                        Table[w, location], value, return_prev=True
                                    )
                                    if previous == cap:
                                        entry = T.atomic_add(
                                            TableEntries[w, cap], 1, return_prev=True
                                        )
                                        if entry < cap:
                                            TableEntries[w, entry] = location
                                        else:
                                            T.atomic_or(Counts[w, 2], 1)
                                    value = T.max(value, previous)
                                    location = (location + 1) & (size - 1)
                                    attempts += 1
                                if value < cap:
                                    T.atomic_or(Counts[w, 2], 1)
            for v in T.Parallel(n + 1):
                I[w, layout[Field.contact_offsets] + v] = prefix[v]
            for step in T.serial(T.ceildiv(prefix[n], threads)):
                for lane in T.Parallel(threads):
                    inc = step * threads + lane
                    if inc < prefix[n]:
                        IncPrevious[0, inc, 0, w] = 0
                        IncPrevious[0, inc, 1, w] = 0
            T.sync_threads()
            for v in T.Parallel(n):
                order_vertex(
                    I,
                    Keys,
                    Control,
                    OrderOffsets,
                    OrderRank,
                    OrderWork,
                    Cursor,
                    n,
                    cap,
                    layout,
                    w,
                    v,
                )

            T.sync_threads()
            for v in T.Parallel(n):
                dual_state_point(
                    I,
                    F,
                    Q,
                    D,
                    Factors,
                    Q32,
                    Trial,
                    Trial,
                    Trial,
                    Trial,
                    Counts,
                    Counts,
                    None,
                    layout,
                    "trial_bind",
                    0,
                    v,
                    w,
                )
                for k in T.unroll(3):
                    positions[v, k] = Trial[w, v, k]
            T.sync_threads()
            for step in T.serial(T.ceildiv(T.min(Counts[w, 1], cap), threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min(Counts[w, 1], cap):
                        slot = Rows[w, row]
                        evaluate_slot_response(
                            positions,
                            Data,
                            Response,
                            Ids,
                            State,
                            Weights,
                            Episode,
                            w,
                            slot,
                        )

    return main
