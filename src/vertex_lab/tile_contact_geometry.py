# ruff: noqa: E741
"""Direct TileLang kernels for contact geometry."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_runtime import pair_geometry
from .tile_search_cache import separating_gap
from .tile_dat_geometry import reference_geometry
from .tile_contact_slots import publish_geometry, slot_hash


@T.macro
def emit_prediction_pair(
    kind,
    left,
    right,
    I,
    F,
    Q,
    Rest,
    Count,
    Keys,
    Settings,
    predict,
    cap,
    world,
    DATGeometry,
    rest_checked=False,
):
    ids = T.alloc_local((4,), "int32")
    x = T.alloc_local((4, 3), "float32")
    xr = T.alloc_local((4, 3), "float32")
    lo = T.alloc_local((4, 3), "float32")
    hi = T.alloc_local((4, 3), "float32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
    else:
        ids[0] = I[I[Field.edge_indices] + left * 4 + 2]
        ids[1] = I[I[Field.edge_indices] + left * 4 + 3]
        ids[2] = I[I[Field.edge_indices] + right * 4 + 2]
        ids[3] = I[I[Field.edge_indices] + right * 4 + 3]
    valid = T.alloc_var("int32", init=1)
    if kind == 0:
        for h in T.unroll(1, 4):
            if ids[0] == ids[h]:
                valid = 0
    else:
        if left == right:
            valid = 0
        for a in T.unroll(2):
            for b in T.unroll(2):
                if ids[a] == ids[b + 2]:
                    valid = 0
    for h in T.unroll(4):
        for k in T.unroll(3):
            x[h, k] = Q[ids[h], k]
            xr[h, k] = Rest[ids[h], k]
            future = T.if_then_else(
                predict != 0, F[I[Field.inertia] + ids[h] * 3 + k], x[h, k]
            )
            lo[h, k] = T.min(x[h, k], future)
            hi[h, k] = T.max(x[h, k], future)
    for k in T.unroll(3):
        if kind == 0:
            if (
                lo[0, k] > T.max(hi[1, k], T.max(hi[2, k], hi[3, k])) + Settings[1]
                or hi[0, k] < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - Settings[1]
            ):
                valid = 0
        elif (
            T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + Settings[1]
            or T.max(hi[0, k], hi[1, k]) < T.min(lo[2, k], lo[3, k]) - Settings[1]
        ):
            valid = 0
    if valid != 0:
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        if not rest_checked and Settings[8] > 0:
            pair_geometry(kind, xr, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < Settings[8]:
                valid = 0
        if valid != 0:
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < Settings[1] or predict != 0:
                row = T.alloc_var(
                    "int32", init=T.atomic_add(Count[0], 1, return_prev=True)
                )
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in T.unroll(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                    prepared = T.alloc_local((10,), "float32")
                    reference_geometry(row, I, F, prepared)
                    for component in T.unroll(10):
                        DATGeometry[world, row, component] = prepared[component]
                else:
                    T.atomic_or(Count[2], 1)
                if distance[0] > 1e-12 and (kind == 0 or left < right):
                    contact = T.alloc_var(
                        "int32", init=T.atomic_add(Count[1], 1, return_prev=True)
                    )
                    if contact < cap:
                        Keys[contact, 0] = kind
                        Keys[contact, 1] = left
                        Keys[contact, 2] = right
                        for h in T.unroll(4):
                            I[I[Field.contact_ids] + contact * 4 + h] = ids[
                                (h + 1) % 4 if kind == 0 else h
                            ]
                            F[I[Field.contact_weights] + contact * 4 + h] = weights[
                                (h + 1) % 4 if kind == 0 else h
                            ]
                        for k in T.unroll(3):
                            F[I[Field.contact_normals] + contact * 3 + k] = normal[k]
                            F[I[Field.contact_slip_offset] + contact * 3 + k] = 0.0
                        F[I[Field.contact_params] + contact * 7 + 5] = Settings[0]
                    else:
                        T.atomic_or(Count[2], 1)


@jit
def make_prediction_geometry(cache_cap, cap, kind, n, nf, ni, tile, worlds):
    jobs = T.ceildiv(n, tile) if kind < 0 else min(T.ceildiv(cap, tile), 4)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        DATGeometry: T.Tensor((worlds, cap, 10), "float32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * cap * 3), (cap, 3), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            total = T.alloc_var("int32", init=T.min(Control[world, 1], cache_cap))
            if kind >= 0:
                total = Sizes[world, kind]
            for step in T.serial(T.ceildiv(total, jobs * tile)):
                for j in T.Parallel(tile):
                    slot = (step * jobs + bx) * tile + j
                    if slot < total:
                        bank = Control[world, 3] % 2
                        if kind < 0:
                            row = slot
                            which = Cache[world, bank, row, 0]
                            left = Cache[world, bank, row, 1]
                            right = Cache[world, bank, row, 2]
                            ids = T.alloc_local((4,), "int32")
                            axis = T.alloc_local((3,), "float32")
                            gap = T.alloc_local((1,), "float32")
                            scale = T.alloc_local((1,), "float32")
                            for k in T.unroll(3):
                                axis[k] = T.if_then_else(
                                    T.abs(Axes[world, bank, row, k])
                                    < T.infinity("float32"),
                                    Axes[world, bank, row, k],
                                    0.0,
                                )
                            if which == 0:
                                ids[0] = left
                                for h in T.unroll(3):
                                    ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
                                separating_gap(0, ids, Q, axis, gap, scale)
                            else:
                                for h in T.unroll(2):
                                    ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
                                    ids[h + 2] = I[
                                        I[Field.edge_indices] + right * 4 + h + 2
                                    ]
                                separating_gap(1, ids, Q, axis, gap, scale)
                            length = T.sqrt(
                                axis[0] * axis[0]
                                + axis[1] * axis[1]
                                + axis[2] * axis[2]
                            )
                            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
                            if predict != 0 or not gap[0] > Settings[
                                1
                            ] * length + 1e-06 * scale[0] * T.max(1.0, one_norm):
                                index = T.atomic_add(
                                    Sizes[world, which], 1, return_prev=True
                                )
                                Queue[
                                    world,
                                    T.if_then_else(
                                        which == 0, index, cache_cap - 1 - index
                                    ),
                                ] = row
                        else:
                            source = slot if kind == 0 else cache_cap - 1 - slot
                            emit_prediction_pair(
                                kind,
                                Queue[world, source, 0],
                                Queue[world, source, 1],
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                                world,
                                DATGeometry,
                                rest_checked=True,
                            )

    return main


@T.macro
def emit_slot_pair(
    kind,
    left,
    right,
    I,
    F,
    Q,
    Rest,
    Count,
    Keys,
    Settings,
    predict,
    cap,
    world,
    AI,
    AF,
    AS,
    first,
    SlotKeys,
    SlotIds,
    SlotWeights,
    SlotData,
    SlotState,
    SlotSeen,
    SlotControl,
    SlotRows,
    SlotBirths,
    SlotTable,
    SlotMask,
    SlotDegrees,
    DATGeometry,
    colors,
    hash_size,
    layout,
    rest_checked=False,
):
    ids = T.alloc_local((4,), "int32")
    x = T.alloc_local((4, 3), "float32")
    xr = T.alloc_local((4, 3), "float32")
    lo = T.alloc_local((4, 3), "float32")
    hi = T.alloc_local((4, 3), "float32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
    else:
        ids[0] = I[I[Field.edge_indices] + left * 4 + 2]
        ids[1] = I[I[Field.edge_indices] + left * 4 + 3]
        ids[2] = I[I[Field.edge_indices] + right * 4 + 2]
        ids[3] = I[I[Field.edge_indices] + right * 4 + 3]
    valid = T.alloc_var("int32", init=1)
    if kind == 0:
        for h in T.unroll(1, 4):
            if ids[0] == ids[h]:
                valid = 0
    else:
        if left == right:
            valid = 0
        for a in T.unroll(2):
            for b in T.unroll(2):
                if ids[a] == ids[b + 2]:
                    valid = 0
    for h in T.unroll(4):
        for k in T.unroll(3):
            x[h, k] = Q[ids[h], k]
            xr[h, k] = Rest[ids[h], k]
            future = T.if_then_else(
                predict != 0, F[I[Field.inertia] + ids[h] * 3 + k], x[h, k]
            )
            lo[h, k] = T.min(x[h, k], future)
            hi[h, k] = T.max(x[h, k], future)
    for k in T.unroll(3):
        if kind == 0:
            if (
                lo[0, k] > T.max(hi[1, k], T.max(hi[2, k], hi[3, k])) + Settings[1]
                or hi[0, k] < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - Settings[1]
            ):
                valid = 0
        elif (
            T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + Settings[1]
            or T.max(hi[0, k], hi[1, k]) < T.min(lo[2, k], lo[3, k]) - Settings[1]
        ):
            valid = 0
    if valid != 0:
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        if not rest_checked and Settings[8] > 0:
            pair_geometry(kind, xr, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < Settings[8]:
                valid = 0
        if valid != 0:
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < Settings[1] or predict != 0:
                row = T.alloc_var(
                    "int32", init=T.atomic_add(Count[0], 1, return_prev=True)
                )
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in T.unroll(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                    prepared = T.alloc_local((10,), "float32")
                    reference_geometry(row, I, F, prepared)
                    for component in T.unroll(10):
                        DATGeometry[world, row, component] = prepared[component]
                else:
                    T.atomic_or(Count[2], 1)
                if distance[0] > 1e-12 and (kind == 0 or left < right):
                    contact = T.alloc_var(
                        "int32", init=T.atomic_add(Count[1], 1, return_prev=True)
                    )
                    if contact < cap:
                        location = T.alloc_var(
                            "int32", init=slot_hash(kind, left, right, hash_size)
                        )
                        slot = T.alloc_var("int32", init=-1)
                        searching = T.alloc_var("int32", init=1)
                        attempts = T.alloc_var("int32", init=0)
                        while searching != 0 and attempts < hash_size:
                            found = SlotTable[world, location]
                            if found >= cap:
                                searching = 0
                            elif (
                                SlotKeys[world, 0, found] == kind
                                and SlotKeys[world, 1, found] == left
                                and (SlotKeys[world, 2, found] == right)
                            ):
                                slot = found
                                searching = 0
                            location = location + 1 & hash_size - 1
                            attempts += 1
                        SlotRows[world, contact] = slot
                        if slot >= 0:
                            SlotSeen[world, slot] = SlotControl[world, 0]
                            out_ids = T.alloc_local((4,), "int32")
                            out_weights = T.alloc_local((4,), "float32")
                            for h in T.unroll(4):
                                out_ids[h] = ids[(h + 1) % 4 if kind == 0 else h]
                                out_weights[h] = weights[
                                    (h + 1) % 4 if kind == 0 else h
                                ]
                            publish_geometry(
                                world,
                                normal,
                                out_ids,
                                out_weights,
                                Settings[0],
                                slot,
                                0,
                                first,
                                AI,
                                AF,
                                AS,
                                SlotKeys,
                                SlotIds,
                                SlotWeights,
                                SlotData,
                                SlotState,
                                SlotMask,
                                SlotDegrees,
                                colors,
                                layout,
                            )
                        else:
                            birth = T.atomic_add(
                                SlotControl[world, 2], 1, return_prev=True
                            )
                            SlotBirths[world, birth] = contact
                            T.atomic_or(SlotControl[world, 3], 1)
                            Keys[contact, 0] = kind
                            Keys[contact, 1] = left
                            Keys[contact, 2] = right
                            for h in T.unroll(4):
                                I[I[Field.contact_ids] + contact * 4 + h] = ids[
                                    (h + 1) % 4 if kind == 0 else h
                                ]
                                F[I[Field.contact_weights] + contact * 4 + h] = weights[
                                    (h + 1) % 4 if kind == 0 else h
                                ]
                            for k in T.unroll(3):
                                F[I[Field.contact_normals] + contact * 3 + k] = normal[
                                    k
                                ]
                                F[I[Field.contact_slip_offset] + contact * 3 + k] = 0.0
                            F[I[Field.contact_params] + contact * 7 + 5] = Settings[0]
                    else:
                        T.atomic_or(Count[2], 1)


@jit
def make_slot_geometry(cache_cap, cap, colors, kind, layout, n, nf, ni, tile, worlds):
    hash_size = 1 << (2 * cap - 1).bit_length()
    jobs = T.ceildiv(n, tile) if kind < 0 else min(T.ceildiv(cap, tile), 4)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        SlotKeys: T.Tensor((worlds, 3, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotData: T.Tensor((worlds, 16, cap), "float32"),
        SlotState: T.Tensor((worlds, 4, cap), "float32"),
        SlotSeen: T.Tensor((worlds, cap), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotBirths: T.Tensor((worlds, cap), "int32"),
        SlotTable: T.Tensor((worlds, hash_size), "int32"),
        SlotMask: T.Tensor(((colors + 31) // 32, cap, worlds), "uint32"),
        SlotDegrees: T.Tensor((worlds, n + 1), "int32"),
        first: T.int32,
        DATGeometry: T.Tensor((worlds, cap, 10), "float32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            AI = T.make_tensor(AllI.access_ptr("rw"), (worlds, ni), "int32")
            AF = T.make_tensor(AllF.access_ptr("rw"), (worlds, nf), "float32")
            AS = T.make_tensor(AllSettings.access_ptr("r"), (worlds, 14), "float32")
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * cap * 3), (cap, 3), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            total = T.alloc_var("int32", init=T.min(Control[world, 1], cache_cap))
            if kind >= 0:
                total = Sizes[world, kind]
            for step in T.serial(T.ceildiv(total, jobs * tile)):
                for j in T.Parallel(tile):
                    slot = (step * jobs + bx) * tile + j
                    if slot < total:
                        bank = Control[world, 3] % 2
                        if kind < 0:
                            row = slot
                            which = Cache[world, bank, row, 0]
                            left = Cache[world, bank, row, 1]
                            right = Cache[world, bank, row, 2]
                            ids = T.alloc_local((4,), "int32")
                            axis = T.alloc_local((3,), "float32")
                            gap = T.alloc_local((1,), "float32")
                            scale = T.alloc_local((1,), "float32")
                            for k in T.unroll(3):
                                axis[k] = T.if_then_else(
                                    T.abs(Axes[world, bank, row, k])
                                    < T.infinity("float32"),
                                    Axes[world, bank, row, k],
                                    0.0,
                                )
                            if which == 0:
                                ids[0] = left
                                for h in T.unroll(3):
                                    ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
                                separating_gap(0, ids, Q, axis, gap, scale)
                            else:
                                for h in T.unroll(2):
                                    ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
                                    ids[h + 2] = I[
                                        I[Field.edge_indices] + right * 4 + h + 2
                                    ]
                                separating_gap(1, ids, Q, axis, gap, scale)
                            length = T.sqrt(
                                axis[0] * axis[0]
                                + axis[1] * axis[1]
                                + axis[2] * axis[2]
                            )
                            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
                            if predict != 0 or not gap[0] > Settings[
                                1
                            ] * length + 1e-06 * scale[0] * T.max(1.0, one_norm):
                                index = T.atomic_add(
                                    Sizes[world, which], 1, return_prev=True
                                )
                                Queue[
                                    world,
                                    T.if_then_else(
                                        which == 0, index, cache_cap - 1 - index
                                    ),
                                ] = row
                        else:
                            source = slot if kind == 0 else cache_cap - 1 - slot
                            emit_slot_pair(
                                kind,
                                Queue[world, source, 0],
                                Queue[world, source, 1],
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                                world,
                                AI,
                                AF,
                                AS,
                                first,
                                SlotKeys,
                                SlotIds,
                                SlotWeights,
                                SlotData,
                                SlotState,
                                SlotSeen,
                                SlotControl,
                                SlotRows,
                                SlotBirths,
                                SlotTable,
                                SlotMask,
                                SlotDegrees,
                                DATGeometry,
                                colors,
                                hash_size,
                                layout,
                                rest_checked=True,
                            )

    return main
