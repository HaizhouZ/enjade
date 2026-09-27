"""Stable self-contact slots; scalar state is updated in place."""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import dot
from .precompute_math import sym_index


@T.macro
def slot_hash(kind, left, right, size):
    return T.int32(
        (
            T.uint32(kind) * T.uint32(73856093)
            ^ T.uint32(left) * T.uint32(19349663)
            ^ T.uint32(right) * T.uint32(83492791)
        )
        & T.uint32(size - 1)
    )


@T.macro
def slot_contact(
    e, corner, p, wp, w, F, layout, Data, Response, Previous, force, h, Weights
):
    weight = Weights[w, corner, e]
    for k in T.unroll(3):
        force[k] += weight * Response[w, k, e]
    alpha = weight * weight * Response[w, 3, e]
    beta = weight * weight * Response[w, 4, e]
    da = alpha - Previous[wp, p, 0, w]
    db = beta - Previous[wp, p, 1, w]
    if da != 0:
        for a in T.unroll(3):
            h[a, a] += da
    if db != 0:
        for a in T.unroll(3):
            for b in T.unroll(3):
                if b >= a:
                    h[a, b] += db * Data[w, 6 + sym_index(a, b, 3), e]
    if da != 0 or db != 0:
        Previous[wp, p, 0, w] = alpha
        Previous[wp, p, 1, w] = beta


@T.macro
def publish_geometry(
    world,
    normal,
    ids,
    weights,
    rho,
    slot,
    new,
    first,
    I,
    F,
    Settings,
    Keys,
    Ids,
    Weights,
    Data,
    State,
    Mask,
    Degrees,
    colors,
    layout,
):
    tangent = T.alloc_local((3,), "float32")
    old = T.alloc_local((3,), "float32")
    weighted_old = T.alloc_local((3,), "float32")
    alignment = T.alloc_var("float32", init=0.0)
    ln = T.alloc_var("float32", init=0.0)
    for k in T.unroll(3):
        old[k] = Data[world, 3 + k, slot]
        weighted_old[k] = 0.0
        alignment += old[k] * normal[k]
        ln += State[world, k, slot] * old[k]
    stiff = T.alloc_var("float32", init=Settings[world, 7])
    if new == 0 and alignment > 0.5:
        ln = T.max(ln, 0.0)
        for k in T.unroll(3):
            tangent[k] = State[world, k, slot] - ln * old[k]
        projection = dot(tangent, normal)
        for k in T.unroll(3):
            tangent[k] -= projection * normal[k]
        scale = T.min(
            1.0, Settings[world, 2] * ln / T.max(T.sqrt(dot(tangent, tangent)), 1e-30)
        )
        for k in T.unroll(3):
            State[world, k, slot] = T.if_then_else(
                first != 0, Settings[world, 4] * Settings[world, 6], 1.0
            ) * (ln * normal[k] + tangent[k] * scale)
        stiff = T.max(
            stiff,
            State[world, 3, slot] * T.if_then_else(first != 0, Settings[world, 6], 1.0),
        )
    else:
        for k in T.unroll(3):
            State[world, k, slot] = 0.0
    State[world, 3, slot] = stiff
    depth = T.alloc_var("float32", init=rho)
    for corner in T.unroll(4):
        vertex = ids[corner]
        weight = weights[corner]
        if new != 0:
            Ids[world, corner, slot] = vertex
        Weights[world, corner, slot] = weight
        if vertex >= 0:
            T.atomic_add(Degrees[world, vertex + 1], 1)
            for k in T.unroll(3):
                depth -= (
                    normal[k] * weight * F[world, layout[Field.old_q] + 3 * vertex + k]
                )
                weighted_old[k] += (
                    weight * F[world, layout[Field.old_q] + 3 * vertex + k]
                )
    for k in T.unroll(3):
        Data[world, k, slot] = weighted_old[k]
        Data[world, 3 + k, slot] = normal[k]
    for a in T.unroll(3):
        for b in T.unroll(3):
            if b >= a:
                Data[world, 6 + sym_index(a, b, 3), slot] = normal[a] * normal[b]
    Data[world, 12, slot] = Settings[world, 2]
    Data[world, 13, slot] = Settings[world, 3] / F[world, layout[Field.dt]]
    Data[world, 14, slot] = Settings[world, 4] * T.max(depth, 0.0)
    Data[world, 15, slot] = rho
    if new != 0:
        for word in T.unroll(T.ceildiv(colors, 32)):
            mask = T.alloc_var("uint32", init=0)
            for corner in T.unroll(4):
                vertex = Ids[world, corner, slot]
                if vertex >= 0:
                    pc = I[world, layout[Field.particle_colors] + vertex]
                    if pc // 32 == word:
                        mask = mask | (T.uint32(1) << (pc % 32))
            Mask[word, slot, world] = mask


@T.macro
def publish_slot(
    world,
    row,
    slot,
    new,
    first,
    I,
    F,
    Settings,
    Keys,
    Ids,
    Weights,
    Data,
    State,
    Mask,
    Degrees,
    colors,
    layout,
):
    normal = T.alloc_local((3,), "float32")
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    for k in T.unroll(3):
        normal[k] = F[world, layout[Field.contact_normals] + 3 * row + k]
    for h in T.unroll(4):
        ids[h] = I[world, layout[Field.contact_ids] + 4 * row + h]
        weights[h] = F[world, layout[Field.contact_weights] + 4 * row + h]
    publish_geometry(
        world,
        normal,
        ids,
        weights,
        F[world, layout[Field.contact_params] + 7 * row + 5],
        slot,
        new,
        first,
        I,
        F,
        Settings,
        Keys,
        Ids,
        Weights,
        Data,
        State,
        Mask,
        Degrees,
        colors,
        layout,
    )


@jit
def make_slot_stage(worlds, n, ni, nf, cap, colors, layout, mode, tile=128):
    size = 1 << (2 * cap - 1).bit_length()
    jobs = max(1, T.ceildiv(n, tile))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        InputKeys: T.Tensor((worlds, cap, 3), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Keys: T.Tensor((worlds, 3, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, 16, cap), "float32"),
        State: T.Tensor((worlds, 4, cap), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Free: T.Tensor((worlds, cap), "int32"),
        FreeCount: T.Tensor((worlds,), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Table: T.Tensor((worlds, size), "int32"),
        Mask: T.Tensor((T.ceildiv(colors, 32), cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        first: T.int32,
        reference: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(n * worlds, tile) if mode == "clear" else jobs,
            1 if mode == "clear" else worlds,
        ) as (bx, world_block):
            world = world_block
            if mode == "clear":
                for j in T.Parallel(tile):
                    task = bx * tile + j
                    w = task % worlds
                    v = task // worlds
                    if v == 0:
                        if Control[w, 0] < 2147483647:
                            Control[w, 0] += 1
                        else:
                            T.atomic_or(Counts[w, 2], 2)
                        Control[w, 2] = 0
                        Control[w, 3] = 0
                        I[w, Field.dat_vertex_count] = 0
                        Degrees[w, n] = 0
                    if v < n:
                        Degrees[w, v] = 0
                        Cursor[w, v] = 0
                        I[w, layout[Field.dat_mask] + v] = 0
                        for k in T.unroll(6):
                            H[0, v, k, w] = 0.0
            if mode == "match":
                for step in T.serial(
                    T.ceildiv(T.min(Counts[world, 1], cap), jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Counts[world, 1], cap):
                            location = T.alloc_var(
                                "int32",
                                init=slot_hash(
                                    InputKeys[world, row, 0],
                                    InputKeys[world, row, 1],
                                    InputKeys[world, row, 2],
                                    size,
                                ),
                            )
                            slot = T.alloc_var("int32", init=-1)
                            searching = T.alloc_var("int32", init=1)
                            attempts = T.alloc_var("int32", init=0)
                            while searching != 0 and attempts < size:
                                found = Table[world, location]
                                if found >= cap:
                                    searching = 0
                                else:
                                    if (
                                        Keys[world, 0, found]
                                        == InputKeys[world, row, 0]
                                        and Keys[world, 1, found]
                                        == InputKeys[world, row, 1]
                                        and Keys[world, 2, found]
                                        == InputKeys[world, row, 2]
                                    ):
                                        slot = found
                                        searching = 0
                                location = (location + 1) & (size - 1)
                                attempts += 1
                            Rows[world, row] = slot
                            if slot >= 0:
                                Seen[world, slot] = Control[world, 0]
                                publish_slot(
                                    world,
                                    row,
                                    slot,
                                    0,
                                    first,
                                    I,
                                    F,
                                    Settings,
                                    Keys,
                                    Ids,
                                    Weights,
                                    Data,
                                    State,
                                    Mask,
                                    Degrees,
                                    colors,
                                    layout,
                                )
                            else:
                                birth = T.atomic_add(
                                    Control[world, 2], 1, return_prev=True
                                )
                                Births[world, birth] = row
                                T.atomic_or(Control[world, 3], 1)
            if mode == "retire":
                for step in T.serial(T.ceildiv(Control[world, 1], jobs * tile)):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < Control[world, 1]:
                            slot = Previous[world, row]
                            if Seen[world, slot] != Control[world, 0]:
                                free = T.atomic_add(
                                    FreeCount[world], 1, return_prev=True
                                )
                                if free < cap:
                                    Free[world, free] = slot
                                else:
                                    T.atomic_or(Counts[world, 2], 1)
                                T.atomic_or(Control[world, 3], 1)
            if mode == "birth":
                for step in T.serial(T.ceildiv(Control[world, 2], jobs * tile)):
                    for j in T.Parallel(tile):
                        birth = (step * jobs + bx) * tile + j
                        if birth < Control[world, 2]:
                            row = Births[world, birth]
                            available = T.atomic_add(
                                FreeCount[world], -1, return_prev=True
                            )
                            if available > 0:
                                slot = Free[world, available - 1]
                                Rows[world, row] = slot
                                Seen[world, slot] = Control[world, 0]
                                for k in T.unroll(3):
                                    Keys[world, k, slot] = InputKeys[world, row, k]
                                publish_slot(
                                    world,
                                    row,
                                    slot,
                                    1,
                                    first,
                                    I,
                                    F,
                                    Settings,
                                    Keys,
                                    Ids,
                                    Weights,
                                    Data,
                                    State,
                                    Mask,
                                    Degrees,
                                    colors,
                                    layout,
                                )
                            else:
                                T.atomic_or(Counts[world, 2], 1)
            if mode == "hash_clear":
                if Control[world, 3] != 0:
                    for step in T.serial(T.ceildiv(size, jobs * tile)):
                        for j in T.Parallel(tile):
                            index = (step * jobs + bx) * tile + j
                            if index < size:
                                Table[world, index] = cap
            if mode == "scatter":
                for step in T.serial(
                    T.ceildiv(
                        T.max(
                            T.min(Counts[world, 0], cap), T.min(Counts[world, 1], cap)
                        ),
                        jobs * tile,
                    )
                ):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Counts[world, 0], cap):
                            for h in T.unroll(4):
                                vertex = I[
                                    world,
                                    layout[Field.dat_candidates] + 5 * row + h + 1,
                                ]
                                was_set = T.atomic_max(
                                    I[world, layout[Field.dat_mask] + vertex],
                                    1,
                                    return_prev=True,
                                )
                                if was_set == 0:
                                    item = T.atomic_add(
                                        I[world, Field.dat_vertex_count],
                                        1,
                                        return_prev=True,
                                    )
                                    I[world, layout[Field.dat_vertices] + item] = vertex
                        if row < T.min(Counts[world, 1], cap):
                            slot = Rows[world, row]
                            if slot >= 0:
                                for h in T.unroll(4):
                                    vertex = Ids[world, h, slot]
                                    if vertex >= 0:
                                        target = T.atomic_add(
                                            Cursor[world, vertex], 1, return_prev=True
                                        )
                                        inc = (
                                            I[
                                                world,
                                                layout[Field.contact_offsets] + vertex,
                                            ]
                                            + target
                                        )
                                        I[world, layout[Field.contact_inc] + inc] = (
                                            4 * slot + h
                                        )
                                        IncPrevious[0, inc, 0, world] = 0.0
                                        IncPrevious[0, inc, 1, world] = 0.0
                                if Control[world, 3] != 0:
                                    value = T.alloc_var("int32", init=slot)
                                    location = T.alloc_var(
                                        "int32",
                                        init=slot_hash(
                                            Keys[world, 0, slot],
                                            Keys[world, 1, slot],
                                            Keys[world, 2, slot],
                                            size,
                                        ),
                                    )
                                    attempts = T.alloc_var("int32", init=0)
                                    while value < cap and attempts < size:
                                        previous = T.atomic_min(
                                            Table[world, location],
                                            value,
                                            return_prev=True,
                                        )
                                        value = T.max(value, previous)
                                        location = (location + 1) & (size - 1)
                                        attempts += 1
                                    if value < cap:
                                        T.atomic_or(Counts[world, 2], 1)
            if mode == "finish":
                if reference != 0:
                    for j in T.Parallel(tile):
                        v = bx * tile + j
                        if v < n:
                            Factors[world, v] = 1.0
                            for k in T.unroll(3):
                                F[world, layout[Field.reference] + 3 * v + k] = Q[
                                    world, v, k
                                ]
                                D[world, v, k] = 0.0
                if bx == 0:
                    Control[world, 1] = T.min(Counts[world, 1], cap)
                for step in T.serial(
                    T.ceildiv(T.min(Counts[world, 1], cap), jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Counts[world, 1], cap):
                            slot = Rows[world, row]
                            if slot >= 0:
                                Previous[world, row] = slot
                                x = T.alloc_local((3,), "float32")
                                slip = T.alloc_local((3,), "float32")
                                normal = T.alloc_local((3,), "float32")
                                lam = T.alloc_local((3,), "float32")
                                tangent = T.alloc_local((3,), "float32")
                                force = T.alloc_local((3,), "float32")
                                for k in T.unroll(3):
                                    x[k] = 0.0
                                for corner in T.unroll(4):
                                    v = Ids[world, corner, slot]
                                    if v >= 0:
                                        for k in T.unroll(3):
                                            x[k] += (
                                                Weights[world, corner, slot]
                                                * Q[world, v, k]
                                            )
                                for k in T.unroll(3):
                                    normal[k] = Data[world, 3 + k, slot]
                                    lam[k] = State[world, k, slot]
                                    slip[k] = x[k] - Data[world, k, slot]
                                depth = Data[world, 15, slot] - dot(normal, x)
                                kn = State[world, 3, slot]
                                eff = T.if_then_else(
                                    depth < 0, depth, depth - Data[world, 14, slot]
                                )
                                oldn = dot(lam, normal)
                                fn = T.max(0.0, oldn + kn * eff)
                                ns = dot(normal, slip)
                                for k in T.unroll(3):
                                    tangent[k] = (
                                        lam[k]
                                        - normal[k] * oldn
                                        - kn * (slip[k] - normal[k] * ns)
                                    )
                                length = T.sqrt(dot(tangent, tangent))
                                limit = Data[world, 12, slot] * fn
                                if length > limit and length > 0:
                                    for k in T.unroll(3):
                                        tangent[k] *= limit / length
                                for k in T.unroll(3):
                                    force[k] = normal[k] * fn + tangent[k]
                                    State[world, k, slot] = force[k]
                                    if not T.abs(force[k]) < T.infinity("float32"):
                                        T.atomic_or(Counts[world, 2], 2)
                                if dot(force, normal) > 0:
                                    State[world, 3, slot] += Settings[world, 5] * T.max(
                                        depth, 0.0
                                    )
                                if not T.abs(State[world, 3, slot]) < T.infinity(
                                    "float32"
                                ):
                                    T.atomic_or(Counts[world, 2], 2)

    return main
