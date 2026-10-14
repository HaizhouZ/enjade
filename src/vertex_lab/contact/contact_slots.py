# ruff: noqa: E741
"""Stable self-contact slots; scalar state is updated in place."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.body_math import relative_position
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact_identity import feature_ids
from vertex_lab.common.math import dot
from vertex_lab.common.math import sym_index
from vertex_lab.common.types import ContactModel, ContactSlots


# MotoSim Outer defaults; separate from AVBD's warmstart gamma in Settings[6].
EPISODE_DECAY = 0.9
EPISODE_THRESHOLD = 0.01
EPISODE_GAP_TOLERANCE = 64 * 2**-23


@T.macro
def slot_contact(e, corner, p, w, contacts, system):
    Data, Response = contacts.data, contacts.response
    Previous, Weights = contacts.previous, contacts.weights
    force, h = system.force, system.hessian
    weight = Weights[w, corner, e]
    for k in T.unroll(3):
        force[k] += weight * Response[w, k, e]
    alpha = weight * weight * Response[w, 3, e]
    beta = weight * weight * Response[w, 4, e]
    # Refresh zeros each CSR entry; its owning vertex visits it once per sweep.
    da = alpha - 0.0
    db = beta - 0.0
    if da != 0:
        for a in T.unroll(3):
            h[a, a] += da
    if db != 0:
        for a in T.unroll(3):
            for b in T.unroll(3):
                if b >= a:
                    h[a, b] += db * Data[w, 6 + sym_index(a, b, 3), e]
    if da != 0 or db != 0:
        Previous[0, p, 0, w] = alpha
        Previous[0, p, 1, w] = beta


@T.macro
def publish_geometry(
    world,
    normal,
    ids,
    weights,
    rho,
    slot,
    born,
    first,
    model,
    slots,
    prior=None,
    markers=None,
    local_points=None,
):
    I, F, Settings = model.integers, model.scalars, model.settings
    colors, layout = model.colors, model.layout
    Ids, Weights, Data, State = slots.ids, slots.weights, slots.data, slots.state
    Mask, Degrees = slots.mask, slots.degrees
    history_packet = T.alloc_local((8,), "float32")
    if born != 0:
        for k in T.unroll(8):
            history_packet[k] = 0
        history_packet[7] = 1
    else:
        for packet in T.unroll(2):
            T.evaluate(T.call_extern("void","contact_load4",T.address_of(history_packet[4*packet]),T.address_of(State[world,slot,4*packet])))
    mu = Settings[world, 2]
    eta = Settings[world, 3]
    if Data.shape[1] > 16:
        for corner in T.unroll(4):
            if markers is None:
                Data[world, 16 + corner, slot] = 0
            else:
                Data[world, 16 + corner, slot] = markers[corner]
                for k in T.unroll(3):
                    Data[world, 20 + 3 * corner + k, slot] = local_points[corner, k]
    history = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    old = T.alloc_local((3,), "float32")
    weighted_old = T.alloc_local((3,), "float32")
    alignment = T.alloc_var("float32", init=0.0)
    ln = T.alloc_var("float32", init=0.0)
    for k in T.unroll(3):
        old[k] = history_packet[4+k]
        weighted_old[k] = 0.0
        alignment += old[k] * normal[k]
        ln += history_packet[k] * old[k]
    stiff = T.alloc_var("float32", init=Settings[world, 7])
    if born == 0 and alignment > 0.5:
        ln = T.max(ln, 0.0)
        for k in T.unroll(3):
            tangent[k] = history_packet[k] - ln * old[k]
        projection = dot(tangent, normal)
        for k in T.unroll(3):
            tangent[k] -= projection * normal[k]
        scale = T.min(1.0, mu * ln / T.max(T.sqrt(dot(tangent, tangent)), 1e-30))
        for k in T.unroll(3):
            history[k] = T.if_then_else(
                first != 0, Settings[world, 4] * Settings[world, 6], 1.0
            ) * (ln * normal[k] + tangent[k] * scale)
        stiff = T.max(
            stiff,
            history_packet[3] * T.if_then_else(first != 0, Settings[world, 6], 1.0),
        )
    else:
        for k in T.unroll(3):
            history[k] = 0.0
    for k in T.unroll(3):
        history_packet[k] = history[k]
    history_packet[3] = stiff
    depth = T.alloc_var("float32", init=rho)
    for corner in T.unroll(4):
        vertex = ids[corner]
        weight = weights[corner]
        if born != 0:
            Ids[world, corner, slot] = vertex
        Weights[world, corner, slot] = weight
        if vertex >= 0:
            T.atomic_add(Degrees[world, vertex + 1], 1)
            for k in T.unroll(3):
                if prior is None:
                    depth -= (
                        normal[k]
                        * weight
                        * F[world, layout[Field.old_q] + 3 * vertex + k]
                    )
                    weighted_old[k] += (
                        weight * F[world, layout[Field.old_q] + 3 * vertex + k]
                    )
                else:
                    depth -= normal[k] * weight * prior[corner, k]
                    weighted_old[k] += weight * prior[corner, k]
    for k in T.unroll(3):
        Data[world, k, slot] = weighted_old[k]
        history_packet[4+k] = normal[k]
    if model.response is None:
        for a in T.unroll(3):
            for b in T.unroll(3):
                if b >= a:
                    Data[world, 6 + sym_index(a, b, 3), slot] = normal[a] * normal[b]
    else:
        if I[world, Field.contact_area_enabled] != 0:
            for a in T.unroll(3):
                for b in T.unroll(3):
                    if b >= a:
                        Data[world, 6 + sym_index(a, b, 3), slot] = (
                            normal[a] * normal[b]
                        )
    Data[world, 12, slot] = mu
    Data[world, 13, slot] = eta / F[world, layout[Field.dt]]
    Data[world, 14, slot] = Settings[world, 4] * T.max(depth, 0.0)
    Data[world, 15, slot] = rho
    if model.response is None:
        if born != 0 and I[world, Field.color_count] > 1:
            for word in T.serial(T.ceildiv(colors, 32)):
                mask = T.alloc_var("uint32", init=0)
                for corner in T.unroll(4):
                    vertex = Ids[world, corner, slot]
                    if vertex >= 0:
                        pc = I[world, layout[Field.particle_colors] + vertex]
                        if pc // 32 == word:
                            mask = mask | T.uint32(1) << pc % 32
                Mask[word, slot, world] = mask

    if model.response is not None:
        Trial, Response, Inputs, Pose = model.response
        q = T.make_tensor(
            Trial.access_ptr("rw", offset=world * Trial.shape[1] * 3),
            (Trial.shape[1], 3),
            "float32",
        )
        x = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            x[k] = 0.0
        for h in T.unroll(4):
            if ids[h] >= 0:
                p = T.alloc_local((3,), "float32")
                body = T.alloc_var("int32", init=-1)
                if markers is not None:
                    body = markers[h] - 1
                if body >= 0:
                    quat = T.alloc_local((4,), "float32")
                    rotation = T.alloc_local((3, 3), "float32")
                    for k in T.unroll(4):
                        quat[k] = Pose[world, body, 3 + k]
                    quaternion_matrix(quat, rotation)
                    for k in T.unroll(3):
                        p[k] = Pose[world, body, k]
                        if local_points is not None:
                            for j in T.unroll(3):
                                p[k] += rotation[k, j] * local_points[h, j]
                else:
                    for k in T.unroll(3):
                        p[k] = q[ids[h], k]
                for k in T.unroll(3):
                    x[k] += weights[h] * p[k]
        data = T.alloc_local((16,), "float32")
        state = T.alloc_local((4,), "float32")
        for k in T.unroll(3):
            data[k] = weighted_old[k]
            data[3 + k] = normal[k]
            state[k] = history[k]
        state[3] = stiff
        for a in T.unroll(3):
            for j in T.unroll(3):
                if j >= a:
                    data[6 + sym_index(a, j, 3)] = normal[a] * normal[j]
        data[12] = mu
        data[13] = eta / F[world, layout[Field.dt]]
        data[14] = Settings[world, 4] * T.max(depth, 0.0)
        data[15] = rho
        response = T.alloc_local((5,), "float32")
        evaluate_response_values(x, data, state, history_packet[7], response)
        if I[world, Field.contact_area_enabled] != 0:
            for k in T.unroll(5):
                Response[world, k, slot] = response[k]
        else:
            packed = T.alloc_local((20,), "float32")
            for h in T.unroll(4):
                packed[h] = T.reinterpret(ids[h], "float32")
                packed[4 + h] = weights[h]
            for k in T.unroll(3):
                packed[8 + k] = response[k]
            for j in T.unroll(6):
                packed[11 + j] = T.call_extern(
                    "float32",
                    "__fmaf_rn",
                    response[4],
                    data[6 + j],
                    response[3] if j == 0 or j == 3 or j == 5 else T.float32(0),
                )
            for j in T.unroll(17, 20):
                packed[j] = 0.0
            for packet in T.unroll(5):
                for lane in T.vectorized(4):
                    Inputs[world, slot, packet * 4 + lane] = packed[packet * 4 + lane]

    for packet in T.unroll(2):
        T.evaluate(T.call_extern("void","contact_store4",T.address_of(State[world,slot,4*packet]),T.address_of(history_packet[4*packet])))


@T.macro
def publish_primitive(
    world, normal, ids, weights, rho, points, slot, born, first, model, slots
):
    I, F = model.integers, model.scalars
    markers = T.alloc_local((4,), "int32")
    prior = T.alloc_local((4, 3), "float32")
    for h in T.unroll(4):
        markers[h] = 0
        if ids[h] >= 0:
            if h == 0 or (h == 1 and slots.keys[world, 1, slot] >= I[world, I[world, Field.contact_features]+2]):
                body = I[world, I[world, Field.vertex_body] + ids[h]]
                markers[h] = body + 1
                quat = T.alloc_local((4,), "float32")
                R = T.alloc_local((3, 3), "float32")
                for k in T.unroll(4):
                    quat[k] = model.prior[world, body, 3 + k]
                quaternion_matrix(quat, R)
                for k in T.unroll(3):
                    prior[h, k] = model.prior[world, body, k]
                    for j in T.unroll(3):
                        prior[h, k] += R[k, j] * points[h, j]
            else:
                for k in T.unroll(3):
                    prior[h, k] = F[world, I[world, Field.old_q] + 3 * ids[h] + k]
    publish_geometry(
        world,
        normal,
        ids,
        weights,
        rho,
        slot,
        born,
        first,
        model,
        slots,
        prior=prior,
        markers=markers,
        local_points=points,
    )


@T.macro
def finish_slot_point(
    F,
    Q,
    Counts,
    Settings,
    Ids,
    Weights,
    Data,
    State,
    Rows,
    Previous,
    layout,
    world,
    row,
    q_world,
    position=None,
    pose=None,
):
    slot = Rows[world, row]
    if slot >= 0:
        Previous[world, row] = slot
        history_packet = T.alloc_local((8,), "float32")
        for packet in T.unroll(2):
            T.evaluate(T.call_extern("void","contact_load4",T.address_of(history_packet[4*packet]),T.address_of(State[world,slot,4*packet])))
        x = T.alloc_local((3,), "float32")
        slip = T.alloc_local((3,), "float32")
        normal = T.alloc_local((3,), "float32")
        lam = T.alloc_local((3,), "float32")
        tangent = T.alloc_local((3,), "float32")
        force = T.alloc_local((3,), "float32")
        if position is not None:
            for k in T.unroll(3):
                x[k] = position[k]
        elif pose is not None:
            positions = T.make_tensor(
                Q.access_ptr("rw", offset=q_world * Q.shape[1] * 3),
                (Q.shape[1], 3),
                "float32",
            )
            relative_position(Data, pose, positions, Ids, Weights, world, slot, x)
        else:
            for k in T.unroll(3):
                x[k] = 0.0
            for corner in T.unroll(4):
                v = Ids[world, corner, slot]
                if v >= 0:
                    for k in T.unroll(3):
                        x[k] += Weights[world, corner, slot] * Q[q_world, v, k]
        for k in T.unroll(3):
            normal[k] = history_packet[4+k]
            lam[k] = history_packet[k]
            slip[k] = x[k] - Data[world, k, slot]
        depth = Data[world, 15, slot] - dot(normal, x)
        kn = history_packet[3]
        eff = T.if_then_else(depth < 0, depth, depth - Data[world, 14, slot])
        oldn = dot(lam, normal)
        fn = T.max(0.0, oldn + kn * eff)
        ns = dot(normal, slip)
        for k in T.unroll(3):
            tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
        length = T.sqrt(dot(tangent, tangent))
        limit = Data[world, 12, slot] * fn
        if length > limit and length > 0:
            for k in T.unroll(3):
                tangent[k] *= limit / length
        for k in T.unroll(3):
            force[k] = normal[k] * fn + tangent[k]
            history_packet[k] = force[k]
            if not T.abs(force[k]) < T.infinity("float32"):
                T.atomic_or(Counts[world, 2], 2)
        # MotoSim episode lifetime, independent of AVBD warmstart gamma.
        history_packet[7] = T.if_then_else(
            depth >= -EPISODE_GAP_TOLERANCE * F[world, layout[Field.length_scale]]
            or fn > 0,
            1.0,
            history_packet[7] * EPISODE_DECAY,
        )
        if dot(force, normal) > 0:
            history_packet[3] += Settings[world, 5] * T.max(depth, 0.0)
        if not T.abs(history_packet[3]) < T.infinity("float32"):
            T.atomic_or(Counts[world, 2], 2)

        for packet in T.unroll(2):
            T.evaluate(T.call_extern("void","contact_store4",T.address_of(State[world,slot,4*packet]),T.address_of(history_packet[4*packet])))


@T.macro
def release_response(Heads, Geometry, world, entry):
    """Unique last consumer resets atomics; the next producer overwrites payload."""
    cap = Geometry.shape[1]
    keys = T.make_tensor(
        Heads.access_ptr("rw", offset=world * Heads.shape[1]),
        (2 * cap + 1,),
        "uint64",
    )
    carriers = T.make_tensor(
        Geometry.access_ptr("rw", offset=world * cap * Geometry.shape[2]),
        (cap * Geometry.shape[2] // 2,),
        "uint64",
    )
    empty = T.reinterpret(T.int64(-1), "uint64")
    keys[entry] = empty
    Heads[world, 2 * cap + entry] = -1
    carriers[entry * (Geometry.shape[2] // 2) + 4] = empty


@T.macro
def allocate_slot(
    FreeCount,
    Free,
    Rows,
    Seen,
    Control,
    History,
    Keys,
    Heads,
    source,
    Counts,
    world,
    row,
    result,
):
    result[0] = -1
    available = T.atomic_add(FreeCount[world], -1, return_prev=True)
    if available > 0:
        slot = Free[world, available - 1]
        Rows[world, row] = slot
        Seen[world, slot] = Control[world, 0]
        History[world, slot, 7] = 1.0
        for k in T.unroll(2):
            Keys[world, k, slot] = Heads[world, 2 * source + k]
        result[0] = slot
    else:
        T.atomic_or(Counts[world, 2], 1)


@T.macro
def publish_candidate_birth(Geometry, source, world, slot, first, model, slots):
    slots.data[world,3,slot] = Geometry[world,source,9]
    slots.data[world,4,slot] = Geometry[world,source,8]
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    integers = T.make_tensor(model.integers.access_ptr("rw", offset=world*model.integers.shape[1]),(model.integers.shape[1],),"int32")
    feature_ids(integers,slots.keys[world,0,slot],slots.keys[world,1,slot],ids,analytic=model.prior is not None)
    for h in T.unroll(4):
        weights[h] = Geometry[world,source,h]
    for k in T.unroll(3):
        normal[k] = Geometry[world,source,4+k]
    if model.prior is not None and slots.keys[world, 0, slot] >= integers[integers[Field.contact_features]+2]:
        points = T.alloc_local((4, 3), "float32")
        for h in T.unroll(4):
            for k in T.unroll(3):
                points[h, k] = Geometry[world,source,10+3*h+k]
        publish_primitive(
            world,
            normal,
            ids,
            weights,
            model.settings[world, 0],
            points,
            slot,
            1,
            first,
            model,
            slots,
        )
    else:
        publish_geometry(
            world,
            normal,
            ids,
            weights,
            model.settings[world, 0],
            slot,
            1,
            first,
            model,
            slots,
        )


@T.macro
def birth_slots(
    model,
    slots,
    FreeCount,
    Free,
    Counts,
    world,
    bx,
    jobs,
    tile,
    first,
    geometry,
    heads,
):
    for step in T.serial(T.ceildiv(slots.control[world, 2], jobs * tile)):
        for j in T.Parallel(tile):
            birth = (step * jobs + bx) * tile + j
            if birth < slots.control[world, 2]:
                row = slots.births[world, birth]
                source = T.alloc_var("int32", init=-2 - slots.rows[world, row])
                allocated = T.alloc_local((1,), "int32")
                allocate_slot(
                    FreeCount,
                    Free,
                    slots.rows,
                    slots.seen,
                    slots.control,
                    slots.state,
                    slots.keys,
                    heads,
                    source,
                    Counts,
                    world,
                    row,
                    allocated,
                )
                if allocated[0] >= 0:
                    publish_candidate_birth(
                        geometry, source, world, allocated[0], first, model, slots
                    )
                release_response(heads, geometry, world, source)
    if bx == 0:
        slots.control[world, 1] = T.min(Counts[world, 1], slots.keys.shape[2])
        heads[world, 4 * slots.keys.shape[2]] = 0


@variants(
    ("clear", 128, False),
    ("retire", 128, False),
    ("birth", 128, False),
    ("finish", 128, False),
    ("clear_reset", 128, False),
    ("clear", 128, True),
    ("retire", 128, True),
    ("birth", 128, True),
    ("finish", 128, True),
    ("clear_reset", 128, True),
)
def slot_stage_program(mode, tile=128, analytic=False):
    worlds, n, ni, nf, cap, size, words = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        InputKeys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Keys: T.Tensor((worlds, 2, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Free: T.Tensor((worlds, cap), "int32"),
        FreeCount: T.Tensor((worlds,), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        OrderRank: T.Tensor((worlds, cap * 4), "int32"),
        ResponseHeads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        ResponseGeometry: T.Tensor((worlds, cap, T.dynamic("response_geometry_fields")), "float32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        first: T.int32,
        reference: T.int32,
        jobs: T.int32,
    ):
        # Grouped worlds share header offsets; values remain runtime data.
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        model = ContactModel(
            I, F, Settings, words * 32, layout, BodyPrior if analytic else None
        )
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
            Mask,
            Degrees,
        )
        blocks = T.min(jobs, T.max(1, T.ceildiv(n, tile))) if mode in ("clear", "clear_reset") else jobs
        with T.Kernel(blocks,worlds,threads=tile) as (bx,world_block):
            world = world_block
            if mode in ("clear", "clear_reset"):
                w = world_block
                for step in T.serial(T.ceildiv(n,jobs*tile)):
                    for j in T.Parallel(tile):
                        v = (step*jobs+bx)*tile+j
                        if v == 0:
                            if mode == "clear_reset":
                                Counts[w, 0] = 0
                                Counts[w, 1] = 0
                                I[w, Field.candidate_count] = 0
                                I[w, Field.contact_count] = 0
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
            if mode == "retire":
                for step in T.serial(T.ceildiv(Control[world, 1], jobs * tile)):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < Control[world, 1]:
                            slot = Previous[world, row]
                            if Seen[world, slot] != Control[world, 0]:
                                rekey = Seen[world, slot] == -Control[world, 0]
                                if rekey:
                                    Seen[world,slot] = Control[world,0]
                                else:
                                    free = T.atomic_add(FreeCount[world],1,return_prev=True)
                                    if free < cap:
                                        Free[world,free] = slot
                                    else:
                                        T.atomic_or(Counts[world,2],1)
                                for h in T.unroll(4):
                                    OrderRank[world,4*slot+h] = -1
                                T.atomic_or(Control[world,3],1)
            if mode == "birth":
                birth_slots(
                    model,
                    slots,
                    FreeCount,
                    Free,
                    Counts,
                    world,
                    bx,
                    jobs,
                    tile,
                    first,
                    ResponseGeometry,
                    ResponseHeads,
                )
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
                            finish_slot_point(
                                F,
                                Q,
                                Counts,
                                Settings,
                                Ids,
                                Weights,
                                Data,
                                State,
                                Rows,
                                Previous,
                                layout,
                                world,
                                row,
                                world,
                                pose=BodyPose if analytic else None,
                            )

    return main


@T.macro
def publish_contact_inputs(Inputs, Ids, Weights, History, response, w, e):
    """Publish the assembly view at the final response's existing boundary."""
    packed = T.alloc_local((20,), "float32")
    for h in T.unroll(4):
        packed[h] = T.reinterpret(Ids[w, h, e], "float32")
        packed[4 + h] = Weights[w, h, e]
    for k in T.unroll(3):
        packed[8 + k] = response[k]
    for j in T.unroll(6):
        packed[11 + j] = T.call_extern(
            "float32",
            "__fmaf_rn",
            response[4],
            History[w,e,4+(0 if j < 3 else 1 if j < 5 else 2)]
            * History[w,e,4+(j if j < 3 else j - 2 if j < 5 else 2)],
            response[3] if j == 0 or j == 3 or j == 5 else T.float32(0),
        )
    for j in T.unroll(17, 20):
        packed[j] = 0.0
    for packet in T.unroll(5):
        for lane in T.vectorized(4):
            Inputs[w, e, packet * 4 + lane] = packed[packet * 4 + lane]


@T.macro
def evaluate_slot_response(
    Q,
    ContactData,
    ContactResponse,
    SlotIds,
    SlotState,
    SlotWeights,
    w,
    e,
    position=None,
    pose=None,
    result=None,
):
    x = T.alloc_local((3,), "float32")
    if position is not None:
        for k in T.unroll(3):
            x[k] = position[k]
    elif pose is not None:
        relative_position(ContactData, pose, Q, SlotIds, SlotWeights, w, e, x)
    else:
        for k in T.unroll(3):
            x[k] = 0.0
        for j in T.unroll(4):
            vertex = SlotIds[w, j, e]
            if vertex >= 0:
                weight = SlotWeights[w, j, e]
                for k in T.unroll(3):
                    x[k] += weight * Q[vertex, k]
    data = T.alloc_local((16,), "float32")
    state = T.alloc_local((4,), "float32")
    value = T.alloc_local((5,), "float32")
    for k in T.unroll(16):
        if k >= 3 and k < 6:
            data[k] = SlotState[w,e,k+1]
        else:
            data[k] = ContactData[w, k, e]
    for k in T.unroll(4):
        state[k] = SlotState[w, e, k]
    evaluate_response_values(x, data, state, SlotState[w, e, 7], value)
    for k in T.unroll(5):
        ContactResponse[w, k, e] = value[k]
        if result is not None:
            result[k] = value[k]


@variants((128, False), (128, True))
def slot_response_program(response_tile=128, analytic=False):
    worlds, n, ni, cap, mask_words = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "mask_words")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        ContactData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ColorMask: T.Tensor((mask_words, cap, worlds), "uint32"),
        color: T.int32,
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotState: T.Tensor((worlds, cap, 8), "float32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactCounts: T.Tensor((worlds, 3), "int32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        ContactInputs: T.Tensor((worlds, cap, 20), "float32"),
        response_blocks: T.int32,
    ):
        with T.Kernel(response_blocks, worlds, threads=128) as (bx, wp):
            live_extent = T.alloc_var("int32", init=0)
            for scan_world in T.serial(wp, wp + 1):
                if AllI[wp, Field.body_count] > 0:
                    # Use the current refresh count. SlotControl still describes
                    # the previous adjacency while this refresh is being consumed.
                    live_extent = T.max(
                        live_extent, T.min(ContactCounts[scan_world, 1], cap)
                    )
                else:
                    live_extent = T.max(live_extent, AllI[scan_world, 3])
            for iteration in T.serial(
                T.ceildiv(live_extent, response_blocks * response_tile)
            ):
                for v in T.Parallel(response_tile):
                    w = wp
                    idx = (iteration * response_blocks + bx) * response_tile + v
                    if w < worlds:
                        count = T.alloc_var("int32")
                        if AllI[wp, Field.body_count] > 0:
                            count = T.min(ContactCounts[w, 1], cap)
                        else:
                            count = AllI[w, 3]
                        if idx < count:
                            e = SlotRows[w, idx]
                            active = T.alloc_var("bool", init=True)
                            if AllI[w, Field.color_count] > 1:
                                active = (
                                    ColorMask[color // 32, e, w]
                                    & T.uint32(1) << color % 32
                                ) != 0
                            if active:
                                q = T.make_tensor(
                                    AllQ.access_ptr("rw", offset=w * 3 * n),
                                    (n, 3),
                                    "float32",
                                )
                                response = T.alloc_local((5,), "float32")
                                evaluate_slot_response(
                                    q,
                                    ContactData,
                                    ContactResponse,
                                    SlotIds,
                                    SlotState,
                                    SlotWeights,
                                    w,
                                    e,
                                    pose=BodyPose if analytic else None,
                                    result=response,
                                )
                                if AllI[w, Field.contact_area_enabled] == 0:
                                    publish_contact_inputs(
                                        ContactInputs,
                                        SlotIds,
                                        SlotWeights,
                                        SlotState,
                                        response,
                                        w,
                                        e,
                                    )

    return main


@variants((False,), (True,))
def response_birth_program(analytic=False):
    tile = 128
    worlds, n, ni, nf, cap, size, words = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        InputKeys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Keys: T.Tensor((worlds, 2, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Free: T.Tensor((worlds, cap), "int32"),
        FreeCount: T.Tensor((worlds,), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        OrderRank: T.Tensor((worlds, cap * 4), "int32"),
        ResponseHeads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        ResponseGeometry: T.Tensor((worlds, cap, T.dynamic("response_geometry_fields")), "float32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        first: T.int32,
        reference: T.int32,
        Trial: T.Tensor((worlds, n, 3), "float32"),
        Response: T.Tensor((worlds, 5, cap), "float32"),
        Inputs: T.Tensor((worlds, cap, 20), "float32"),
        jobs: T.int32,
    ):
        # Grouped worlds share header offsets; values remain runtime data.
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        model = ContactModel(
            I,
            F,
            Settings,
            words * 32,
            layout,
            BodyPrior if analytic else None,
            (Trial, Response, Inputs, BodyPose),
        )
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
            Mask,
            Degrees,
        )
        with T.Kernel(jobs, worlds, threads=128) as (bx, world):
            birth_slots(
                model,
                slots,
                FreeCount,
                Free,
                Counts,
                world,
                bx,
                jobs,
                tile,
                first,
                ResponseGeometry,
                ResponseHeads,
            )

    return main


@T.macro
def evaluate_response_values(x, data, state, episode, result):
    slip = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    lam = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    fc = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        slip[k] = x[k] - data[k] - 0.0
        normal[k] = data[3 + k]
        lam[k] = state[k]
    depth = data[15] - dot(normal, x)
    kn = state[3]
    mu = data[12]
    eta = data[13]
    eff = T.if_then_else(depth < 0, depth, depth - data[14])
    oldn = dot(lam, normal)
    fn = T.max(0.0, oldn + kn * eff)
    ns = dot(normal, slip)
    for k in T.unroll(3):
        tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
    length = T.sqrt(dot(tangent, tangent))
    limit = mu * fn
    if length > limit and length > 0:
        for k in T.unroll(3):
            tangent[k] *= limit / length
    for k in T.unroll(3):
        fc[k] = normal[k] * fn + tangent[k]
    active = dot(fc, normal) > 0
    # Complete normal primal/Schur block: gamma*k in
    # both projection branches. Zero force is not a
    # reason to discard a live row's normal curvature.
    alpha = T.alloc_var("float32")
    beta = T.alloc_var("float32")
    alpha = T.if_then_else(active and mu > 0, episode * kn, 0.0)
    beta = episode * (
        T.if_then_else(active and mu > 0, 0.0, kn)
        + T.if_then_else(active and ns < 0, eta, 0.0)
    )
    result[3] = alpha
    result[4] = beta
    for k in T.unroll(3):
        if active and ns < 0:
            fc[k] += -eta * ns * normal[k]
        result[k] = episode * fc[k]
