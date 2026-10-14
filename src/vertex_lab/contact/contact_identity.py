# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Unified physical feature identity, uniqueness and response publication."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.solver.integration import pair_geometry
from vertex_lab.common.types import GeometryState, ContactSlots, ContactModel


@T.macro
def key_hash(a, b, size):
    value = T.alloc_var(
        "uint32",
        init=T.uint32(a) * T.uint32(73856093) ^ T.uint32(b) * T.uint32(19349663),
    )
    value = value ^ (value >> 16)
    value *= T.uint32(2246822507)
    value = value ^ (value >> 13)
    return T.int32(value % T.uint32(size))


@T.macro
def mesh_feature(I, face, ids, weights, start, count):
    meta = I[Field.contact_features]
    active = T.alloc_var("int32", init=0)
    vertex = T.alloc_var("int32", init=-1)
    missing = T.alloc_var("int32", init=0)
    for h in T.unroll(count):
        if weights[start + h] != 0:
            active += 1
            vertex = ids[start + h]
        else:
            missing = h
    feature = T.alloc_var("int32", init=vertex)
    if active == 2:
        if count == 3:
            feature = I[meta + 3 + 3 * face + missing]
        else:
            feature = I[meta] + face
    elif active == 3:
        feature = I[meta + 1] + face
    return feature


@T.macro
def classify(I, kind, left, right, ids, weights, key):
    meta = I[Field.contact_features]
    if kind == 0:
        key[0] = ids[0]
        key[1] = mesh_feature(I, right, ids, weights, 1, 3)
    elif kind == 1:
        key[0] = mesh_feature(I, left, ids, weights, 0, 2)
        key[1] = mesh_feature(I, right, ids, weights, 2, 2)
    else:
        key[0] = I[meta + 2] + left
        if right >= 0:
            key[1] = I[meta + 2] + right
        elif -1 - right < I[meta + 2] - I[meta + 1]:
            key[1] = mesh_feature(I, -1 - right, ids, weights, 1, 3)
        else:
            key[1] = ids[1]
    # Mesh: point precedes edge/face; equal-kind pairs use feature order.
    # Shape-mesh always keeps the shape first; shape-shape uses feature order.
    if (kind < 2 or key[1] >= I[meta + 2]) and key[0] > key[1]:
        saved = T.alloc_var("int32", init=key[0])
        key[0], key[1] = key[1], saved


@T.macro
def feature_ids(I, a, b, ids, analytic=False):
    meta = I[Field.contact_features]
    edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
    for h in T.unroll(4):
        ids[h] = -1
    if analytic and a >= shape:
        ids[0] = I[I[I[Field.shape_geometry] + S.proxies] + a - shape]
        if b >= shape:
            ids[1] = I[I[I[Field.shape_geometry] + S.proxies] + b - shape]
    elif a < edge:
        ids[0] = a
    else:
        u = I[I[Field.surface_edge_indices] + 4 * (a - edge) + 2]
        v = I[I[Field.surface_edge_indices] + 4 * (a - edge) + 3]
        ids[0], ids[1] = T.min(u, v), T.max(u, v)
    offset = T.if_then_else(a >= edge and a < face, 2, 1)
    if b < edge:
        ids[offset] = b
    elif b < face:
        u = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 2]
        v = I[I[Field.surface_edge_indices] + 4 * (b - edge) + 3]
        ids[offset], ids[offset + 1] = T.min(u, v), T.max(u, v)
    elif b < shape:
        for h in T.unroll(3):
            ids[1 + h] = I[I[Field.surface_tri_indices] + 3 * (b - face) + h]


@T.macro
def point_feature_geometry(I, Q, key, ids, weights, normal, distance):
    feature_ids(I, key[0], key[1], ids)
    a = ids[1]
    b = T.if_then_else(ids[2] >= 0, ids[2], a)
    numerator = T.alloc_var("float32", init=0)
    denominator = T.alloc_var("float32", init=0)
    delta = T.alloc_local((3,), "float32")
    direction = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        direction[k] = Q[b, k] - Q[a, k]
        delta[k] = Q[ids[0], k] - Q[a, k]
        numerator += delta[k] * direction[k]
        denominator += direction[k] * direction[k]
    t = T.alloc_var("float32", init=0)
    if denominator > 0:
        t = T.min(1.0, T.max(0.0, numerator / denominator))
    norm2 = T.alloc_var("float32", init=0)
    for k in T.unroll(3):
        delta[k] -= t * direction[k]
        norm2 += delta[k] * delta[k]
    distance[0] = T.sqrt(norm2)
    for k in T.unroll(3):
        normal[k] = delta[k] / T.max(distance[0], 1e-30)
    for h in T.unroll(4):
        weights[h] = 0
    weights[0], weights[1] = 1, -(1 - t)
    if ids[2] >= 0:
        weights[2] = -t


@T.macro
def finish_mesh_geometry(I, Q, key, ids, weights, normal, distance):
    meta = I[Field.contact_features]
    if key[0] < I[meta] and key[1] < I[meta + 1]:
        point_feature_geometry(I, Q, key, ids, weights, normal, distance)
    else:
        magnitude = T.sqrt(
            normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
        )
        distance[0] = magnitude
        for k in T.unroll(3):
            normal[k] /= T.max(magnitude, 1e-30)


@T.macro
def physical_mesh_geometry(
    I, Q, kind, left, right, x, source_ids, key, ids, weights, normal, distance
):
    # Classify nearest features first; normalize only the final canonical separation.
    pair_geometry(kind, x, weights, normal, distance, normalize=False)
    classify(I, kind, left, right, source_ids, weights, key)
    for h in T.unroll(4):
        ids[h] = source_ids[h]
    finish_mesh_geometry(I, Q, key, ids, weights, normal, distance)


@T.macro
def mesh_geometry(I, Q, key, ids, weights, normal, distance):
    meta = I[Field.contact_features]
    edge, face = I[meta], I[meta + 1]
    feature_ids(I, key[0], key[1], ids)
    if key[0] < edge and key[1] < face:
        point_feature_geometry(I, Q, key, ids, weights, normal, distance)
    else:
        x = T.alloc_local((4, 3), "float32")
        for h in T.unroll(4):
            for k in T.unroll(3):
                x[h, k] = Q[ids[h], k]
        pair_geometry(
            T.if_then_else(key[0] < edge, 0, 1),
            x,
            weights,
            normal,
            distance,
            normalize=False,
        )
        reduce_key(I, key, ids, weights)
        finish_mesh_geometry(I, Q, key, ids, weights, normal, distance)


@T.macro
def reduce_key(I, key, ids, weights):
    meta = I[Field.contact_features]
    edge, face, shape = I[meta], I[meta + 1], I[meta + 2]
    a, b = T.alloc_var("int32", init=key[0]), T.alloc_var("int32", init=key[1])
    if a >= edge and a < face:
        key[0] = mesh_feature(I, a - edge, ids, weights, 0, 2)
        key[1] = mesh_feature(I, b - edge, ids, weights, 2, 2)
    elif b >= face and b < shape:
        key[1] = mesh_feature(I, b - face, ids, weights, 1, 3)
    elif b >= edge and b < face:
        key[1] = mesh_feature(I, b - edge, ids, weights, 1, 2)
    if (a < shape or b >= shape) and key[0] > key[1]:
        saved = T.alloc_var("int32", init=key[0])
        key[0], key[1] = key[1], saved


@T.macro
def geometry_support(I, kind, left, right, support):
    meta = I[Field.contact_features]
    if kind == 0:
        support[0], support[1] = left, I[meta + 1] + right
    elif kind == 1:
        support[0], support[1] = (
            I[meta] + T.min(left, right),
            I[meta] + T.max(left, right),
        )
    else:
        support[0] = I[meta + 2] + left
        if right >= 0:
            support[0], support[1] = (
                I[meta + 2] + T.min(left, right),
                I[meta + 2] + T.max(left, right),
            )
        elif -1 - right < I[meta + 2] - I[meta + 1]:
            support[1] = I[meta + 1] + (-1 - right)
        else:
            support[1] = -1 - right - (I[meta + 2] - I[meta + 1])


@T.macro
def stage_response(
    I,
    pair,
    key,
    distance,
    w,
    Heads,
    Geometry,
    Count,
    known_slot=-1,
    support_given=None,
    slots=None,
):
    support = T.alloc_local((2,), "int32")
    if support_given is None:
        geometry_support(I, pair.kind, pair.left, pair.right, support)
    else:
        support[0], support[1] = support_given[0], support_given[1]
    cap = Geometry.shape[1]
    table = T.make_tensor(
        Heads.access_ptr("rw", offset=w * Heads.shape[1]), (2 * cap + 1,), "uint64"
    )
    empty = T.reinterpret(T.int64(-1), "uint64")
    token = T.uint64(T.uint32(key[0])) | (T.uint64(T.uint32(key[1])) << 32)
    index = T.alloc_var("int32", init=key_hash(key[0], key[1], cap))
    found = T.alloc_var("bool", init=False)
    inserted = T.alloc_var("bool", init=False)
    attempts = T.alloc_var("int32", init=0)
    while not found and attempts < cap:
        prior = T.call_extern(
            "uint64", "contact_key_cas", T.address_of(table[index]), empty, token
        )
        if prior == empty or prior == token:
            found = True
            inserted = prior == empty
        else:
            index = (index + 1) % cap
            attempts += 1
    if not found:
        T.atomic_or(Count[2], 1)
    else:
        if slots is not None:
            own = known_slot
            current = T.alloc_var(
                "int32",
                init=T.call_extern(
                    "int32",
                    "atomicCAS",
                    T.address_of(Heads[w, 2 * cap + index]),
                    -1,
                    own,
                ),
            )
            done = T.alloc_var("bool", init=current == -1 or current == own)
            while not done:
                old_same = (
                    slots.keys[w, 0, current] == key[0]
                    and slots.keys[w, 1, current] == key[1]
                )
                own_same = (
                    slots.keys[w, 0, own] == key[0] and slots.keys[w, 1, own] == key[1]
                )
                oa, ob = (
                    T.reinterpret(slots.data[w, 3, current], "int32"),
                    T.reinterpret(slots.data[w, 4, current], "int32"),
                )
                ka, kb = slots.keys[w, 0, current], slots.keys[w, 1, current]
                sa, sb = support[0], support[1]
                before = sa < oa or (
                    sa == oa
                    and (
                        sb < ob
                        or (
                            sb == ob
                            and (
                                slots.keys[w, 0, own] < ka
                                or (
                                    slots.keys[w, 0, own] == ka
                                    and slots.keys[w, 1, own] < kb
                                )
                            )
                        )
                    )
                )
                if (own_same and not old_same) or (own_same == old_same and before):
                    observed = T.call_extern(
                        "int32",
                        "atomicCAS",
                        T.address_of(Heads[w, 2 * cap + index]),
                        current,
                        own,
                    )
                    done = observed == current
                    current = observed
                else:
                    done = True
        else:
            references = T.make_tensor(
                Geometry.access_ptr("rw", offset=w * cap * Geometry.shape[2]),
                (cap * Geometry.shape[2] // 2,),
                "uint64",
            )
            support_token = (T.uint64(T.uint32(support[0])) << 32) | T.uint64(
                T.uint32(support[1])
            )
            T.evaluate(
                T.call_extern(
                    "uint64",
                    "contact_support_min",
                    T.address_of(references[index * (Geometry.shape[2] // 2) + 4]),
                    support_token,
                )
            )
        if inserted:
            output = T.atomic_add(Heads[w, 4 * cap], 1, return_prev=True)
            Heads[w, 3 * cap + output] = index
            packet = T.alloc_local((8,), "float32")
            for h in T.unroll(4):
                packet[h] = pair.weights[h]
            for k in T.unroll(3):
                packet[4 + k] = pair.normal[k]
            packet[7] = distance
            for part in T.unroll(2):
                T.evaluate(
                    T.call_extern(
                        "void",
                        "contact_store4",
                        T.address_of(Geometry[w, index, 4 * part]),
                        T.address_of(packet[4 * part]),
                    )
                )
            if pair.points is not None:
                for h in T.unroll(4):
                    for k in T.unroll(3):
                        Geometry[w, index, 10 + 3 * h + k] = pair.points[h, k]


@variants((-1, False, False), (-1, True, False), (-1, False, True), (-1, True, True))
def response_geometry_program(kind, analytic=False, dat=False):
    from vertex_lab.contact.contact_geometry import scan_geometry

    worlds, n, ni, nf, cap, cache_cap = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "cap", "cache_cap")
    )

    @T.prim_func
    def main(
        ArgI: T.Tensor((worlds, ni), "int32"),
        ArgF: T.Tensor((worlds, nf), "float32"),
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgCount: T.Tensor((worlds, 3), "int32"),
        ArgKeys: T.Tensor((worlds, cap, 2), "int32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        Geometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
        Heads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        DatGeometry: T.Tensor(
            (worlds, cap, T.dynamic("dat_geometry_fields")), "float32"
        ),
        jobs: T.int32,
    ):
        I = T.make_tensor(ArgI.access_ptr("rw"), (worlds * ni,), "int32")
        F = T.make_tensor(ArgF.access_ptr("rw"), (worlds * nf,), "float32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Count = T.make_tensor(ArgCount.access_ptr("rw"), (worlds * 3,), "int32")
        Keys = T.make_tensor(ArgKeys.access_ptr("rw"), (worlds * cap, 2), "int32")
        Settings = T.make_tensor(
            ArgSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        batch = GeometryState(
            I, F, Q, Count, Keys, Settings, DatGeometry, BodyPose if analytic else None
        )
        scan_geometry(
            batch,
            Queue,
            Sizes,
            kind,
            0,
            128,
            jobs_limit=jobs,
            cache_dat_geometry=dat,
            response_groups=(Heads, Geometry),
        )

    return main


@variants((False,), (True,))
def response_publish_program(analytic=False):
    from vertex_lab.contact.contact_geometry import publish_response

    worlds, n, ni, nf, cap, size, words = T.dynamic("worlds n ni nf cap size words")

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Geometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
        Heads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        SlotKeys: T.Tensor((worlds, 2, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        SlotState: T.Tensor((worlds, cap, 8), "float32"),
        SlotSeen: T.Tensor((worlds, cap), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotBirths: T.Tensor((worlds, cap), "int32"),
        SlotMask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        first: T.int32,
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        jobs: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * n * 3), (n, 3), "float32"
            )
            count = T.make_tensor(Counts.access_ptr("rw", offset=w * 3), (3,), "int32")
            keys = T.make_tensor(
                Keys.access_ptr("rw", offset=w * cap * 2), (cap, 2), "int32"
            )
            settings = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(I, F, Q, count, keys, settings, Geometry)
            slots = ContactSlots(
                SlotKeys,
                SlotIds,
                SlotWeights,
                SlotData,
                SlotState,
                SlotSeen,
                SlotControl,
                SlotRows,
                SlotBirths,
                SlotMask,
                Degrees,
            )
            model = ContactModel(
                AllI, AllF, Settings, words * 32, layout, BodyPose if analytic else None
            )
            if block == 0:
                count[1] = T.min(Heads[w, 4 * cap], cap)
            for step in T.serial(T.ceildiv(T.min(Heads[w, 4 * cap], cap), jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < T.min(Heads[w, 4 * cap], cap):
                        publish_response(
                            I,
                            F,
                            Geometry,
                            Heads,
                            batch,
                            slots,
                            model,
                            count,
                            n,
                            w,
                            row,
                            first,
                        )

    return main


@variants((False,), (True,))
def response_publish_fused_program(analytic=False):
    from vertex_lab.contact.contact_geometry import publish_response

    worlds, n, ni, nf, cap, size, words = T.dynamic("worlds n ni nf cap size words")

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Geometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
        Heads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        SlotKeys: T.Tensor((worlds, 2, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        SlotState: T.Tensor((worlds, cap, 8), "float32"),
        SlotSeen: T.Tensor((worlds, cap), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotBirths: T.Tensor((worlds, cap), "int32"),
        SlotMask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        first: T.int32,
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        Trial: T.Tensor((worlds, n, 3), "float32"),
        Response: T.Tensor((worlds, 5, cap), "float32"),
        Inputs: T.Tensor((worlds, cap, 20), "float32"),
        TrialPose: T.Tensor(
            (T.dynamic("trial_worlds"), T.dynamic("trial_bodies"), 7), "float32"
        ),
        jobs: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * n * 3), (n, 3), "float32"
            )
            count = T.make_tensor(Counts.access_ptr("rw", offset=w * 3), (3,), "int32")
            keys = T.make_tensor(
                Keys.access_ptr("rw", offset=w * cap * 2), (cap, 2), "int32"
            )
            settings = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(I, F, Q, count, keys, settings, Geometry)
            slots = ContactSlots(
                SlotKeys,
                SlotIds,
                SlotWeights,
                SlotData,
                SlotState,
                SlotSeen,
                SlotControl,
                SlotRows,
                SlotBirths,
                SlotMask,
                Degrees,
            )
            model = ContactModel(
                AllI,
                AllF,
                Settings,
                words * 32,
                layout,
                BodyPose if analytic else None,
                (Trial, Response, Inputs, TrialPose),
            )
            if block == 0:
                count[1] = T.min(Heads[w, 4 * cap], cap)
            for step in T.serial(T.ceildiv(T.min(Heads[w, 4 * cap], cap), jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < T.min(Heads[w, 4 * cap], cap):
                        publish_response(
                            I,
                            F,
                            Geometry,
                            Heads,
                            batch,
                            slots,
                            model,
                            count,
                            n,
                            w,
                            row,
                            first,
                        )

    return main
