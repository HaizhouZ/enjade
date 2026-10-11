# ruff: noqa: E741
"""Same-batch physical response filtering; never filters DAT geometry."""

import tilelang.language.common as T
from .fields import Field
from .tile_types import GeometryState, ContactSlots, ContactModel
from vertex_lab.kernel_api import (
    make_response_geometry as make_response_geometry,
    make_response_publish as make_response_publish,
)


ZERO_WEIGHT = (256 * 2**-23) / (1 - 256 * 2**-23)
RESPONSE_TOLERANCE = 64 * 2**-23


@T.macro
def canonical_feature_geometry(ids, x, weights, normal, distance):
    """Evaluate exact VV/VE reductions in one vertex-ID order, then map back.

    IPC Toolkit likewise classifies the closest feature before evaluating its
    distance. Keep the original primitive key/history and AVBD response law.
    """
    positives = T.alloc_var("int32", init=0)
    negatives = T.alloc_var("int32", init=0)
    point = T.alloc_var("int32", init=0)
    a = T.alloc_var("int32", init=0)
    b = T.alloc_var("int32", init=0)
    for h in T.unroll(4):
        positives += T.int32(weights[h] > 0)
        negatives += T.int32(weights[h] < 0)
    if (
        (positives == 1 and negatives == 1)
        or (positives == 1 and negatives == 2)
        or (positives == 2 and negatives == 1)
    ):
        if positives + negatives == 2:
            # Pick the smaller vertex as the point, regardless of VT/EE side.
            smallest = T.alloc_var("int32", init=2147483647)
            for h in T.unroll(4):
                if weights[h] != 0 and ids[h] < smallest:
                    smallest, point = ids[h], h
        else:
            for h in T.unroll(4):
                if (positives == 1 and weights[h] > 0) or (
                    negatives == 1 and weights[h] < 0
                ):
                    point = h
        sign = T.alloc_var(
            "float32", init=T.if_then_else(weights[point] > 0, 1.0, -1.0)
        )
        smallest = T.alloc_var("int32", init=2147483647)
        largest = T.alloc_var("int32", init=-1)
        for h in T.unroll(4):
            if weights[h] != 0 and h != point:
                if ids[h] < smallest:
                    smallest, a = ids[h], h
                if ids[h] > largest:
                    largest, b = ids[h], h
        edge = T.alloc_local((3,), "float32")
        delta = T.alloc_local((3,), "float32")
        numerator = T.alloc_var("float32", init=0)
        denominator = T.alloc_var("float32", init=0)
        for k in T.unroll(3):
            edge[k] = x[b, k] - x[a, k]
            delta[k] = x[point, k] - x[a, k]
            numerator += delta[k] * edge[k]
            denominator += edge[k] * edge[k]
        t = T.alloc_var("float32", init=0)
        if denominator > 0:
            t = T.min(1.0, T.max(0.0, numerator / denominator))
        norm2 = T.alloc_var("float32", init=0)
        for k in T.unroll(3):
            delta[k] -= t * edge[k]
            norm2 += delta[k] * delta[k]
        distance[0] = T.sqrt(norm2)
        for k in T.unroll(3):
            normal[k] = sign * delta[k] / T.max(distance[0], 1e-30)
        for h in T.unroll(4):
            weights[h] = 0
        weights[point] = sign
        weights[a] = -sign * (1.0 - t)
        if b != a:
            weights[b] = -sign * t


@T.macro
def stage_response(pair, distance, row, w, Heads, Raw, Geometry):
    ids = T.alloc_local((4,), "int32")
    order = T.alloc_local((4,), "int32")
    for h in T.unroll(4):
        Geometry[w, row, h] = pair.weights[h]
        ids[h] = T.if_then_else(
            T.abs(pair.weights[h]) > ZERO_WEIGHT, pair.ids[h], 2147483647
        )
        order[h] = h
    for end in T.unroll(3):
        for h in T.unroll(3 - end):
            if ids[h] > ids[h + 1]:
                saved_id = T.alloc_var("int32", init=ids[h])
                saved_order = T.alloc_var("int32", init=order[h])
                ids[h], ids[h + 1] = ids[h + 1], saved_id
                order[h], order[h + 1] = order[h + 1], saved_order
    support_hash = T.alloc_var("uint32", init=T.uint32(2166136261))
    permutation = T.alloc_var("uint32", init=0)
    for h in T.unroll(4):
        support_hash = (support_hash ^ T.uint32(ids[h])) * T.uint32(16777619)
        permutation = permutation | (T.uint32(order[h]) << (2 * h))
    # Avalanche regular mesh IDs before reducing to the existing bucket count.
    support_hash = support_hash ^ (support_hash >> 16)
    support_hash *= T.uint32(2246822507)
    support_hash = support_hash ^ (support_hash >> 13)
    for k in T.unroll(3):
        Geometry[w, row, 4 + k] = pair.normal[k]
    Geometry[w, row, 7] = distance
    Geometry[w, row, 8] = T.reinterpret(support_hash, "float32")
    Geometry[w, row, 9] = T.reinterpret(permutation, "float32")
    Raw[w, row, 0] = pair.kind
    Raw[w, row, 1] = pair.left
    Raw[w, row, 2] = pair.right
    Raw[w, row, 3] = T.call_extern(
        "int32",
        "atomicExch",
        T.address_of(Heads[w, T.int32(support_hash % T.uint32(Heads.shape[1] - 1))]),
        row,
    )


@T.macro
def response_ids(I, Raw, w, row, ids):
    if Raw[w, row, 0] == 0:
        ids[0] = Raw[w, row, 1]
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + 3 * Raw[w, row, 2] + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.surface_edge_indices] + 4 * Raw[w, row, 1] + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + 4 * Raw[w, row, 2] + h + 2]


@T.macro
def ordered_support(I, Raw, Geometry, w, row, ids, weights, gradients):
    original = T.alloc_local((4,), "int32")
    response_ids(I, Raw, w, row, original)
    permutation = T.reinterpret(Geometry[w, row, 9], "uint32")
    for h in T.unroll(4):
        corner = T.int32((permutation >> (2 * h)) & T.uint32(3))
        ids[h] = original[corner]
        weights[h] = Geometry[w, row, corner]
        if T.abs(weights[h]) <= ZERO_WEIGHT:
            ids[h] = 2147483647
            weights[h] = 0.0
        for k in T.unroll(3):
            gradients[h, k] = weights[h] * Geometry[w, row, 4 + k]
    sign = T.if_then_else(weights[0] < 0, -1.0, 1.0)
    for h in T.unroll(4):
        weights[h] *= sign


@T.macro
def scalar_matches(a, b, equal, floor=1e-6):
    if T.abs(a - b) > RESPONSE_TOLERANCE * T.max(floor, T.max(T.abs(a), T.abs(b))):
        equal[0] = 0


def response_geometry_program(kind):
    from .tile_contact_geometry import scan_geometry

    worlds, n, ni, nf, cap, cache_cap, hash_size = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "cap", "cache_cap", "hash_size")
    )

    @T.prim_func
    def main(
        ArgI: T.Tensor((worlds, ni), "int32"),
        ArgF: T.Tensor((worlds, nf), "float32"),
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgCount: T.Tensor((worlds, 3), "int32"),
        ArgKeys: T.Tensor((worlds, cap, 3), "int32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Heads: T.Tensor((worlds, n + 1), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        SlotKeys: T.Tensor((worlds, 3, cap), "int32"),
        SlotTable: T.Tensor((worlds, hash_size), "int32"),
        jobs: T.int32,
    ):
        I = T.make_tensor(ArgI.access_ptr("rw"), (worlds * ni,), "int32")
        F = T.make_tensor(ArgF.access_ptr("rw"), (worlds * nf,), "float32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Count = T.make_tensor(ArgCount.access_ptr("rw"), (worlds * 3,), "int32")
        Keys = T.make_tensor(ArgKeys.access_ptr("rw"), (worlds * cap, 3), "int32")
        Settings = T.make_tensor(
            ArgSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        batch = GeometryState(I, F, Q, Count, Keys, Settings, Geometry)
        scan_geometry(
            batch,
            Queue,
            Sizes,
            kind,
            0,
            128,
            jobs_limit=jobs,
            cache_dat_geometry=False,
            response_groups=(Heads, Raw),
            persistent=(SlotKeys, SlotTable),
        )

    return main


def response_publish_program():
    from .tile_contact_geometry import publish_response

    worlds, n, ni, nf, cap, size, words = T.dynamic("worlds n ni nf cap size words")

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 3), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Heads: T.Tensor((worlds, n + 1), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        SlotKeys: T.Tensor((worlds, 3, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        SlotState: T.Tensor((worlds, 4, cap), "float32"),
        SlotSeen: T.Tensor((worlds, cap), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotBirths: T.Tensor((worlds, cap), "int32"),
        SlotTable: T.Tensor((worlds, size), "int32"),
        SlotMask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        first: T.int32,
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
                Keys.access_ptr("rw", offset=w * cap * 3), (cap, 3), "int32"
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
                SlotTable,
                SlotMask,
                Degrees,
            )
            model = ContactModel(AllI, AllF, Settings, words * 32, layout)
            for step in T.serial(T.ceildiv(T.min(Heads[w, n], cap), jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < T.min(Heads[w, n], cap):
                        publish_response(
                            I,
                            F,
                            Raw,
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
