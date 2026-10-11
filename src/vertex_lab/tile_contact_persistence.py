# ruff: noqa: E741
"""Relinearize previous live contacts without another broadphase query."""

import tilelang.language.common as T
from .fields import Field
from .tile_runtime import pair_geometry
from .tile_contact_geometry import write_slot_contact
from .tile_contact_slots import EPISODE_THRESHOLD
from .tile_contact_dedup import canonical_feature_geometry, stage_response
from .tile_types import GeometryState, ContactPair, ContactSlots, ContactModel


from vertex_lab.kernel_api import (
    make_persistent_geometry as make_persistent_geometry,
)


@T.macro
def persistent_contact(
    F,
    Q,
    Count,
    Settings,
    SlotKeys,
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
    dedup,
    w,
    row,
    first,
):
    slot = Previous[w, row]
    kind = SlotKeys[w, 0, slot]
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    x = T.alloc_local((4, 3), "float32")
    for h in T.unroll(4):
        corner = T.if_then_else(kind == 0, (h + 3) % 4, h)
        ids[h] = Ids[w, corner, slot]
        for k in T.unroll(3):
            x[h, k] = batch.positions[ids[h], k]
    pair_geometry(kind, x, weights, normal, distance)
    if distance[0] < Settings[w, 1] or Episode[w, slot] >= EPISODE_THRESHOLD:
        if distance[0] < Settings[w, 1]:
            Episode[w, slot] = 1.0
        if distance[0] <= 1e-12 * F[w, layout[Field.length_scale]]:
            for h in T.unroll(4):
                corner = T.if_then_else(kind == 0, (h + 3) % 4, h)
                weights[h] = Weights[w, corner, slot]
            for k in T.unroll(3):
                normal[k] = Data[w, 3 + k, slot]
        pair = ContactPair(
            kind,
            SlotKeys[w, 1, slot],
            SlotKeys[w, 2, slot],
            ids,
            weights,
            normal,
        )
        if dedup:
            if distance[0] > 1e-12 * F[w, layout[Field.length_scale]]:
                canonical_feature_geometry(ids, x, weights, normal, distance)
            output = T.atomic_add(Heads[w, n], 1, return_prev=True)
            if output < cap:
                stage_response(
                    pair,
                    distance[0],
                    output,
                    w,
                    Heads,
                    Raw,
                    Geometry,
                )
            else:
                T.atomic_or(Count[w, 2], 1)
        else:
            output = T.atomic_add(Count[w, 1], 1, return_prev=True)
            if output < cap:
                write_slot_contact(batch, pair, output, w, first, slots, model)
            else:
                T.atomic_or(Count[w, 2], 1)


def persistent_geometry_program(dedup=False):
    worlds, n, ni, nf, cap, size, words = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 3), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        SlotKeys: T.Tensor((worlds, 3, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, 4, cap), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Table: T.Tensor((worlds, size), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Episode: T.Tensor((worlds, cap), "float32"),
        Geometry: T.Tensor((worlds, cap if dedup else 1, 10), "float32"),
        Heads: T.Tensor((worlds, n + 1), "int32"),
        Raw: T.Tensor((worlds, cap if dedup else 1, 4), "int32"),
        first: T.int32,
        jobs: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            ii = T.make_tensor(I.access_ptr("rw", offset=w * ni), (ni,), "int32")
            ff = T.make_tensor(F.access_ptr("rw", offset=w * nf), (nf,), "float32")
            qq = T.make_tensor(Q.access_ptr("rw", offset=w * n * 3), (n, 3), "float32")
            cc = T.make_tensor(Count.access_ptr("rw", offset=w * 3), (3,), "int32")
            kk = T.make_tensor(
                Keys.access_ptr("rw", offset=w * cap * 3), (cap, 3), "int32"
            )
            ss = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(ii, ff, qq, cc, kk, ss, Geometry)
            slots = ContactSlots(
                SlotKeys,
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
            model = ContactModel(I, F, Settings, words * 32, layout)
            for step in T.serial(T.ceildiv(Control[w, 1], jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < Control[w, 1] and SlotKeys[w, 0, Previous[w, row]] < 2:
                        persistent_contact(
                            F,
                            Q,
                            Count,
                            Settings,
                            SlotKeys,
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
                            dedup,
                            w,
                            row,
                            first,
                        )

    return main
