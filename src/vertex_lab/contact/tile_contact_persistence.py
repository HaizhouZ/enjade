# ruff: noqa: E741
"""Relinearize previous live contacts without another broadphase query."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.tile_primitive_geometry import primitive_distance
from vertex_lab.contact.tile_contact_slots import EPISODE_THRESHOLD
from vertex_lab.contact.tile_contact_dedup import stage_response
from vertex_lab.contact.tile_contact_identity import feature_ids, mesh_geometry
from vertex_lab.common.tile_types import GeometryState, ContactPair, ContactSlots, ContactModel


from vertex_lab.aot.kernel_api import (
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
    Geometry,
    Heads,
    batch,
    slots,
    model,
    layout,
    n,
    cap,
    w,
    row,
    first,
    primitive=False,
):
    slot = Previous[w, row]
    key = T.alloc_local((2,), "int32")
    support = T.alloc_local((2,), "int32")
    support[0], support[1] = (
        T.reinterpret(Data[w, 3, slot], "int32"),
        T.reinterpret(Data[w, 4, slot], "int32"),
    )
    key[0], key[1] = support[0], support[1]
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    points = T.alloc_local((4, 3), "float32")
    status = T.alloc_local((1,), "int32")
    status[0] = 1
    meta = batch.integers[Field.contact_features]
    shape = batch.integers[meta + 2]
    if primitive:
        feature_ids(batch.integers, key[0], key[1], ids, analytic=True)
        primitive_distance(
            batch.integers,
            batch.scalars,
            batch.positions,
            batch.pose,
            w,
            key[0] - shape,
            T.if_then_else(key[1] >= shape, key[1] - shape, -1),
            weights,
            normal,
            distance,
            points,
            status,
            feature=ids,
            key=key,
            ids=ids,
        )
        if status[0] == 3:
            T.atomic_or(Count[w, 2], 32)
    else:
        mesh_geometry(
            batch.integers, batch.positions, key, ids, weights, normal, distance
        )
    if status[0] != 3 and (
        distance[0] < Settings[w, 1] or slots.state[w, slot, 7] >= EPISODE_THRESHOLD
    ):
        if distance[0] < Settings[w, 1]:
            slots.state[w, slot, 7] = 1.0
        if (
            (status[0] == 2)
            if primitive
            else (distance[0] <= 1e-12 * F[w, layout[Field.length_scale]])
        ):
            key[0], key[1] = SlotKeys[w, 0, slot], SlotKeys[w, 1, slot]
            for h in T.unroll(4):
                ids[h] = Ids[w, h, slot]
                weights[h] = Weights[w, h, slot]
                if primitive:
                    for k in T.unroll(3):
                        points[h, k] = Data[w, 20 + 3 * h + k, slot]
            for k in T.unroll(3):
                normal[k] = slots.state[w, slot, 4 + k]
        pair = ContactPair(
            2 if primitive else 0,
            key[0],
            key[1],
            ids,
            weights,
            normal,
            points if primitive else None,
        )
        stage_response(
            batch.integers,
            pair,
            key,
            distance[0],
            w,
            Heads,
            Geometry,
            batch.count,
            known_slot=slot,
            support_given=support,
            slots=slots,
        )


def persistent_geometry_program(analytic=False):
    worlds, n, ni, nf, cap, size, words = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        SlotKeys: T.Tensor((worlds, 2, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Geometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
        Heads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        first: T.int32,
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
        jobs: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            ii = T.make_tensor(I.access_ptr("rw", offset=w * ni), (ni,), "int32")
            ff = T.make_tensor(F.access_ptr("rw", offset=w * nf), (nf,), "float32")
            qq = T.make_tensor(Q.access_ptr("rw", offset=w * n * 3), (n, 3), "float32")
            cc = T.make_tensor(Count.access_ptr("rw", offset=w * 3), (3,), "int32")
            kk = T.make_tensor(
                Keys.access_ptr("rw", offset=w * cap * 2), (cap, 2), "int32"
            )
            ss = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(
                ii, ff, qq, cc, kk, ss, Geometry, BodyPose if analytic else None
            )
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
                Mask,
                Degrees,
            )
            model = ContactModel(
                I, F, Settings, words * 32, layout, BodyPrior if analytic else None
            )
            for step in T.serial(T.ceildiv(Control[w, 1], jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < Control[w, 1]:
                        if (
                            analytic
                            and SlotKeys[w, 0, Previous[w, row]]
                            >= ii[ii[Field.contact_features] + 2]
                        ):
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
                                Geometry,
                                Heads,
                                batch,
                                slots,
                                model,
                                layout,
                                n,
                                cap,
                                w,
                                row,
                                first,
                                primitive=True,
                            )
                        else:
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
                                Geometry,
                                Heads,
                                batch,
                                slots,
                                model,
                                layout,
                                n,
                                cap,
                                w,
                                row,
                                first,
                                primitive=False,
                            )

    return main
