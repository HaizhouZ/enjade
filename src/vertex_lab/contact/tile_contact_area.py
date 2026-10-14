# ruff: noqa: E741
"""Deterministic CSR partition; no area atomics or per-PCG work."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.tile_contact_slots import publish_contact_inputs


from vertex_lab.aot.kernel_api import (
    make_contact_area as make_contact_area,
)


@T.macro
def plane_area(vertex, F, layout):
    value = T.alloc_var("float32", init=1.0)
    if not isinstance(layout, tuple) or len(layout) > Field.contact_area_enabled:
        if layout[Field.contact_area_enabled] != 0:
            value = F[layout[Field.contact_area] + vertex]
    return value


@T.macro
def opponent(w, slot, corner, I, Ids, Weights, layout):
    component = T.alloc_var("int32", init=-1)
    for j in T.unroll(4):
        v = Ids[w, j, slot]
        if v >= 0 and Weights[w, j, slot] * Weights[w, corner, slot] < 0:
            component = I[w, layout[Field.contact_component] + v]
    return component


def contact_area_program():
    worlds, n, ni, nf, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap"))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        History: T.Tensor((worlds, cap, 8), "float32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Response: T.Tensor((worlds, 5, cap), "float32"),
        Area: T.Tensor((worlds, cap), "float32"),
        ContactInputs: T.Tensor((worlds, cap, 20), "float32"),
        ContactSources: T.Tensor((worlds, 8 * cap), "int32"),
        ContactEnds: T.Tensor((worlds, n), "int32"),
        jobs: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            sources = T.make_tensor(
                ContactSources.access_ptr("rw", offset=w * 8 * cap),
                (8 * cap,),
                "int32",
            )
            soft = T.if_then_else(
                layout[Field.body_count] > 0, layout[Field.soft_vertex_count], n
            )
            for chunk in T.serial(T.ceildiv(T.min(Counts[w, 1], cap), jobs * 128)):
                for lane in T.Parallel(128):
                    row = (chunk * jobs + block) * 128 + lane
                    if row < T.min(Counts[w, 1], cap):
                        slot = Rows[w, row]
                        pos = T.alloc_var("int32", init=0)
                        neg = T.alloc_var("int32", init=0)
                        for c in T.unroll(4):
                            v = Ids[w, c, slot]
                            if v >= 0 and v < soft:
                                if Weights[w, c, slot] > 0:
                                    pos = 1
                                if Weights[w, c, slot] < 0:
                                    neg = 1
                        total = T.alloc_var("float32", init=0.0)
                        if pos + neg == 0:
                            total = 1.0
                        else:
                            for c in T.serial(4):
                                v = Ids[w, c, slot]
                                if (
                                    v >= 0
                                    and v < soft
                                    and T.abs(Weights[w, c, slot]) > 0
                                ):
                                    # A stable incident shell face defines the two material sides.
                                    inc = I[
                                        w,
                                        layout[Field.tri_inc]
                                        + I[w, layout[Field.tri_offsets] + v],
                                    ]
                                    face = inc // 3
                                    ia = I[w, layout[Field.tri_indices] + 3 * face]
                                    ib = I[w, layout[Field.tri_indices] + 3 * face + 1]
                                    ic = I[w, layout[Field.tri_indices] + 3 * face + 2]
                                    normal = T.alloc_local((3,), "float32")
                                    for k in T.unroll(3):
                                        j = (k + 1) % 3
                                        l = (k + 2) % 3
                                        normal[k] = (Q[w, ib, j] - Q[w, ia, j]) * (
                                            Q[w, ic, l] - Q[w, ia, l]
                                        ) - (Q[w, ib, l] - Q[w, ia, l]) * (
                                            Q[w, ic, j] - Q[w, ia, j]
                                        )
                                    dot = T.alloc_var("float32", init=0.0)
                                    for k in T.unroll(3):
                                        dot += normal[k] * History[w,slot,4+k]
                                    side = dot * Weights[w, c, slot] >= 0
                                    group = opponent(
                                        w, slot, c, I, Ids, Weights, layout
                                    )
                                    denominator = T.alloc_var("float32", init=0.0)
                                    for p in T.serial(
                                        I[w, layout[Field.contact_offsets] + v],
                                        ContactEnds[w, v],
                                    ):
                                        entry = sources[p]
                                        other = entry // 4
                                        oc = entry % 4
                                        weight = Weights[w, oc, other]
                                        other_dot = T.alloc_var("float32", init=0.0)
                                        for k in T.unroll(3):
                                            other_dot += (
                                                normal[k] * History[w,other,4+k]
                                            )
                                        if (
                                            weight != 0
                                            and (other_dot * weight >= 0) == side
                                        ):
                                            if (
                                                opponent(
                                                    w,
                                                    other,
                                                    oc,
                                                    I,
                                                    Ids,
                                                    Weights,
                                                    layout,
                                                )
                                                == group
                                            ):
                                                denominator += T.abs(weight)
                                    total += (
                                        F[w, layout[Field.contact_area] + v]
                                        * T.abs(Weights[w, c, slot])
                                        / T.max(denominator, 1e-30)
                                        * T.if_then_else(
                                            pos != 0 and neg != 0, 0.5, 1.0
                                        )
                                    )
                        Area[w, slot] = total
                        response = T.alloc_local((5,), "float32")
                        for k in T.unroll(5):
                            response[k] = Response[w, k, slot] * total
                            Response[w, k, slot] = response[k]
                        publish_contact_inputs(
                            ContactInputs, Ids, Weights, History, response, w, slot
                        )

    return main
