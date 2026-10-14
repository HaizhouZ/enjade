# ruff: noqa: E741
"""Deterministic CSR partition; no area atomics or per-PCG work."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments, view
from vertex_lab.common.fields import Field
from vertex_lab.contact.arguments import AssemblyContacts, GeometryBuffers, SlotBuffers
from vertex_lab.contact.contact_slots import publish_contact_inputs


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


@variants(())
def contact_area_program():
    worlds, n, ni, nf, cap = T.dynamic("worlds n ni nf cap")

    dimensions = dict(
        worlds=worlds,
        n=n,
        ni=ni,
        nf=nf,
        cap=cap,
        contact_fields=T.dynamic("contact_fields"),
    )

    @T.prim_func
    def main():
        geometry_buffers = GeometryBuffers.declare(
            dimensions,
            (
                "integers",
                "scalars",
                "positions",
            ),
        )
        slot_buffers = SlotBuffers.declare(
            dimensions,
            (
                "ids",
                "weights",
                "state",
                "rows",
            ),
            names={"state": "History"},
        )
        kernel_inputs = arguments(
            Counts=T.Tensor((worlds, 3), "int32"),
            Response=T.Tensor((worlds, 5, cap), "float32"),
            Area=T.Tensor((worlds, cap), "float32"),
        )
        assembly_contacts = AssemblyContacts.declare(
            dimensions,
            (
                "inputs",
                "sources",
                "ends",
            ),
        )
        kernel_inputs2 = arguments(jobs=T.int32)
        layout = view(geometry_buffers.integers, (ni,), dtype="int32")
        with T.Kernel(kernel_inputs2.jobs, worlds, threads=128) as (block, w):
            sources = view(
                assembly_contacts.sources, (8 * cap,), offset=w * 8 * cap, dtype="int32"
            )
            soft = T.if_then_else(
                layout[Field.body_count] > 0, layout[Field.soft_vertex_count], n
            )
            for chunk in T.serial(
                T.ceildiv(
                    T.min(kernel_inputs.Counts[w, 1], cap), kernel_inputs2.jobs * 128
                )
            ):
                for lane in T.Parallel(128):
                    row = (chunk * kernel_inputs2.jobs + block) * 128 + lane
                    if row < T.min(kernel_inputs.Counts[w, 1], cap):
                        slot = slot_buffers.rows[w, row]
                        pos = T.alloc_var("int32", init=0)
                        neg = T.alloc_var("int32", init=0)
                        for c in T.unroll(4):
                            v = slot_buffers.ids[w, c, slot]
                            if v >= 0 and v < soft:
                                if slot_buffers.weights[w, c, slot] > 0:
                                    pos = 1
                                if slot_buffers.weights[w, c, slot] < 0:
                                    neg = 1
                        total = T.alloc_var("float32", init=0.0)
                        if pos + neg == 0:
                            total = 1.0
                        else:
                            for c in T.serial(4):
                                v = slot_buffers.ids[w, c, slot]
                                if (
                                    v >= 0
                                    and v < soft
                                    and T.abs(slot_buffers.weights[w, c, slot]) > 0
                                ):
                                    # A stable incident shell face defines the two material sides.
                                    inc = geometry_buffers.integers[
                                        w,
                                        layout[Field.tri_inc]
                                        + geometry_buffers.integers[
                                            w, layout[Field.tri_offsets] + v
                                        ],
                                    ]
                                    face = inc // 3
                                    ia = geometry_buffers.integers[
                                        w, layout[Field.tri_indices] + 3 * face
                                    ]
                                    ib = geometry_buffers.integers[
                                        w, layout[Field.tri_indices] + 3 * face + 1
                                    ]
                                    ic = geometry_buffers.integers[
                                        w, layout[Field.tri_indices] + 3 * face + 2
                                    ]
                                    normal = T.alloc_local((3,), "float32")
                                    for k in T.unroll(3):
                                        j = (k + 1) % 3
                                        l = (k + 2) % 3
                                        normal[k] = (
                                            geometry_buffers.positions[w, ib, j]
                                            - geometry_buffers.positions[w, ia, j]
                                        ) * (
                                            geometry_buffers.positions[w, ic, l]
                                            - geometry_buffers.positions[w, ia, l]
                                        ) - (
                                            geometry_buffers.positions[w, ib, l]
                                            - geometry_buffers.positions[w, ia, l]
                                        ) * (
                                            geometry_buffers.positions[w, ic, j]
                                            - geometry_buffers.positions[w, ia, j]
                                        )
                                    dot = T.alloc_var("float32", init=0.0)
                                    for k in T.unroll(3):
                                        dot += (
                                            normal[k]
                                            * slot_buffers.state[w, slot, 4 + k]
                                        )
                                    side = dot * slot_buffers.weights[w, c, slot] >= 0
                                    group = opponent(
                                        w,
                                        slot,
                                        c,
                                        geometry_buffers.integers,
                                        slot_buffers.ids,
                                        slot_buffers.weights,
                                        layout,
                                    )
                                    denominator = T.alloc_var("float32", init=0.0)
                                    for p in T.serial(
                                        geometry_buffers.integers[
                                            w, layout[Field.contact_offsets] + v
                                        ],
                                        assembly_contacts.ends[w, v],
                                    ):
                                        entry = sources[p]
                                        other = entry // 4
                                        oc = entry % 4
                                        weight = slot_buffers.weights[w, oc, other]
                                        other_dot = T.alloc_var("float32", init=0.0)
                                        for k in T.unroll(3):
                                            other_dot += (
                                                normal[k]
                                                * slot_buffers.state[w, other, 4 + k]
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
                                                    geometry_buffers.integers,
                                                    slot_buffers.ids,
                                                    slot_buffers.weights,
                                                    layout,
                                                )
                                                == group
                                            ):
                                                denominator += T.abs(weight)
                                    total += (
                                        geometry_buffers.scalars[
                                            w, layout[Field.contact_area] + v
                                        ]
                                        * T.abs(slot_buffers.weights[w, c, slot])
                                        / T.max(denominator, 1e-30)
                                        * T.if_then_else(
                                            pos != 0 and neg != 0, 0.5, 1.0
                                        )
                                    )
                        kernel_inputs.Area[w, slot] = total
                        response = T.alloc_local((5,), "float32")
                        for k in T.unroll(5):
                            response[k] = kernel_inputs.Response[w, k, slot] * total
                            kernel_inputs.Response[w, k, slot] = response[k]
                        publish_contact_inputs(
                            assembly_contacts.inputs,
                            slot_buffers.ids,
                            slot_buffers.weights,
                            slot_buffers.state,
                            response,
                            w,
                            slot,
                        )

    return main
