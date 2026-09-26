# ruff: noqa: E741
"""Compact-neighborhood TileLang local experiment; no production adoption.

The per-incidence numerical macros and final contact/inertia/solve expressions
match world_pack. Only topology representation, coordinate staging and numeric
input lifetimes differ. No global numeric message buffer or manual lane layout.
"""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .world_pack import load_numeric
from .world_pack_plan import PACK, VERTICES
from .compact_plan import NEIGHBORS


@jit
def make_compact_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nc: int,
    blocks: int,
    packets: int,
    layout: tuple,
    windows: int,
    stream_geometry: bool = True,
):
    packs = (worlds + PACK - 1) // PACK

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, PACK), "int32"),
        AllF: T.Tensor((packs, nf, PACK), "float32"),
        AllQ: T.Tensor((packs, n * 3, PACK), "float32"),
        AllD: T.Tensor((packs, n * 3, PACK), "float32"),
        Factors: T.Tensor((packs, n, PACK), "float32"),
        AllLam: T.Tensor((packs, cap * 3, PACK), "float32"),
        AllKs: T.Tensor((packs, cap, PACK), "float32"),
        Jobs: T.Tensor((nc, blocks, VERTICES), "int32"),
        Ranges: T.Tensor((nc, blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, VERTICES), "int32"),
        Slots: T.Tensor((packets, 3, VERTICES), "uint8"),
        Windows: T.Tensor((windows, 2), "int32"),
        NeighborIds: T.Tensor((windows, NEIGHBORS), "int32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, packs) as (bx, wp):
            acc_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            acc_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            next_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            next_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            center = T.alloc_fragment((3, VERTICES, PACK), "float32")
            enabled = T.alloc_fragment((VERTICES, PACK), "int32")
            coords = T.alloc_shared((NEIGHBORS * 3, PACK), "float32")
            T.clear(acc_f)
            T.clear(acc_h)
            T.clear(center)
            T.clear(enabled)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    enabled[v, w] = T.int32(
                        (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, w] = AllQ[wp, 3 * vertex + k, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, w in T.Parallel(T.ceildiv(n, blocks), PACK):
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * PACK + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            for kind in T.unroll(3, explicit=True):
                # Fragment extents must be static before kind-loop unrolling.
                # load_numeric reads only 11/6/12 meaningful fields; unused
                # slots are zero and never consumed by the material macros.
                width = 12
                current_numeric = T.alloc_fragment((width, VERTICES, PACK), "float32")
                for iteration in T.Pipelined(
                    Ranges[color, bx, kind, 1] - Ranges[color, bx, kind, 0],
                    stage=[0, 1],
                    order=[0, 1],
                ):
                    window = Ranges[color, bx, kind, 0] + iteration
                    # One current-Q load per distinct neighbor/world/component.
                    # Predication removes padding and the unused membrane corner.
                    for a, w in T.Parallel(NEIGHBORS * 3, PACK, prefer_async=True):
                        coords[a, w] = T.if_then_else(
                            NeighborIds[window, a // 3] >= 0 and wp * PACK + w < worlds,
                            AllQ[
                                wp, T.max(NeighborIds[window, a // 3], 0) * 3 + a % 3, w
                            ],
                            0.0,
                        )
                    for step in T.serial(Windows[window, 0], Windows[window, 1]):
                        # No overlapping next/current numeric fragments.
                        load_numeric(
                            kind,
                            step,
                            Windows[window, 1],
                            wp,
                            worlds,
                            width,
                            Entries,
                            AllF,
                            current_numeric,
                            layout,
                        )
                        for v, w in T.Parallel(VERTICES, PACK):
                            ff = T.alloc_local((3,), "float32")
                            hh = T.alloc_local((3, 3), "float32")
                            for k in T.unroll(3):
                                ff[k] = acc_f[k, v, w]
                                for j in T.unroll(3):
                                    hh[k, j] = acc_h[k, j, v, w]
                            if enabled[v, w] != 0 and Entries[step, v] >= 0:
                                I = T.make_tensor(
                                    AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                                    (ni,),
                                    "int32",
                                    strides=(PACK,),
                                )
                                F = T.make_tensor(
                                    AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                                    (nf,),
                                    "float32",
                                    strides=(PACK,),
                                )
                                Q = T.make_tensor(
                                    AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                                    (n, 3),
                                    "float32",
                                    strides=(3 * PACK, PACK),
                                )
                                entry = T.alloc_var("int32", init=Entries[step, v])
                                degree = 3 if kind == 0 else 4
                                order = T.alloc_var("int32", init=entry % degree)
                                x = T.alloc_local((4, 3), "float32")
                                numbers = T.alloc_local((width, 1), "float32")
                                corners = T.alloc_local((4, 1), "int32")
                                for j in T.unroll(degree):
                                    corners[j, 0] = T.if_then_else(
                                        j == order,
                                        Jobs[color, bx, v],
                                        NeighborIds[
                                            window,
                                            T.int32(
                                                Slots[
                                                    step,
                                                    T.min(j - T.int32(j > order), 2),
                                                    v,
                                                ]
                                            ),
                                        ],
                                    )
                                    for k in T.unroll(3):
                                        x[j, k] = T.if_then_else(
                                            j == order,
                                            center[k, v, w],
                                            coords[
                                                T.int32(
                                                    Slots[
                                                        step,
                                                        T.min(
                                                            j - T.int32(j > order), 2
                                                        ),
                                                        v,
                                                    ]
                                                )
                                                * 3
                                                + k,
                                                w,
                                            ],
                                        )
                                for f in T.unroll(width):
                                    numbers[f, 0] = current_numeric[f, v, w]
                                if kind == 0:
                                    membrane(
                                        entry // 3,
                                        order,
                                        I,
                                        F,
                                        Q,
                                        F[layout[Field.dt]],
                                        ff,
                                        hh,
                                        prepared=True,
                                        static_layout=layout,
                                        bind_scalars=True,
                                        element_positions=(x,),
                                        record=(corners, numbers, 0, 0),
                                    )
                                elif kind == 1:
                                    bending(
                                        entry // 4,
                                        order,
                                        I,
                                        F,
                                        Q,
                                        F[layout[Field.dt]],
                                        ff,
                                        hh,
                                        prepared=True,
                                        contracted=True,
                                        compact=True,
                                        reuse_indices=True,
                                        static_layout=layout,
                                        bind_scalars=True,
                                        element_positions=(x,),
                                        record=(corners, numbers, 0, 0),
                                        stream_geometry=stream_geometry,
                                    )
                                else:
                                    tet(
                                        entry // 4,
                                        order,
                                        I,
                                        F,
                                        Q,
                                        F[layout[Field.dt]],
                                        ff,
                                        hh,
                                        compact=True,
                                        static_layout=layout,
                                        bind_scalars=True,
                                        element_positions=(x,),
                                        record=(corners, numbers, 0, 0),
                                    )
                            for k in T.unroll(3):
                                next_f[k, v, w] = ff[k]
                                for j in T.unroll(3):
                                    next_h[k, j, v, w] = hh[k, j]
                        T.copy(next_f, acc_f)
                        T.copy(next_h, acc_h)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    if enabled[v, w] != 0:
                        I = T.make_tensor(
                            AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                            (ni,),
                            "int32",
                            strides=(PACK,),
                        )
                        F = T.make_tensor(
                            AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                            (nf,),
                            "float32",
                            strides=(PACK,),
                        )
                        Q = T.make_tensor(
                            AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                            (n, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        L = T.make_tensor(
                            AllLam.access_ptr("rw", offset=wp * cap * 3 * PACK + w),
                            (cap, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        K = T.make_tensor(
                            AllKs.access_ptr("rw", offset=wp * cap * PACK + w),
                            (cap,),
                            "float32",
                            strides=(PACK,),
                        )
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        branches = T.alloc_local((4,), "int32")
                        for a in T.unroll(3):
                            ff[a] = 0.0
                            for b in T.unroll(3):
                                hh[a, b] = 0.0
                        for p in T.serial(
                            I[layout[Field.contact_offsets] + vertex],
                            I[layout[Field.contact_offsets] + vertex + 1],
                        ):
                            entry = T.alloc_var(
                                "int32", init=I[layout[Field.contact_inc] + p]
                            )
                            contact(
                                entry // 4,
                                entry % 4,
                                I,
                                F,
                                Q,
                                L,
                                K,
                                F[layout[Field.dt]],
                                ff,
                                hh,
                                branches,
                                static_layout=layout,
                            )
                        mass = T.alloc_var(
                            "float32", init=F[layout[Field.particle_mass] + vertex]
                        )
                        invdt2 = T.alloc_var(
                            "float32",
                            init=1.0 / (F[layout[Field.dt]] * F[layout[Field.dt]]),
                        )
                        for a in T.unroll(3):
                            ff[a] = acc_f[a, v, w] + (
                                (
                                    F[layout[Field.inertia] + 3 * vertex + a]
                                    - center[a, v, w]
                                )
                                * (mass * invdt2)
                                + ff[a]
                            )
                            for b in T.unroll(3):
                                hh[a, b] = (
                                    acc_h[a, b, v, w]
                                    + T.if_then_else(a == b, mass * invdt2, 0.0)
                                ) + hh[a, b]
                        det = T.alloc_var("float32", init=determinant(hh))
                        if T.abs(det) > 1e-8:
                            inv = T.alloc_var("float32", init=1.0 / det)
                            for k in T.unroll(3):
                                a, b = (k + 1) % 3, (k + 2) % 3
                                cof0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
                                cof1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
                                cof2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
                                AllD[wp, 3 * vertex + k, w] += (
                                    cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]
                                ) * inv
                    else:
                        for k in T.unroll(3):
                            AllD[wp, 3 * vertex + k, w] = 0.0

    return main
