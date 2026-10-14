# ruff: noqa: E741
"""State transitions for dual-state local PCG; no material/solver arithmetic."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.model.tile_body_dat import curve_fraction


from vertex_lab.aot.kernel_api import (
    make_dual_state as make_dual_state,
)


@T.macro
def dual_state_point(
    I,
    F,
    Q,
    D,
    Factors,
    Q32,
    Trial,
    Anchor,
    Target,
    Velocity,
    Status,
    Diagnostic,
    PlaneTable,
    layout,
    mode,
    planes,
    v,
    w,
):
    valid = T.alloc_var("bool", init=Status[w, 2] == 0)
    if mode == "anchor_accept":
        if (
            valid
            and (
                layout[Field.collision_vertex_mask] == 0
                or I[w, layout[Field.collision_vertex_mask] + v] != 0
            )
            and (layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count])
        ):
            # Intersect analytic half-spaces with the mesh DAT
            # fraction before the same endpoint publication.
            for plane in T.serial(planes):
                budget = T.alloc_var(
                    "float64", init=-T.float64(PlaneTable[w, plane, 7])
                )
                closing = T.alloc_var("float64", init=0)
                for k in T.unroll(3):
                    normal = T.float64(PlaneTable[w, plane, k])
                    budget += normal * T.float64(
                        F[w, layout[Field.reference] + 3 * v + k]
                    )
                    closing -= normal * T.float64(D[w, v, k])
                fraction = T.alloc_local((1,), "float32")
                curve_fraction(
                    T.float32(closing),
                    0.0,
                    T.float32(budget),
                    F[w, layout[Field.dat_gamma]],
                    fraction,
                )
                Factors[w, v] = T.min(Factors[w, v], fraction[0])
    if mode == "trial_step":
        # Every block sees the same completed PCG diagnostics.
        # Do not rely on one block's status write to gate others.
        valid = (
            valid
            and Diagnostic[w, 0] == 0
            and Diagnostic[w, 1] == 0
            and Diagnostic[w, 2] == 0
        )
        if v == 0 and (
            Diagnostic[w, 0] != 0 or Diagnostic[w, 1] != 0 or Diagnostic[w, 2] != 0
        ):
            T.atomic_or(Status[w, 2], 16)
    packed = T.alloc_local((4,), "float32")
    for k in T.unroll(3):
        value = T.alloc_var("float32", init=Q[w, v, k])
        if mode == "trial_step":
            if valid:
                value = Trial[w, v, k] + D[w, v, k]
                if (
                    I[w, layout[Field.particle_flags] + v] & 1 == 0
                    or F[w, layout[Field.particle_mass] + v] == 0
                ):
                    value = Target[w, v, k]
                Trial[w, v, k] = value
        elif mode == "trial_bind":
            value = Trial[w, v, k]
        elif mode == "anchor_bind" or mode == "commit":
            value = Anchor[w, v, k]
        elif mode == "anchor_accept":
            value = Anchor[w, v, k]
            if valid and (
                layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count]
            ):
                value = T.ieee_fmaf(
                    D[w, v, k],
                    Factors[w, v],
                    F[w, layout[Field.reference] + 3 * v + k],
                )
                Anchor[w, v, k] = value
        Q[w, v, k] = value
        if mode in ("trial_bind", "commit"):
            packed[k] = value
        F[w, layout[Field.reference] + 3 * v + k] = value
        D[w, v, k] = 0.0
        if mode == "anchor_bind":
            D[w, v, k] = Trial[w, v, k] - value
        if mode == "commit":
            Velocity[w, v, k] = (value - F[w, layout[Field.old_q] + 3 * v + k]) / F[
                w, layout[Field.dt]
            ]
        if T.reinterpret(value, "uint32") & T.uint32(0x7F800000) == T.uint32(
            0x7F800000
        ):
            T.atomic_or(Status[w, 2], 2)
    Factors[w, v] = 1.0
    if mode in ("trial_bind", "commit"):
        packed[3] = 0.0
        for k in T.vectorized(4):
            Q32[v, w, k] = packed[k]


def dual_state_program(mode, tile=128):
    worlds, n, ni, nf, plane_storage = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "plane_storage")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Trial: T.Tensor((worlds, n, 3), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Target: T.Tensor((worlds, n, 3), "float32"),
        Velocity: T.Tensor((worlds, n, 3), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        PlaneTable: T.Tensor((worlds, plane_storage, 22), "float32"),
        planes: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n, tile), worlds) as (block, w):
            for lane in T.Parallel(tile):
                v = block * tile + lane
                if v < n:
                    dual_state_point(
                        I,
                        F,
                        Q,
                        D,
                        Factors,
                        Q32,
                        Trial,
                        Anchor,
                        Target,
                        Velocity,
                        Status,
                        Diagnostic,
                        PlaneTable,
                        layout,
                        mode,
                        planes,
                        v,
                        w,
                    )

    return main
