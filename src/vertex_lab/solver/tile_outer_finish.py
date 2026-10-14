# ruff: noqa: E741
"""World-owned plane/mesh AL completion, with one resident geometry load."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.solver.tile_vertex_complete import complete_plane_point
from vertex_lab.contact.tile_contact_slots import finish_slot_point


from vertex_lab.aot.kernel_api import (
    make_outer_finish as make_outer_finish,
)


def outer_finish_program(threads, analytic=False):
    worlds, n, ni, nf, cap, planes = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap", "planes")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        PlaneState: T.Tensor((planes, n, 8 if analytic else 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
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
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            Positions = T.alloc_shared((1, n, 3), "float32")
            Live = T.alloc_fragment((threads,), "int32")
            Total = T.alloc_fragment((1,), "int32")
            for v in T.Parallel(threads):
                Live[v] = 0
                if v < n:
                    if v == 0:
                        if Error[0] != 0:
                            T.atomic_or(Status[w, 2], 2)
                        Degrees[w, n] = 0
                    position = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        position[k] = Q[w, v, k]
                        Positions[0, v, k] = position[k]
                    Factors[w, v] = 1.0
                    live = T.alloc_local((1,), "int32")
                    complete_plane_point(
                        I,
                        F,
                        PlaneState,
                        Active,
                        Depth,
                        Table,
                        PreviousNormals,
                        Status,
                        layout,
                        "dual",
                        planes,
                        position,
                        v,
                        w,
                        live,
                        BodyPose if analytic else None,
                        BodyPrior if analytic else None,
                    )
                    Live[v] = live[0]
                    for k in T.unroll(3):
                        F[w, layout[Field.reference] + 3 * v + k] = position[k]
                        D[w, v, k] = 0.0
                    Degrees[w, v] = 0
                    Cursor[w, v] = 0
                    I[w, layout[Field.dat_mask] + v] = 0
                    for k in T.unroll(6):
                        H[0, v, k, w] = 0.0
            T.reduce_sum(Live, Total, dim=0)
            for once in T.Parallel(1):
                PlaneCounts[w] = Total[0]
                Control[w, 1] = T.min(Status[w, 1], cap)
            T.sync_threads()
            for step in T.serial(T.ceildiv(T.min(Status[w, 1], cap), threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min(Status[w, 1], cap):
                        finish_slot_point(
                            F,
                            Positions,
                            Status,
                            Settings,
                            Ids,
                            Weights,
                            Data,
                            State,
                            Rows,
                            Previous,
                            layout,
                            w,
                            row,
                            0,
                            pose=BodyPose if analytic else None,
                        )

    return main
