"""Scene-independent per-slot coupled contact action (soft and rigid)."""

# ruff: noqa: E741
import tilelang.language as T
from vertex_lab.tile_body_math import point_direction
from vertex_lab.precompute_math import sym_index
from vertex_lab.fields import Field


from vertex_lab.kernel_api import (
    make_contact_action as make_contact_action,
)


def contact_action_program(witnesses=False):
    if witnesses:
        raise ValueError("Only the native triangle contact ABI is supported")
    worlds, ni, q3, bodies, cap, size = (
        T.dynamic(s) for s in ("worlds", "ni", "q3", "bodies", "cap", "size")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllQ: T.Tensor((worlds, q3), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactCounts: T.Tensor((worlds, 3), "int32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        jobs: T.int32,
    ):
        with T.Kernel(jobs, worlds, threads=128) as (bx, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * q3), (q3 // 3, 3), "float32"
            )
            layout = I
            soft_n = I[Field.soft_vertex_count]
            for step in T.serial(
                T.ceildiv(T.min(ContactCounts[w, 1], cap), jobs * 128)
            ):
                for lane in T.Parallel(128):
                    row = (step * jobs + bx) * 128 + lane
                    if row < T.min(ContactCounts[w, 1], cap):
                        slot = SlotRows[w, row]
                        relative = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            relative[k] = 0
                        for h in T.unroll(4):
                            vertex = SlotIds[w, h, slot]
                            if vertex >= 0:
                                p = T.alloc_local((3,), "float32")
                                point_direction(
                                    vertex,
                                    I,
                                    layout,
                                    Q,
                                    BodyPose,
                                    PcgDirection,
                                    w,
                                    soft_n,
                                    I[Field.body_count],
                                    p,
                                )
                                for k in T.unroll(3):
                                    relative[k] += SlotWeights[w, h, slot] * p[k]
                        for i in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for j in T.unroll(3):
                                value += (
                                    T.float32(i == j) * ContactResponse[w, 3, slot]
                                    + ContactResponse[w, 4, slot]
                                    * ContactData[w, 6 + sym_index(i, j, 3), slot]
                                ) * relative[j]
                            ContactResponse[w, i, slot] = value

    return main
