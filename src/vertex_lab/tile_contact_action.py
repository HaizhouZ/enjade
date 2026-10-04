"""Reuse consumed force channels for one per-slot coupled contact action."""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_backend import jit
from .tile_body_math import point_direction
from .precompute_math import sym_index


@jit
def make_contact_action(worlds, n, soft_n, bodies, ni, cap, layout):
    size = soft_n + 2 * bodies
    jobs = max(1, 128 // worlds)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactCounts: T.Tensor((worlds, 3), "int32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
    ):
        with T.Kernel(jobs, worlds, threads=128) as (bx, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * n * 3), (n, 3), "float32"
            )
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
                                    bodies,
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
