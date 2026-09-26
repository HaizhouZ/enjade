# ruff: noqa: E741
"""GPU-only contact branch audit at identical current input states."""

from .fields import Field
import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import contact
from .precompute_contact import compact_contact


@jit
def make_precompute_audit(n, ni, nf, cap, layout):
    @T.prim_func
    def main(
        AllI: T.Tensor((1, ni, 8), "int32"),
        AllF: T.Tensor((1, nf, 8), "float32"),
        AllQ: T.Tensor((1, n * 3, 8), "float32"),
        AllLam: T.Tensor((1, cap * 3, 8), "float32"),
        AllKs: T.Tensor((1, cap, 8), "float32"),
        ContactPrior: T.Tensor((1, cap * 3, 8), "float32"),
        Audit: T.Tensor((6,), "float32"),
    ):
        with T.Kernel(T.ceildiv(cap, 16)) as bx:
            for v, w in T.Parallel(16, 8):
                e = bx * 16 + v
                if e < cap:
                    I = T.make_tensor(
                        AllI.access_ptr("rw", offset=w), (ni,), "int32", strides=(8,)
                    )
                    F = T.make_tensor(
                        AllF.access_ptr("rw", offset=w), (nf,), "float32", strides=(8,)
                    )
                    Q = T.make_tensor(
                        AllQ.access_ptr("rw", offset=w),
                        (n, 3),
                        "float32",
                        strides=(24, 8),
                    )
                    L = T.make_tensor(
                        AllLam.access_ptr("rw", offset=w),
                        (cap, 3),
                        "float32",
                        strides=(24, 8),
                    )
                    K = T.make_tensor(
                        AllKs.access_ptr("rw", offset=w),
                        (cap,),
                        "float32",
                        strides=(8,),
                    )
                    P = T.make_tensor(
                        ContactPrior.access_ptr("rw", offset=w),
                        (cap * 3,),
                        "float32",
                        strides=(8,),
                    )
                    f0 = T.alloc_local((3,), "float32")
                    f1 = T.alloc_local((3,), "float32")
                    h0 = T.alloc_local((3, 3), "float32")
                    h1 = T.alloc_local((3, 3), "float32")
                    b0 = T.alloc_local((4,), "int32")
                    b1 = T.alloc_local((4,), "int32")
                    for j in T.unroll(3):
                        f0[j] = 0.0
                        f1[j] = 0.0
                        for k in T.unroll(3):
                            h0[j, k] = 0.0
                            h1[j, k] = 0.0
                    contact(
                        e,
                        0,
                        I,
                        F,
                        Q,
                        L,
                        K,
                        F[layout[Field.dt]],
                        f0,
                        h0,
                        b0,
                        static_layout=layout,
                    )
                    compact_contact(
                        e,
                        0,
                        I,
                        F,
                        Q,
                        L,
                        K,
                        F[layout[Field.dt]],
                        f1,
                        h1,
                        b1,
                        static_layout=layout,
                        prior=P,
                    )
                    for j in T.unroll(4):
                        T.atomic_add(Audit[j], T.float32(b0[j] != b1[j]))
                    for j in T.unroll(3):
                        T.atomic_max(Audit[4], T.abs(f0[j] - f1[j]))
                        for k in T.unroll(3):
                            T.atomic_max(Audit[5], T.abs(h0[j, k] - h1[j, k]))

    return main
