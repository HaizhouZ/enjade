"""Explicit pressure-dependent sand relaxation of the elastic particle history."""

import tilelang.language.common as T
from vertex_lab.common.tile_math import determinant
from vertex_lab.model.tile_mpm_lite import eig3


from vertex_lab.aot.kernel_api import (
    make_relax as make_relax,
)


def relax_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        F: T.Tensor((n, 9), "float32"),
        Jp: T.Tensor((n,), "float32"),
        Status: T.Tensor((1,), "int32"),
        mu: T.float32,
        lam: T.float32,
        alpha: T.float32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    f = T.alloc_local((3, 3), "float32")
                    B = T.alloc_local((3, 3), "float32")
                    U = T.alloc_local((3, 3), "float32")
                    e = T.alloc_local((3,), "float32")
                    tau = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = F[p, 3 * i + j]
                    J = determinant(f)
                    if J > 0 and J < 1e10:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                B[i, j] = 0
                                for k in T.unroll(3):
                                    B[i, j] += f[i, k] * f[j, k]
                        eig3(B, U)
                        mean = T.log(J) / 3
                        for i in T.unroll(3):
                            e[i] = 0.5 * T.log(T.max(B[i, i], 1e-20))
                        lo = T.alloc_var("float32", init=0)
                        hi = T.alloc_var("float32", init=1)
                        a = T.alloc_var("float32", init=0)
                        if mean < 0:
                            for it in T.serial(25):
                                a = T.if_then_else(it == 0, 1.0, 0.5 * (lo + hi))
                                for i in T.unroll(3):
                                    tau[i] = (
                                        mu * (T.exp(2 * (mean + a * (e[i] - mean))) - 1)
                                        + lam * 3 * mean
                                    )
                                tm = (tau[0] + tau[1] + tau[2]) / 3
                                norm = T.sqrt(
                                    (tau[0] - tm) * (tau[0] - tm)
                                    + (tau[1] - tm) * (tau[1] - tm)
                                    + (tau[2] - tm) * (tau[2] - tm)
                                )
                                if norm + alpha * 3 * tm <= 0:
                                    lo = a
                                else:
                                    hi = a
                            a = lo
                        else:
                            a = 0
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                value = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    scale = T.exp(
                                        T.if_then_else(
                                            mean < 0, mean + a * (e[k] - mean), 0.0
                                        )
                                        - e[k]
                                    )
                                    for row in T.unroll(3):
                                        value += U[i, k] * scale * U[row, k] * f[row, j]
                                F[p, 3 * i + j] = value
                        if mean >= 0:
                            Jp[p] *= J
                    else:
                        T.atomic_or(Status[0], 4)

    return main
