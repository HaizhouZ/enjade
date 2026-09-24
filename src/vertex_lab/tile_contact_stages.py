# ruff: noqa: E741
"""Separate TileLang DAT/apply/dual dispatches with no cooperative barrier."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_contact import candidate, dual
from .fields import Field


@jit
def make_contact_stage(n: int, stage: str, block: int = 256):
    assert stage in ("dat", "apply", "dual")
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        Factors: T.Tensor((n,), "float32"),
        Lam: T.Tensor((nk, 3), "float32"),
        Ks: T.Tensor((nk,), "float32"),
        color: T.int32,
    ):
        # A fixed logical tile; the language chooses the default thread count.
        with T.Kernel(T.ceildiv(n * 3, block)) as bx:
            if stage == "apply":
                for i in T.Parallel(block):
                    index = bx * block + i
                    if index < n * 3:
                        v = index // 3
                        k = index % 3
                        delta = D[v, k] * Factors[v]
                        D[v, k] = delta
                        Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
            else:
                for wave in T.serial(
                    T.ceildiv(
                        I[Field.candidate_count]
                        if stage == "dat"
                        else I[Field.contact_count],
                        T.ceildiv(n * 3, block) * block,
                    )
                ):
                    for i in T.Parallel(block):
                        e = T.alloc_var(
                            "int32",
                            init=(wave * T.ceildiv(n * 3, block) + bx) * block + i,
                        )
                        if stage == "dat":
                            if e < I[Field.candidate_count]:
                                candidate(e, I, F, D, Factors)
                        else:
                            if e < I[Field.contact_count]:
                                dual(e, I, F, Q, Lam, Ks)

    return main
