# ruff: noqa: E741
"""Complete-key hash indexing without backend-specific compare-and-swap."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_contact import dual


@T.macro
def hash_slot(Keys, row, size):
    return T.int32(
        (
            T.uint32(Keys[row, 0]) * T.uint32(73856093)
            ^ T.uint32(Keys[row, 1]) * T.uint32(19349663)
            ^ T.uint32(Keys[row, 2]) * T.uint32(83492791)
        )
        & T.uint32(size - 1)
    )


@jit
def make_history_index(cap: int, size: int, tile: int = 128, worlds: int = 1):
    @T.prim_func
    def main(
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllCount: T.Tensor((worlds * (1),), "int32"),
        AllTable: T.Tensor((worlds * (size),), "int32"),
        AllStatus: T.Tensor((worlds * (3),), "int32"),
    ):
        with T.Kernel(T.ceildiv(cap, tile), worlds) as (bx, world):
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * (1)), (1,), "int32"
            )
            Table = T.make_tensor(
                AllTable.access_ptr("rw", offset=world * (size)), (size,), "int32"
            )
            Status = T.make_tensor(
                AllStatus.access_ptr("rw", offset=world * (3)), (3,), "int32"
            )
            for j in T.Parallel(tile):
                row = T.alloc_var("int32", init=bx * tile + j)
                if row < Count[0]:
                    value = T.alloc_var("int32", init=row)
                    slot = T.alloc_var("int32", init=hash_slot(Keys, row, size))
                    steps = T.alloc_var("int32", init=0)
                    while value < cap and steps < size:
                        previous = T.alloc_var(
                            "int32",
                            init=T.atomic_min(Table[slot], value, return_prev=True),
                        )
                        value = T.max(value, previous)
                        slot = (slot + 1) & (size - 1)
                        steps += 1
                    if value < cap:
                        T.atomic_or(Status[2], 1)

    return main


@jit
def make_snapshot(
    ni: int,
    nf: int,
    cap: int,
    size: int,
    tile: int = 256,
    worlds: int = 1,
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllK: T.Tensor((worlds * (cap),), "float32"),
        AllOldKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllOldNormals: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldK: T.Tensor((worlds * (cap),), "float32"),
        AllOldCount: T.Tensor((worlds * (1),), "int32"),
        AllTable: T.Tensor((worlds * (size),), "int32"),
    ):
        with T.Kernel(T.ceildiv(max(size, cap * 3), tile), worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            K = T.make_tensor(
                AllK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            OldKeys = T.make_tensor(
                AllOldKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            OldNormals = T.make_tensor(
                AllOldNormals.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldLam = T.make_tensor(
                AllOldLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldK = T.make_tensor(
                AllOldK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            OldCount = T.make_tensor(
                AllOldCount.access_ptr("rw", offset=world * (1)), (1,), "int32"
            )
            Table = T.make_tensor(
                AllTable.access_ptr("rw", offset=world * (size)), (size,), "int32"
            )
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < size:
                    Table[index] = cap
                if index == 0:
                    OldCount[0] = I[Field.contact_count]
                if index < cap:
                    OldK[index] = K[index]
                if index < cap * 3:
                    row = index // 3
                    k = index % 3
                    OldKeys[row, k] = Keys[row, k]
                    OldNormals[row, k] = F[I[Field.contact_normals] + index]
                    OldLam[row, k] = Lam[row, k]

    return main


@jit
def make_finish_sweep(
    n: int,
    ni: int,
    nf: int,
    cap: int,
    size: int,
    tile: int = 128,
    worlds: int = 1,
):
    jobs = T.ceildiv(n, tile)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllD: T.Tensor((worlds * n, 3), "float32"),
        AllFactors: T.Tensor((worlds * n,), "float32"),
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllK: T.Tensor((worlds * (cap),), "float32"),
        AllOldKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllOldNormals: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldK: T.Tensor((worlds * (cap),), "float32"),
        AllOldCount: T.Tensor((worlds * (1),), "int32"),
        AllTable: T.Tensor((worlds * (size),), "int32"),
        reference: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            K = T.make_tensor(
                AllK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            OldKeys = T.make_tensor(
                AllOldKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            OldNormals = T.make_tensor(
                AllOldNormals.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldLam = T.make_tensor(
                AllOldLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldK = T.make_tensor(
                AllOldK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            OldCount = T.make_tensor(
                AllOldCount.access_ptr("rw", offset=world * (1)), (1,), "int32"
            )
            Table = T.make_tensor(
                AllTable.access_ptr("rw", offset=world * (size)), (size,), "int32"
            )
            if reference != 0:
                for j in T.Parallel(tile):
                    v = bx * tile + j
                    if v < n:
                        AllFactors[world * n + v] = 1.0
                        for k in T.unroll(3):
                            F[I[Field.reference] + v * 3 + k] = Q[v, k]
                            AllD[world * n + v, k] = 0.0
            for step in T.serial(T.ceildiv(size, jobs * tile)):
                for j in T.Parallel(tile):
                    index = (step * jobs + bx) * tile + j
                    if index < size:
                        Table[index] = cap
            if bx == 0:
                OldCount[0] = I[Field.contact_count]
            for step in T.serial(T.ceildiv(I[Field.contact_count], jobs * tile)):
                for j in T.Parallel(tile):
                    row = (step * jobs + bx) * tile + j
                    if row < I[Field.contact_count]:
                        dual(row, I, F, Q, Lam, K)
                        OldK[row] = K[row]
                        for k in T.unroll(3):
                            OldKeys[row, k] = Keys[row, k]
                            OldNormals[row, k] = F[
                                I[Field.contact_normals] + row * 3 + k
                            ]
                            OldLam[row, k] = Lam[row, k]

    return main
