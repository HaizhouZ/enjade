"""GPU preparation of exact joint static templates, outside the sweep loop."""

import tilelang.language.common as T
from .tile_backend import jit


@jit
def make_static_table_prepare(
    worlds: int, rows: int, spec: tuple, storage_pack: int = 8
):
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    packs = T.ceildiv(worlds, storage_pack)

    @T.prim_func
    def main(
        Representatives: T.Tensor((rows, 2), "int32"),
        MaterialIds: T.Tensor((packs, nt + ne + nz, storage_pack), id_dtype),
        PreparedMaterials: T.Tensor((packs, ct + ce + cz, storage_pack, 8), "float32"),
        Geometry: T.Tensor((packs, nt * 5 + ne * 2 + nz * 9, storage_pack), "float32"),
        Volumes: T.Tensor((packs, max(1, nz), storage_pack), "float32"),
        StaticTable: T.Tensor((packs, rows, 16, storage_pack), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 16), packs, threads=128) as (bx, wp):
            for v, w in T.Parallel(16, storage_pack):
                row = bx * 16 + v
                if row < rows and wp * storage_pack + w < worlds:
                    kind = Representatives[row, 0]
                    e = Representatives[row, 1]
                    for f in T.unroll(15):
                        StaticTable[wp, row, f, w] = 0.0
                    if kind == 0:
                        mid = T.int32(MaterialIds[wp, e, w])
                        for f in T.unroll(5):
                            StaticTable[wp, row, f, w] = PreparedMaterials[
                                wp, mid, w, f
                            ]
                        for f in T.unroll(4):
                            StaticTable[wp, row, 5 + f, w] = Geometry[wp, e * 4 + f, w]
                        StaticTable[wp, row, 9, w] = Geometry[wp, nt * 4 + e, w]
                    elif kind == 1:
                        mid = ct + T.int32(MaterialIds[wp, nt + e, w])
                        for f in T.unroll(2):
                            StaticTable[wp, row, f, w] = PreparedMaterials[
                                wp, mid, w, f
                            ]
                        StaticTable[wp, row, 2, w] = Geometry[wp, nt * 5 + e, w]
                        StaticTable[wp, row, 3, w] = Geometry[wp, nt * 5 + ne + e, w]
                    else:
                        mid = ct + ce + T.int32(MaterialIds[wp, nt + ne + e, w])
                        for f in T.unroll(5):
                            StaticTable[wp, row, f, w] = PreparedMaterials[
                                wp, mid, w, f
                            ]
                        for f in T.unroll(9):
                            StaticTable[wp, row, 5 + f, w] = Geometry[
                                wp, nt * 5 + ne * 2 + e * 9 + f, w
                            ]
                        StaticTable[wp, row, 14, w] = Volumes[wp, e, w]

    return main


@T.macro
def load_static_record(kind, e, row, wp, w, lane, Cached, Prior, Valid, numbers, spec):
    # One row index selects BOTH material and geometry. No global dictionary or
    # geometry loads here. Only element-specific deformation history is global.
    for f in T.unroll(2 if kind == 1 else 3):
        numbers[f, 0] = Cached[row, f, lane]
    if kind != 1:
        numbers[19, 0] = Cached[row, 3, lane]
        numbers[20, 0] = Cached[row, 4, lane]
    if kind == 0:
        for f in T.unroll(5):
            numbers[3 + f, 0] = Cached[row, 5 + f, lane]
        for f in T.unroll(3):
            numbers[8 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(3):
                numbers[8 + f, 0] = Prior[wp, e * 3 + f, w]
    elif kind == 1:
        numbers[2, 0] = Cached[row, 2, lane]
        numbers[3, 0] = Cached[row, 3, lane]
        numbers[4, 0] = 0.0
        numbers[5, 0] = 0.0
        if numbers[1, 0] > 0:
            numbers[4, 0] = Prior[wp, spec[0] * 3 + e, w]
            numbers[5, 0] = T.float32(Valid[wp, e, w])
    else:
        for f in T.unroll(10):
            numbers[3 + f, 0] = Cached[row, 5 + f, lane]
        for f in T.unroll(6):
            numbers[13 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(6):
                numbers[13 + f, 0] = Prior[wp, spec[0] * 3 + spec[1] + e * 6 + f, w]
