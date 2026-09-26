"""GPU table preparation and original material input decode with FP16 geometry."""

import tilelang.language.common as T
from .tile_backend import jit


@jit
def make_small_table_prepare(
    worlds: int, grows: int, mrows: int, spec: tuple, stage: str, storage_pack: int = 8
):
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    ng = nt * 5 + ne * 2 + nz * 9
    packs = T.ceildiv(worlds, storage_pack)
    work = ng if stage == "round" else max(grows, mrows)

    @T.prim_func
    def main(
        GeometryReps: T.Tensor((grows, 2), "int32"),
        MaterialReps: T.Tensor((mrows, 2), "int32"),
        MaterialIds: T.Tensor((packs, nt + ne + nz, storage_pack), id_dtype),
        PreparedMaterials: T.Tensor((packs, ct + ce + cz, storage_pack, 8), "float32"),
        Geometry: T.Tensor((packs, ng, storage_pack), "float32"),
        GeometryTable: T.Tensor((packs, grows, 16, storage_pack), "float16"),
        MaterialTemplates: T.Tensor((packs, mrows, 8, storage_pack), "float32"),
    ):
        with T.Kernel(T.ceildiv(work, 16), packs, threads=128) as (bx, wp):
            for v, w in T.Parallel(16, storage_pack):
                row = bx * 16 + v
                if wp * storage_pack + w < worlds:
                    if stage == "round":
                        if row < ng:
                            scale = T.alloc_var("float32", init=spec[11])
                            if row < nt * 4:
                                scale = spec[7]
                            elif row < nt * 5:
                                scale = spec[8]
                            elif row < nt * 5 + ne:
                                scale = spec[9]
                            elif row < nt * 5 + ne * 2:
                                scale = spec[10]
                            Geometry[wp, row, w] = (
                                T.float32(T.float16(Geometry[wp, row, w] / scale))
                                * scale
                            )
                    else:
                        if row < grows:
                            kind = GeometryReps[row, 0]
                            e = GeometryReps[row, 1]
                            if kind == 0:
                                for f in T.unroll(4):
                                    GeometryTable[wp, row, f, w] = T.float16(
                                        Geometry[wp, e * 4 + f, w] / spec[7]
                                    )
                                GeometryTable[wp, row, 4, w] = T.float16(
                                    Geometry[wp, nt * 4 + e, w] / spec[8]
                                )
                            elif kind == 1:
                                GeometryTable[wp, row, 0, w] = T.float16(
                                    Geometry[wp, nt * 5 + e, w] / spec[9]
                                )
                                GeometryTable[wp, row, 1, w] = T.float16(
                                    Geometry[wp, nt * 5 + ne + e, w] / spec[10]
                                )
                            else:
                                for f in T.unroll(9):
                                    GeometryTable[wp, row, f, w] = T.float16(
                                        Geometry[wp, nt * 5 + ne * 2 + e * 9 + f, w]
                                        / spec[11]
                                    )
                        if row < mrows:
                            mkind = MaterialReps[row, 0]
                            me = MaterialReps[row, 1]
                            offset = T.alloc_var("int32", init=0)
                            base = T.alloc_var("int32", init=0)
                            if mkind == 1:
                                offset = nt
                                base = ct
                            elif mkind == 2:
                                offset = nt + ne
                                base = ct + ce
                            mid = base + T.int32(MaterialIds[wp, offset + me, w])
                            for f in T.unroll(5):
                                MaterialTemplates[wp, row, f, w] = PreparedMaterials[
                                    wp, mid, w, f
                                ]

    return main


@T.macro
def load_small_record(
    kind,
    e,
    code,
    wp,
    w,
    lane,
    Geo,
    Mat,
    Prior,
    Valid,
    Volumes,
    numbers,
    spec,
    dynamic=None,
):
    grow = code & 63
    mrow = code >> 6
    for f in T.unroll(2 if kind == 1 else 3):
        numbers[f, 0] = Mat[mrow, f, lane]
    if kind != 1:
        numbers[19, 0] = Mat[mrow, 3, lane]
        numbers[20, 0] = Mat[mrow, 4, lane]
    if kind == 0:
        for f in T.unroll(5):
            numbers[3 + f, 0] = T.float32(Geo[grow, f, lane]) * (
                spec[7] if f < 4 else spec[8]
            )
        for f in T.unroll(3):
            numbers[8 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(3):
                numbers[8 + f, 0] = (
                    Prior[wp, e * 3 + f, w] if dynamic is None else dynamic[12 + f]
                )
    elif kind == 1:
        numbers[2, 0] = T.float32(Geo[grow, 0, lane]) * spec[9]
        numbers[3, 0] = T.float32(Geo[grow, 1, lane]) * spec[10]
        numbers[4, 0] = 0.0
        numbers[5, 0] = 0.0
        if numbers[1, 0] > 0:
            numbers[4, 0] = (
                Prior[wp, spec[0] * 3 + e, w] if dynamic is None else dynamic[12]
            )
            numbers[5, 0] = (
                T.float32(Valid[wp, e, w]) if dynamic is None else dynamic[18]
            )
    else:
        for f in T.unroll(9):
            numbers[3 + f, 0] = T.float32(Geo[grow, f, lane]) * spec[11]
        numbers[12, 0] = Volumes[wp, e, w] if dynamic is None else dynamic[18]
        for f in T.unroll(6):
            numbers[13 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(6):
                numbers[13 + f, 0] = (
                    Prior[wp, spec[0] * 3 + spec[1] + e * 6 + f, w]
                    if dynamic is None
                    else dynamic[12 + f]
                )
