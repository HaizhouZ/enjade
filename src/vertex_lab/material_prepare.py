"""GPU-only independent material invariants, rebuilt when source values change."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import signed_floor
from .world_pack_plan import PACK


@jit
def make_material_prepare(worlds: int, spec: tuple, storage_pack: int = PACK):
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    ct, ce, cz = spec[3:6]
    count = ct + ce + cz
    packs = T.ceildiv(worlds, storage_pack)

    @T.prim_func
    def main(
        MaterialTable: T.Tensor((packs, ct * 3 + ce * 2 + cz * 3, storage_pack), "float32"),
        PreparedMaterials: T.Tensor((packs, count, storage_pack, 8), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, 4), packs) as (bx, wp):
            for v, w in T.Parallel(4, storage_pack):
                row = bx * 4 + v
                if row < count and wp * storage_pack + w < worlds:
                    for f in T.unroll(8):
                        PreparedMaterials[wp, row, w, f] = 0.0
                    source = T.alloc_var("int32", init=0)
                    if row < ct:
                        source = row * 3
                    elif row < ct + ce:
                        source = ct * 3 + (row - ct) * 2
                    else:
                        source = ct * 3 + ce * 2 + (row - ct - ce) * 3
                    mu = T.alloc_var("float32", init=MaterialTable[wp, source, w])
                    lam = T.alloc_var("float32", init=MaterialTable[wp, source + 1, w])
                    PreparedMaterials[wp, row, w, 0] = mu
                    PreparedMaterials[wp, row, w, 1] = lam
                    if row < ct or row >= ct + ce:
                        PreparedMaterials[wp, row, w, 2] = MaterialTable[
                            wp, source + 2, w
                        ]
                        ln = T.alloc_var("float32", init=lam + mu)
                        PreparedMaterials[wp, row, w, 3] = ln
                        PreparedMaterials[wp, row, w, 4] = 1.0 + mu / signed_floor(ln)

    return main
