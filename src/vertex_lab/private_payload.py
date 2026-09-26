"""Private per-channel dynamic input request at a material arithmetic cutpoint."""

import tilelang.language.common as T


@T.macro
def request_payload(state):
    (
        kind,
        meta,
        wp,
        w,
        lane,
        AllQ,
        Prior,
        Valid,
        Volumes,
        Mat,
        data,
        issued,
        spec,
        enable,
    ) = state
    issued[0] = 1
    if enable and meta[0] >= 0:
        e = T.alloc_var("int32", init=meta[0])
        order = T.alloc_var("int32", init=meta[1])
        row = T.alloc_var("int32", init=meta[2] >> 6)
        if kind != 1 or (meta[3] >= 0 and meta[4] >= 0):
            for j in T.unroll(3 if kind == 0 else 4):
                if j != order:
                    vertex = T.alloc_var("int32", init=meta[3 + j])
                    for k in T.unroll(3):
                        data[3 * j + k] = AllQ[wp, 3 * vertex + k, w]
        for k in T.unroll(6):
            data[12 + k] = 0.0
        data[18] = 0.0
        if kind == 0:
            if Mat[row, 2, lane] > 0:
                for k in T.unroll(3):
                    data[12 + k] = Prior[wp, e * 3 + k, w]
        elif kind == 1:
            if Mat[row, 1, lane] > 0:
                data[12] = Prior[wp, spec[0] * 3 + e, w]
                data[18] = T.float32(Valid[wp, e, w])
        else:
            data[18] = Volumes[wp, e, w]
            if Mat[row, 2, lane] > 0:
                for k in T.unroll(6):
                    data[12 + k] = Prior[wp, spec[0] * 3 + spec[1] + e * 6 + k, w]
