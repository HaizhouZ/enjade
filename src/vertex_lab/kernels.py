"""TileLang owns color loops, work distribution, barriers and fused execution.

Native inline expressions are shared across split/fused variants. Dynamic
contact/candidate work counts are read from device data, not Python constants.
"""

from pathlib import Path
import tilelang
import tilelang.language as T

SOURCE = Path(__file__).with_name("numerics.cuh").read_text()


@tilelang.jit(compile_flags=["--fmad=true", "-lineinfo"])
def make_kernel(
    n: int,
    mode: int,
    blocks: int,
    threads: int,
    lanes: int,
    source: str,
    sparse: bool = False,
    dat_width: int = 0,
    striped: bool = False,
):
    # mode 5: one color fused; mode 6: DAT + apply only. No final barrier
    # is required for either: kernel completion publishes the final writes.
    width = dat_width or threads
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        Ts: T.Tensor((n,), "float32"),
        Lam: T.Tensor((nk, 3), "float32"),
        Ks: T.Tensor((nk,), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            T.import_source(source)
            tx = T.get_thread_binding()
            rank = bx * threads + tx
            for ci in T.serial(I[1] if mode == 4 or mode == 7 else 1):
                c = ci if mode == 4 or mode == 7 else color
                if mode == 0 or mode == 4 or mode == 5 or mode == 7:
                    for j in T.serial(
                        T.ceildiv(I[24] if sparse else n, blocks * threads)
                    ):
                        index = j * blocks * threads + rank
                        if index < (I[24] if sparse else n):
                            i = I[I[23] + index] if sparse else index
                            Ts[i] = 1.0
                    for j in T.serial(
                        T.ceildiv(
                            I[I[6] + c + 1] - I[I[6] + c], blocks * threads // lanes
                        )
                    ):
                        index = (
                            I[I[6] + c]
                            + j * (blocks * threads // lanes)
                            + (
                                (tx // 32 * blocks + bx) * (32 // lanes)
                                + (tx % 32) // lanes
                                if striped
                                else rank // lanes
                            )
                        )
                        if index < I[I[6] + c + 1]:
                            v = I[I[7] + index]
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "vl::local_solve",
                                    v,
                                    I.access_ptr("r"),
                                    F.access_ptr("r"),
                                    Q.access_ptr("rw"),
                                    D.access_ptr("rw"),
                                    Lam.access_ptr("rw"),
                                    Ks.access_ptr("rw"),
                                    lanes,
                                )
                            )
                if mode == 4 or mode == 5 or mode == 7:
                    T.sync_grid()
                if mode == 7 or mode == 8:
                    if bx == 0:
                        for j in T.serial(T.ceildiv(I[2], threads)):
                            index = j * threads + tx
                            if index < I[2]:
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "vl::candidate",
                                        index,
                                        I.access_ptr("r"),
                                        F.access_ptr("r"),
                                        D.access_ptr("rw"),
                                        Ts.access_ptr("rw"),
                                    )
                                )
                        T.sync_threads()
                        for j in T.serial(T.ceildiv(I[24], threads)):
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "vl::apply_dat_vertex",
                                    j * threads + tx,
                                    I.access_ptr("r"),
                                    F.access_ptr("r"),
                                    Q.access_ptr("rw"),
                                    D.access_ptr("rw"),
                                    Ts.access_ptr("r"),
                                )
                            )
                    for j in T.serial(T.ceildiv(n, blocks * threads)):
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "vl::apply_non_candidate",
                                j * blocks * threads + rank,
                                c,
                                I.access_ptr("r"),
                                F.access_ptr("r"),
                                Q.access_ptr("rw"),
                                D.access_ptr("rw"),
                            )
                        )
                if mode == 1 or mode == 4 or mode == 5 or mode == 6:
                    for j in T.serial(T.ceildiv(I[2], blocks * width)):
                        index = j * blocks * width + bx * width + tx
                        if tx < width and index < I[2]:
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "vl::candidate",
                                    index,
                                    I.access_ptr("r"),
                                    F.access_ptr("r"),
                                    D.access_ptr("rw"),
                                    Ts.access_ptr("rw"),
                                )
                            )
                if mode == 4 or mode == 5 or mode == 6:
                    T.sync_grid()
                if mode == 2 or mode == 4 or mode == 5 or mode == 6:
                    if sparse:
                        for j in T.serial(T.ceildiv(n, blocks * threads)):
                            index = j * blocks * threads + rank
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "vl::apply_sparse",
                                    index,
                                    c,
                                    I.access_ptr("r"),
                                    F.access_ptr("r"),
                                    Q.access_ptr("rw"),
                                    D.access_ptr("rw"),
                                    Ts.access_ptr("r"),
                                )
                            )
                    else:
                        for j in T.serial(T.ceildiv(n, blocks * threads)):
                            i = j * blocks * threads + rank
                            if i < n:
                                for k in T.unroll(3):
                                    d = D[i, k] * Ts[i]
                                    D[i, k] = d
                                    Q[i, k] = F[I[35] + 3 * i + k] + d
                if mode == 4 or mode == 7:
                    T.sync_grid()
            if mode == 3 or mode == 4 or mode == 7:
                for j in T.serial(T.ceildiv(I[3], blocks * threads)):
                    index = j * blocks * threads + rank
                    if index < I[3]:
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "vl::dual",
                                index,
                                I.access_ptr("r"),
                                F.access_ptr("r"),
                                Q.access_ptr("rw"),
                                Lam.access_ptr("rw"),
                                Ks.access_ptr("rw"),
                            )
                        )

    return main


def compile_kernels(n, blocks=24, threads=32, lanes=1, sparse=False, dat_width=0):
    assert lanes in (1, 2, 4, 8, 16, 32) and threads % 32 == 0
    assert dat_width == 0 or (0 < dat_width <= threads)
    return [
        make_kernel(n, mode, blocks, threads, lanes, SOURCE, sparse, dat_width)
        for mode in range(7)
    ]


@tilelang.jit(compile_flags=["--fmad=true", "-lineinfo"])
def make_membership(n: int, source: str):
    """Rebuild candidate endpoint mask/list on GPU, once per candidate refresh."""
    ni = T.dynamic("ni")

    @T.prim_func
    def main(I: T.Tensor((ni,), "int32")):
        with T.Kernel(1, threads=256):
            T.import_source(source)
            tx = T.get_thread_binding()
            mask = T.alloc_shared((n,), "int32")
            for j in T.serial(T.ceildiv(n, 256)):
                v = j * 256 + tx
                if v < n:
                    mask[v] = 0
            T.sync_threads()
            for j in T.serial(T.ceildiv(I[2], 256)):
                T.evaluate(
                    T.call_extern(
                        "handle",
                        "vl::mark_candidate",
                        j * 256 + tx,
                        I.access_ptr("r"),
                        mask.access_ptr("rw"),
                    )
                )
            T.sync_threads()
            if tx == 0:
                I[24] = 0
            T.sync_threads()
            for j in T.serial(T.ceildiv(n, 256)):
                T.evaluate(
                    T.call_extern(
                        "handle",
                        "vl::emit_member",
                        j * 256 + tx,
                        n,
                        mask.access_ptr("r"),
                        I.access_ptr("rw"),
                    )
                )

    return main
