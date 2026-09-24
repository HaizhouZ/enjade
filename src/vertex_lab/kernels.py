"""TileLang owns color loops, work distribution, barriers and fused execution.

Native inline expressions are shared across split/fused variants. Dynamic
contact/candidate work counts are read from device data, not Python constants.
"""

from pathlib import Path
import tilelang
import tilelang.language as T

SOURCE = Path(__file__).with_name("numerics.cuh").read_text()


@tilelang.jit(compile_flags=["--fmad=true", "-lineinfo"])
def make_kernel(n: int, mode: int, blocks: int, threads: int, lanes: int, source: str):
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
            for ci in T.serial(I[1] if mode == 4 else 1):
                c = ci if mode == 4 else color
                if mode == 0 or mode == 4:
                    for j in T.serial(T.ceildiv(n, blocks * threads)):
                        i = j * blocks * threads + rank
                        if i < n:
                            Ts[i] = 1.0
                    for j in T.serial(
                        T.ceildiv(
                            I[I[6] + c + 1] - I[I[6] + c], blocks * threads // lanes
                        )
                    ):
                        index = (
                            I[I[6] + c]
                            + j * (blocks * threads // lanes)
                            + rank // lanes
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
                if mode == 4:
                    T.sync_grid()
                if mode == 1 or mode == 4:
                    for j in T.serial(T.ceildiv(I[2], blocks * threads)):
                        index = j * blocks * threads + rank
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
                if mode == 4:
                    T.sync_grid()
                if mode == 2 or mode == 4:
                    for j in T.serial(T.ceildiv(n, blocks * threads)):
                        i = j * blocks * threads + rank
                        if i < n:
                            for k in T.unroll(3):
                                d = D[i, k] * Ts[i]
                                D[i, k] = d
                                Q[i, k] = F[I[35] + 3 * i + k] + d
                if mode == 4:
                    T.sync_grid()
            if mode == 3 or mode == 4:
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


def compile_kernels(n, blocks=24, threads=32, lanes=1):
    assert lanes in (1, 2, 4, 8, 16, 32) and threads % 32 == 0
    return [make_kernel(n, mode, blocks, threads, lanes, SOURCE) for mode in range(5)]
