# ruff: noqa: E741
"""PCG handoff only: count publication and one retained-DAT anchor publication."""

import tilelang.language.common as T
from vertex_lab.aot.tile_backend import jit
from vertex_lab.common.fields import Field


def reset_program(reset_sizes=True):
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
    ):
        with T.Kernel(worlds) as w:
            for j in T.Parallel(2):
                Count[w, j] = 0
                if reset_sizes:
                    Sizes[w, j] = 0
            I[w, Field.candidate_count] = 0
            I[w, Field.contact_count] = 0

    return main


def header_program():
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        cap: T.int32,
    ):
        with T.Kernel(worlds) as w:
            I[w, Field.candidate_count] = T.min(Count[w, 0], cap)

    return main


@jit
def publish(n):
    chunks = T.ceildiv(n, 128)

    @T.prim_func
    def main(
        Anchor: T.Tensor((n, 3), "float32"),
        Trial: T.Tensor((n, 3), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        Q32: T.Tensor((n, 1, 4), "float32"),
        Ref: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        F: T.Tensor((n,), "float32"),
        Status: T.Tensor((1, 3), "int32"),
        Pinned: T.Tensor((n,), "bool"),
        Target: T.Tensor((n, 3), "float32"),
        Parts: T.Tensor((chunks, 6), "float32"),
    ):
        with T.Kernel(chunks, threads=128) as block:
            values = T.alloc_shared((6, 128), "float32")
            fragment = T.alloc_fragment((6, 128), "float32")
            mx = T.alloc_fragment((6,), "float32")
            sm = T.alloc_fragment((6,), "float32")
            T.clear(values)
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v < n:
                    gap = T.alloc_var("float32", init=0)
                    motion = T.alloc_var("float32", init=0)
                    target = T.alloc_var("float32", init=0)
                    trial_target = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        accepted = Anchor[v, k] + F[v] * D[v, k]
                        if not T.abs(accepted) < T.infinity("float32"):
                            T.atomic_or(Status[0, 2], 2)
                        dx = Trial[v, k] - accepted
                        dy = accepted - Anchor[v, k]
                        gap += dx * dx
                        motion += dy * dy
                        if Pinned[v]:
                            target = T.max(target, T.abs(accepted - Target[v, k]))
                            trial_target = T.max(
                                trial_target, T.abs(Trial[v, k] - Target[v, k])
                            )
                        if Status[0, 2] == 0:
                            Anchor[v, k] = accepted
                        # The next consumer is physical geometry at the accepted
                        # anchor. Trial remains separate until assembly binds it.
                        Q[v, k] = Anchor[v, k]
                        Q32[v, 0, k] = Anchor[v, k]
                        Ref[v, k] = Anchor[v, k]
                        D[v, k] = 0
                    values[0, lane] = gap
                    values[1, lane] = gap
                    values[2, lane] = motion
                    values[3, lane] = T.if_then_else(F[v] < 1, 1.0, 0.0)
                    values[4, lane] = target
                    values[5, lane] = trial_target
                    F[v] = 1
            T.copy(values, fragment)
            T.reduce_max(fragment, mx, dim=1)
            T.reduce_sum(fragment, sm, dim=1)
            for i in T.Parallel(6):
                Parts[block, i] = T.if_then_else(i == 1 or i == 3, sm[i], mx[i])

    return main


@jit
def metrics(n, rows):
    chunks = T.ceildiv(n, 128)

    @T.prim_func
    def main(
        Parts: T.Tensor((chunks, 6), "float32"),
        Count: T.Tensor((1, 3), "int32"),
        Status: T.Tensor((rows,), "int32"),
        status_row: T.int32,
        Out: T.Tensor((12,), "float64"),
    ):
        with T.Kernel(1, threads=128):
            values = T.alloc_fragment((6, 128), "float32")
            mx = T.alloc_fragment((6,), "float32")
            sm = T.alloc_fragment((6,), "float32")
            for j, lane in T.Parallel(6, 128):
                values[j, lane] = 0
                for k in T.serial(T.ceildiv(chunks, 128)):
                    row = k * 128 + lane
                    if row < chunks:
                        if j == 1 or j == 3:
                            values[j, lane] += Parts[row, j]
                        else:
                            values[j, lane] = T.max(values[j, lane], Parts[row, j])
            T.reduce_max(values, mx, dim=1)
            T.reduce_sum(values, sm, dim=1)
            for j in T.Parallel(6):
                Out[j] = T.float64(0)
                if j < 2:
                    Out[j] = T.float64(float("nan"))
                elif j == 2:
                    Out[j] = T.float64(T.int32((Count[0, 2] & 2) == 0))
                elif j == 5:
                    Out[j] = T.float64(Count[0, 2])
                if j == 0 or j == 2:
                    Out[6 + j] = T.Cast("float64", T.sqrt(mx[j]) * 10)
                elif j == 1:
                    Out[6 + j] = T.Cast("float64", T.sqrt(sm[j] / n) * 10)
                elif j == 3:
                    Out[6 + j] = T.Cast("float64", sm[j])
                else:
                    Out[6 + j] = T.Cast("float64", mx[j] * 10)

            Status[status_row] = Count[0, 2]

    return main


def empty_refresh_program():
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))
    """Publish an empty mesh CSR and retain analytic-plane capacity failures."""

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        n: T.int32,
        cap: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n + 1, 128), worlds, threads=128) as (block, w):
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v <= n:
                    I[w, layout[Field.contact_offsets] + v] = 0
                if v == 0:
                    I[w, Field.candidate_count] = 0
                    I[w, Field.contact_count] = 0
                    I[w, Field.dat_vertex_count] = 0
                    Count[w, 0] = 0
                    Count[w, 1] = 0
                    if PlaneCounts[w] > cap:
                        T.atomic_or(Count[w, 2], 1)
                    if Control[w, 0] < 2147483647:
                        Control[w, 0] += 1
                    else:
                        T.atomic_or(Count[w, 2], 2)
                    Control[w, 1] = 0
                    Control[w, 2] = 0
                    Control[w, 3] = 0

    return main
