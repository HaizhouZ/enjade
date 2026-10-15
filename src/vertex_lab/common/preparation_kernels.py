"""Stable device sorting, scans and unique rows for immutable preparation."""

import tilelang.language as T
from vertex_lab.aot.declarations import variants


@T.macro
def before(Keys, a, b):
    less = T.alloc_var("bool", init=False)
    equal = T.alloc_var("bool", init=True)
    for field in T.serial(Keys.shape[1]):
        less = less or (equal and Keys[a, field] < Keys[b, field])
        equal = equal and Keys[a, field] == Keys[b, field]
    return less or (equal and a < b)


@T.macro
def block_sort(Keys, Indices):
    for stage in T.serial(7):
        for step in T.serial(stage + 1):
            for lane in T.Parallel(128):
                other = lane ^ (1 << (stage - step))
                if lane < other:
                    a, b = Indices[lane], Indices[other]
                    less = T.alloc_var("bool", init=False)
                    if a < Keys.shape[0]:
                        if b < Keys.shape[0]:
                            less = before(Keys, a, b)
                        else:
                            less = True
                    ascending = (lane & (1 << (stage + 1))) == 0
                    if (ascending and not less) or (not ascending and less):
                        Indices[lane], Indices[other] = b, a
            T.sync_threads()


@variants((False,), (True,))
def block_order_program(packed=False):
    n, width = T.dynamic("n width")
    dtype = "int64" if packed else "uint32"

    @T.prim_func
    def main(Keys: T.Tensor((n, width), dtype), Order: T.Tensor((n,), "int32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            indices = T.alloc_shared((128,), "int32")
            local_keys = T.alloc_shared((128, width), dtype)
            for field in T.serial(width):
                for lane in T.Parallel(128):
                    i = block * 128 + lane
                    local_keys[lane, field] = T.if_then_else(
                        i < n,
                        Keys[i, field],
                        T.int64(0x7FFFFFFFFFFFFFFF) if packed else T.uint32(0xFFFFFFFF),
                    )
            for lane in T.Parallel(128):
                indices[lane] = lane
            T.sync_threads()
            block_sort(local_keys, indices)
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    Order[i] = block * 128 + indices[lane]

    return main


@variants(())
def order_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Order: T.Tensor((n,), "int32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    Order[i] = i

    return main


@variants((False,), (True,))
def merge_program(packed=False):
    n, width = T.dynamic("n width")
    columns = 1 if packed else width
    dtype = "int64" if packed else "uint32"

    @T.prim_func
    def main(
        Keys: T.Tensor((n, columns), dtype),
        Input: T.Tensor((n,), "int32"),
        Output: T.Tensor((n,), "int32"),
        half: T.int32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    start = i // (2 * half) * (2 * half)
                    middle = T.min(start + half, n)
                    end = T.min(start + 2 * half, n)
                    left = T.alloc_var(
                        "int32", init=T.if_then_else(i < middle, middle, start)
                    )
                    right = T.alloc_var(
                        "int32", init=T.if_then_else(i < middle, end, middle)
                    )
                    base = T.alloc_var("int32", init=left)
                    own = T.if_then_else(i < middle, start, middle)
                    identity = Input[i]
                    if packed:
                        key = Keys[identity, 0]
                    while left < right:
                        mid = (left + right) // 2
                        if packed:
                            candidate = Input[mid]
                            other = Keys[candidate, 0]
                            precedes = other < key or (
                                other == key and candidate < identity
                            )
                        else:
                            precedes = before(Keys, Input[mid], identity)
                        if precedes:
                            left = mid + 1
                        else:
                            right = mid
                    Output[start + i - own + left - base] = identity

    return main


@variants(("local",), ("add",))
def scan_program(mode):
    n, blocks = T.dynamic("n blocks")

    @T.prim_func
    def main(
        Input: T.Tensor((n,), "int32"),
        Output: T.Tensor((n,), "int32"),
        Totals: T.Tensor((blocks,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            if mode == "local":
                values = T.alloc_shared((128,), "int32")
                for lane in T.Parallel(128):
                    i = block * 128 + lane
                    values[lane] = 0
                    if i < n:
                        values[lane] = Input[i]
                T.cumsum(values, values)
                for lane in T.Parallel(128):
                    i = block * 128 + lane
                    if i < n:
                        Output[i] = values[lane]
                for once in T.Parallel(1):
                    Totals[block] = values[127]
            else:
                for lane in T.Parallel(128):
                    i = block * 128 + lane
                    if i < n and block > 0:
                        Output[i] += Totals[block - 1]

    return main


@variants(("flags",), ("publish",))
def unique_program(mode):
    n, width, metadata = T.dynamic("n width metadata")

    @T.prim_func
    def main(
        Keys: T.Tensor((n, width), "uint32"),
        Order: T.Tensor((n,), "int32"),
        Prefix: T.Tensor((n,), "int32"),
        Representatives: T.Tensor((n,), "int32"),
        Inverse: T.Tensor((n,), "int32"),
        Meta: T.Tensor((metadata,), "int32"),
        offset: T.int32,
        exclude_sentinel: T.int32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    first = T.alloc_var("bool", init=i == 0)
                    if i > 0:
                        for field in T.serial(width):
                            first = (
                                first
                                or Keys[Order[i], field] != Keys[Order[i - 1], field]
                            )
                    if mode == "flags":
                        Prefix[i] = T.Cast("int32", first)
                    else:
                        group = Prefix[i] - 1
                        Inverse[Order[i]] = group
                        if first:
                            Representatives[group] = Order[i]
                        if i == n - 1:
                            Meta[offset] = Prefix[i] - T.Cast(
                                "int32",
                                exclude_sentinel != 0
                                and Keys[Order[i], 0] == T.uint32(0xFFFFFFFF),
                            )

    return main
