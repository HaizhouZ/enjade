"""Precompiled storage operations with runtime extents and element strides."""

import tilelang.language as T

from vertex_lab.aot.declarations import variants

DTYPES = (
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
)


rows, columns, row_stride, column_stride = T.dynamic(
    "rows columns row_stride column_stride"
)
src_row, src_column, dst_row, dst_column = T.dynamic(
    "src_row src_column dst_row dst_column"
)
n, width, count = T.dynamic("n width count")


@variants(*[(dtype,) for dtype in DTYPES])
@T.prim_func(eager_jit=True)
def fill(dtype, Output: T.handle, bits: T.int64):
    Output = T.match_buffer(
        Output, (rows, columns), dtype, strides=[row_stride, column_stride]
    )
    unsigned = "uint" + str(T.dtype(dtype).bits)
    with T.Kernel(T.ceildiv(rows * columns, 1024), threads=256) as block:
        if column_stride == 1 and (rows == 1 or row_stride == columns):
            flat = T.make_tensor(Output.access_ptr("w"), (rows * columns,), dtype)
            for lane in T.Parallel(1024):
                i = block * 1024 + lane
                if i < rows * columns:
                    flat[i] = T.reinterpret(T.Cast(unsigned, bits), dtype)
        else:
            for lane in T.Parallel(1024):
                i = block * 1024 + lane
                if i < rows * columns:
                    Output[i // columns, i % columns] = T.reinterpret(
                        T.Cast(unsigned, bits), dtype
                    )


@variants(*[(dtype,) for dtype in DTYPES])
@T.prim_func(eager_jit=True)
def copy(dtype, Input: T.handle, Output: T.handle):
    Input = T.match_buffer(Input, (rows, columns), dtype, strides=[src_row, src_column])
    Output = T.match_buffer(
        Output, (rows, columns), dtype, strides=[dst_row, dst_column]
    )
    with T.Kernel(T.ceildiv(rows * columns, 1024), threads=256) as block:
        if (
            src_column == 1
            and dst_column == 1
            and (rows == 1 or (src_row == columns and dst_row == columns))
        ):
            source = T.make_tensor(Input.access_ptr("rw"), (rows * columns,), dtype)
            target = T.make_tensor(Output.access_ptr("w"), (rows * columns,), dtype)
            for lane in T.Parallel(1024):
                i = block * 1024 + lane
                if i < rows * columns:
                    target[i] = source[i]
        else:
            for lane in T.Parallel(1024):
                i = block * 1024 + lane
                if i < rows * columns:
                    Output[i // columns, i % columns] = Input[i // columns, i % columns]


@variants(
    ("float64", "float32"),
    ("float32", "float64"),
    ("int64", "int32"),
    ("int32", "float32"),
    ("int32", "uint16"),
    ("int32", "uint32"),
)
@T.prim_func(eager_jit=True)
def cast(source, target, A: T.handle, B: T.handle):
    A = T.match_buffer(A, (n,), source)
    B = T.match_buffer(B, (n,), target)
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                B[index] = T.Cast(target, A[index])


@variants(())
@T.prim_func(eager_jit=True)
def range(A: T.Tensor((n,), "int32"), reverse: T.int32):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                A[index] = T.if_then_else(reverse != 0, n - 1 - index, index)


@variants(("float32",), ("int32",))
@T.prim_func(eager_jit=True)
def gather(dtype, A: T.handle, Order: T.Tensor((count,), "int32"), B: T.handle):
    A = T.match_buffer(A, (rows, width), dtype)
    B = T.match_buffer(B, (count, width), dtype)
    with T.Kernel(T.max(T.ceildiv(count * width, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < count * width:
                B[index // width, index % width] = A[
                    Order[index // width], index % width
                ]
