"""Precompiled storage operations with runtime extents and element strides."""

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.common.device import elementwise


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


@variants(*[(dtype,) for dtype in DTYPES])
def fill_program(dtype):
    rows, columns, row_stride, column_stride = T.dynamic(
        "rows columns row_stride column_stride"
    )
    unsigned = "uint" + str(T.dtype(dtype).bits)

    @T.prim_func
    def main(
        Output: T.StridedTensor((rows, columns), (row_stride, column_stride), dtype),
        bits: T.int64,
    ):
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

    return main


@variants(*[(dtype,) for dtype in DTYPES])
def copy_program(dtype):
    rows, columns, src_row, src_column, dst_row, dst_column = T.dynamic(
        "rows columns src_row src_column dst_row dst_column"
    )

    @T.prim_func
    def main(
        Input: T.StridedTensor((rows, columns), (src_row, src_column), dtype),
        Output: T.StridedTensor((rows, columns), (dst_row, dst_column), dtype),
    ):
        with T.Kernel(T.ceildiv(rows * columns, 1024), threads=256) as block:
            if (
                src_column == 1
                and dst_column == 1
                and (rows == 1 or (src_row == columns and dst_row == columns))
            ):
                # make_tensor requires a mutable pointer; source is only read.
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
                        Output[i // columns, i % columns] = Input[
                            i // columns, i % columns
                        ]

    return main


@variants(
    ("float64", "float32"),
    ("float32", "float64"),
    ("int64", "int32"),
    ("int32", "float32"),
    ("int32", "uint16"),
    ("int32", "uint32"),
)
def cast_program(source, target):
    n = T.dynamic("n")

    @elementwise(n, minimum_blocks=1)
    def main(index, A: T.Tensor((n,), source), B: T.Tensor((n,), target)):
        B[index] = T.Cast(target, A[index])

    return main


@variants(())
def range_program():
    n = T.dynamic("n")

    @elementwise(n, minimum_blocks=1)
    def main(index, A: T.Tensor((n,), "int32"), reverse: T.int32):
        A[index] = T.if_then_else(reverse != 0, n - 1 - index, index)

    return main


@variants(("float32",), ("int32",))
def gather_program(dtype):
    rows, width, count = T.dynamic("rows width count")

    @elementwise(count * width, minimum_blocks=1)
    def main(
        index,
        A: T.Tensor((rows, width), dtype),
        Order: T.Tensor((count,), "int32"),
        B: T.Tensor((count, width), dtype),
    ):
        B[index // width, index % width] = A[Order[index // width], index % width]

    return main
