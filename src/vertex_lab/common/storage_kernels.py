"""Precompiled storage operations with runtime extents and element strides."""


from collections.abc import Callable, Iterator
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants

DTYPE_NAMES = "int8 uint8 int16 uint16 int32 uint32 int64 uint64 float16 float32 float64"
CAST_NAMES = "float64_float32 float32_float64 int64_int32 int32_float32 int32_uint16 int32_uint32"
GATHER_NAMES = "float32 int32"
DTYPES = tuple(DTYPE_NAMES.split())
CAST_PAIRS = tuple(tuple(name.split("_", 1)) for name in CAST_NAMES.split())
GATHER_DTYPES = tuple(GATHER_NAMES.split())


@cute.kernel
def _fill(dtype: cutlass.Constexpr, Output: cute.Tensor, bits: cutlass.Int64):
    rows, columns = cute.size(Output, mode=[0]), cute.size(Output, mode=[1])
    row_stride = cute.get(Output.stride, mode=[0])
    column_stride = cute.get(Output.stride, mode=[1])
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    unsigned = getattr(cutlass, "Uint" + str(Output.element_type.width))
    value = unsigned(bits).bitcast(Output.element_type)
    flat = cute.make_tensor(Output.iterator, cute.make_layout((rows * columns,)))
    for lane in cutlass.range(thread, 1024, 256):
        i = block * 1024 + lane
        if i < rows * columns:
            if column_stride == 1 and (rows == 1 or row_stride == columns):
                flat[i] = value
            else:
                Output[i // columns, i % columns] = value


@cute.kernel
def _copy(dtype: cutlass.Constexpr, Input: cute.Tensor, Output: cute.Tensor):
    rows, columns = cute.size(Input, mode=[0]), cute.size(Input, mode=[1])
    src_row = cute.get(Input.stride, mode=[0])
    src_column = cute.get(Input.stride, mode=[1])
    dst_row = cute.get(Output.stride, mode=[0])
    dst_column = cute.get(Output.stride, mode=[1])
    source_flat = cute.make_tensor(Input.iterator, cute.make_layout((rows * columns,)))
    target_flat = cute.make_tensor(Output.iterator, cute.make_layout((rows * columns,)))
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    for lane in cutlass.range(thread, 1024, 256):
        i = block * 1024 + lane
        if i < rows * columns:
            if src_column == 1 and dst_column == 1 and (rows == 1 or (src_row == columns and dst_row == columns)):
                target_flat[i] = source_flat[i]
            else:
                Output[i // columns, i % columns] = Input[i // columns, i % columns]


@cute.kernel
def _cast(source: cutlass.Constexpr, target: cutlass.Constexpr, A: cute.Tensor, B: cute.Tensor):
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(A, mode=[0]):
        B[index] = B.element_type(A[index])


@cute.kernel
def _range(A: cute.Tensor, reverse: cutlass.Int32):
    n = cute.size(A, mode=[0])
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < n:
        A[index] = n - 1 - index if reverse != 0 else index


@cute.kernel
def _gather(dtype: cutlass.Constexpr, A: cute.Tensor, Order: cute.Tensor, B: cute.Tensor):
    width = cute.size(A, mode=[1])
    count = cute.size(Order, mode=[0])
    index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if index < count * width:
        B[index // width, index % width] = A[Order[index // width], index % width]


@variants(*[(dtype,) for dtype in DTYPES])
@cute.jit
def fill(dtype: cutlass.Constexpr, output: cute.Pointer, rows: cutlass.Int32,
         columns: cutlass.Int32, row_stride: cutlass.Int64,
         column_stride: cutlass.Int64, bits: cutlass.Int64, stream: cuda.CUstream):
    tensor = cute.make_tensor(output, cute.make_layout((rows, columns), stride=(row_stride, column_stride)))
    if rows * columns > 0:
        _fill(dtype, tensor, bits).launch(grid=[cute.ceil_div(rows * columns, 1024), 1, 1], block=[256, 1, 1], stream=stream)


@variants(*[(dtype,) for dtype in DTYPES])
@cute.jit
def copy(dtype: cutlass.Constexpr, source: cute.Pointer, target: cute.Pointer,
         rows: cutlass.Int32, columns: cutlass.Int32,
         source_row: cutlass.Int64, source_column: cutlass.Int64,
         target_row: cutlass.Int64, target_column: cutlass.Int64, stream: cuda.CUstream):
    shape = (rows, columns)
    source_tensor = cute.make_tensor(source, cute.make_layout(shape, stride=(source_row, source_column)))
    target_tensor = cute.make_tensor(target, cute.make_layout(shape, stride=(target_row, target_column)))
    if rows * columns > 0:
        _copy(dtype, source_tensor, target_tensor).launch(grid=[cute.ceil_div(rows * columns, 1024), 1, 1], block=[256, 1, 1], stream=stream)


@variants(*CAST_PAIRS)
@cute.jit
def cast(source: cutlass.Constexpr, target: cutlass.Constexpr,
         input_ptr: cute.Pointer, output_ptr: cute.Pointer, length: cutlass.Int32,
         input_stride: cutlass.Int64, output_stride: cutlass.Int64, stream: cuda.CUstream):
    input_tensor = cute.make_tensor(input_ptr, cute.make_layout((length,), stride=(input_stride,)))
    output_tensor = cute.make_tensor(output_ptr, cute.make_layout((length,), stride=(output_stride,)))
    if length > 0:
        _cast(source, target, input_tensor, output_tensor).launch(grid=[cute.ceil_div(length, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def range(output: cute.Pointer, length: cutlass.Int32, stride: cutlass.Int64,
          reverse: cutlass.Int32, stream: cuda.CUstream):
    tensor = cute.make_tensor(output, cute.make_layout((length,), stride=(stride,)))
    if length > 0:
        _range(tensor, reverse).launch(grid=[cute.ceil_div(length, 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(*((dtype,) for dtype in GATHER_DTYPES))
@cute.jit
def gather(dtype: cutlass.Constexpr, source: cute.Pointer, order: cute.Pointer,
           target: cute.Pointer, rows: cutlass.Int32, width: cutlass.Int32,
           count: cutlass.Int32, source_row: cutlass.Int64, source_column: cutlass.Int64,
           order_stride: cutlass.Int64, target_row: cutlass.Int64,
           target_column: cutlass.Int64, stream: cuda.CUstream):
    source_tensor = cute.make_tensor(source, cute.make_layout((rows, width), stride=(source_row, source_column)))
    order_tensor = cute.make_tensor(order, cute.make_layout((count,), stride=(order_stride,)))
    target_tensor = cute.make_tensor(target, cute.make_layout((count, width), stride=(target_row, target_column)))
    if count * width > 0:
        _gather(dtype, source_tensor, order_tensor, target_tensor).launch(grid=[cute.ceil_div(count * width, 128), 1, 1], block=[128, 1, 1], stream=stream)


def aot_exports() -> Iterator[tuple[Callable[..., object], tuple[str, ...], str]]:
    """List the exact native specializations shared by inventory and compilation."""
    for dtype in DTYPES:
        yield fill, (dtype,), f"storage_fill_{dtype}"
        yield copy, (dtype,), f"storage_copy_{dtype}"
    for source, target in CAST_PAIRS:
        yield cast, (source, target), f"storage_cast_{source}_{target}"
    yield range, (), "storage_range"
    for dtype in GATHER_DTYPES:
        yield gather, (dtype,), f"storage_gather_{dtype}"


def aot_arguments(function, choices):
    dtypes = {
        "int8": cutlass.Int8, "uint8": cutlass.Uint8,
        "int16": cutlass.Int16, "uint16": cutlass.Uint16,
        "int32": cutlass.Int32, "uint32": cutlass.Uint32,
        "int64": cutlass.Int64, "uint64": cutlass.Uint64,
        "float16": cutlass.Float16, "float32": cutlass.Float32,
        "float64": cutlass.Float64,
    }
    pointer = lambda name: cute.runtime.make_ptr(dtypes[name], 0, cute.AddressSpace.gmem)
    i32, i64, stream = cutlass.Int32(0), cutlass.Int64(0), make_fake_stream()
    if function is fill:
        args = (*choices, pointer(choices[0]), i32, i32, i64, i64, i64, stream)
    elif function is copy:
        args = (*choices, pointer(choices[0]), pointer(choices[0]), i32, i32,
                i64, i64, i64, i64, stream)
    elif function is cast:
        args = (*choices, pointer(choices[0]), pointer(choices[1]), i32, i64, i64, stream)
    elif function is range:
        args = (pointer("int32"), i32, i64, i32, stream)
    else:
        args = (*choices, pointer(choices[0]), pointer("int32"), pointer(choices[0]),
                i32, i32, i32, i64, i64, i64, i64, i64, stream)
    return args
