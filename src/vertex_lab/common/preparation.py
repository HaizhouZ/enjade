"""GPU preparation primitives; host loops depend only on input extents."""

from __future__ import annotations

from typing import TYPE_CHECKING
from functools import partialmethod

import tilelang.language as T
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants

from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    from tvm.tirx import Buffer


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


sort_n, sort_width = T.dynamic("sort_n sort_width")
scan_n, scan_blocks = T.dynamic("scan_n scan_blocks")


@T.macro
def scan_tile(Input, Output, Totals, width, row, block):
    values = T.alloc_shared((128,), "int32")
    for lane in T.Parallel(128):
        column = block * 128 + lane
        values[lane] = 0
        if column < width:
            values[lane] = Input[row * width + column]
    T.cumsum(values, values)
    for lane in T.Parallel(128):
        column = block * 128 + lane
        if column < width:
            Output[row * width + column] = values[lane]
    if width > 128:
        for once in T.Parallel(1):
            Totals[row * T.ceildiv(width, 128) + block] = values[127]


@T.macro
def add_tile(Output, Totals, width, row, block):
    for lane in T.Parallel(128):
        column = block * 128 + lane
        if column < width and block > 0:
            Output[row * width + column] += Totals[
                row * T.ceildiv(width, 128) + block - 1
            ]




class PreparationData:
    result: gpu.Tensor | Buffer

    @classmethod
    def native(cls, size):
        result = cls.__new__(cls)
        result.result = T.Tensor((size,), "int32")
        return result


class OrderAlgo(PreparationData):
    """A reusable fixed-extent stable sort, including capture-owned scratch."""

    values: gpu.Tensor | Buffer
    scratch: gpu.Tensor | Buffer | None
    packed: bool
    call_block: object
    call_merge_result: object
    call_merge_scratch: object
    _aot_prune_unused = True
    _aot_variant_state = True

    def __init__(self, keys=None, *, packed=False, scratch=False):
        if keys is None:
            self.values = T.Tensor(
                (sort_n, 1 if packed else sort_width), "int64" if packed else "uint32"
            )
            self.result = T.Tensor((sort_n,), "int32")
            self.scratch = T.Tensor((sort_n,), "int32")
            return


    @partialmethod
    @T.macro
    def block_work(self, packed, scratch):
        Keys = self.values
        Order = self.scratch if scratch else self.result
        n, width = Keys.shape
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            indices = T.alloc_shared((128,), "int32")
            local_keys = T.alloc_shared((128, width), Keys.dtype)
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

    @partialmethod
    @T.macro
    def merge_work(self, packed, scratch, half):
        Keys = self.values
        Input = self.scratch if scratch else self.result
        Output = self.result if scratch else self.scratch
        n = Keys.shape[0]
        with T.Kernel(T.ceildiv(n, 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                i = _block * 128 + _lane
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

    @variants(
        (False, False),
        (False, True),
        (True, False),
        (True, True),
        bind=True,
        selected=True,
    )
    def order_block(self, packed, scratch):
        self.block_work(packed, scratch)

    @variants(
        (False, False),
        (False, True),
        (True, False),
        (True, True),
        bind=True,
        selected=True,
    )
    def order_merge(self, packed, scratch, half: T.int32 = None):
        self.merge_work(packed, scratch, half)


class ScanAlgo(PreparationData):
    """Reusable inclusive scan; allocation and recursion occur only at setup."""

    values: gpu.Tensor | Buffer
    flat_result: gpu.Tensor | Buffer
    totals: gpu.Tensor | Buffer
    prefix: ScanAlgo | None
    width: int | Var
    multirow: bool
    call_local: object
    call_add: object
    _aot_prune_unused = True
    _aot_variant_state = True

    def __init__(self, values=None, *, inplace=False, multirow=False):
        if values is None:
            self.values = T.Tensor((scan_n,), "int32")
            self.flat_result = T.Tensor((scan_n,), "int32")
            self.totals = T.Tensor((scan_blocks,), "int32")
            self.width = Var("width", "int32")
            return


    @variants((False,), (True,), bind=True, selected=True)
    def scan_local(self, multirow):
        if multirow:
            with T.Kernel(
                T.ceildiv(self.width, 128),
                self.values.shape[0] // self.width,
                threads=128,
            ) as (block, row):
                scan_tile(
                    self.values, self.flat_result, self.totals, self.width, row, block
                )
        else:
            with T.Kernel(T.ceildiv(self.values.shape[0], 128), threads=128) as block:
                scan_tile(
                    self.values,
                    self.flat_result,
                    self.totals,
                    self.values.shape[0],
                    0,
                    block,
                )

    @variants((False,), (True,), bind=True, selected=True)
    def scan_add(self, multirow):
        if multirow:
            with T.Kernel(
                T.ceildiv(self.width, 128),
                self.values.shape[0] // self.width,
                threads=128,
            ) as (block, row):
                add_tile(self.flat_result, self.totals, self.width, row, block)
        else:
            with T.Kernel(T.ceildiv(self.values.shape[0], 128), threads=128) as block:
                add_tile(self.flat_result, self.totals, self.values.shape[0], 0, block)








unique_n, unique_width, unique_meta = T.dynamic("unique_n unique_width unique_meta")


@T.macro
def unique_start(keys, order, i, current):
    first = T.alloc_var("bool", init=i == 0)
    if i > 0:
        previous = order[i - 1]
        for field in T.serial(keys.shape[1]):
            first = first or keys[current, field] != keys[previous, field]
    return first


@variants(())
@T.prim_func(eager_jit=True)
def unique_flags(
    keys: T.Tensor((unique_n, unique_width), "uint32"),
    order: T.Tensor((unique_n,), "int32"),
    flags: T.Tensor((unique_n,), "int32"),
):
    with T.Kernel(T.ceildiv(unique_n, 128), threads=128) as block:
        for lane in T.Parallel(128):
            i = block * 128 + lane
            if i < unique_n:
                flags[i] = T.Cast("int32", unique_start(keys, order, i, order[i]))


@variants(())
@T.prim_func(eager_jit=True)
def unique_publish(
    keys: T.Tensor((unique_n, unique_width), "uint32"),
    order: T.Tensor((unique_n,), "int32"),
    prefix: T.Tensor((unique_n,), "int32"),
    representatives: T.Tensor((unique_n,), "int32"),
    inverse: T.Tensor((unique_n,), "int32"),
    metadata: T.Tensor((unique_meta,), "int32"),
    offset: T.int32,
    require_pairs: T.int32,
):
    with T.Kernel(T.ceildiv(unique_n, 128), threads=128) as block:
        for lane in T.Parallel(128):
            i = block * 128 + lane
            if i < unique_n:
                group = prefix[i] - 1
                inverse[order[i]] = group
                first = i == 0 or prefix[i] != prefix[T.max(0, i - 1)]
                if first:
                    representatives[group] = order[i]
                if require_pairs != 0:
                    next_same = T.alloc_var("bool", init=i + 1 < unique_n)
                    if i + 1 < unique_n:
                        for field in T.serial(unique_width):
                            next_same = (
                                next_same
                                and keys[order[i], field] == keys[order[i + 1], field]
                            )
                    if (not first) == next_same:
                        T.atomic_or(metadata[offset + 2], 1)
                if i == unique_n - 1:
                    metadata[offset] = prefix[i]


globals().update(export_methods(OrderAlgo, ScanAlgo))
