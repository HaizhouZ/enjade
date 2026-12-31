"""Runtime preparation using precompiled kernels."""

from __future__ import annotations

from collections.abc import Callable

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import backend_kernels

type Scratch = Callable[[str, tuple[int, ...], str], gpu.Tensor]


class OrderAlgo:
    def __init__(
        self,
        keys: gpu.Tensor,
        *,
        out: gpu.Tensor | None = None,
        scratch: Scratch | None = None,
    ) -> None:
        n = keys.shape[0]
        packed = keys.ndim == 1
        self.values = keys.view(n, 1) if packed and n else keys
        self.result = gpu.empty(n, dtype=gpu.int32) if out is None else out
        passes = max(0, (n - 1).bit_length() - 7)
        self.scratch = None
        if passes:
            self.scratch = (
                gpu.empty_like(self.result)
                if scratch is None
                else scratch("sort_merge", (n,), gpu.int32)
            )
        kernels = backend_kernels().preparation.kernel
        self.call_block = kernels.order_block_64 if packed else kernels.order_block_32
        if passes:
            self.call_merge = (
                kernels.order_merge_64 if packed else kernels.order_merge_32
            )

    def __call__(self) -> None:
        n = len(self.result)
        if n:
            scratch = bool(max(0, (n - 1).bit_length() - 7) % 2)
            block_output = self.scratch if scratch else self.result
            assert block_output is not None
            self.call_block(
                self.values.cute_pointer,
                block_output.cute_pointer,
                n,
                self.values.shape[1],
                self.values.strides[0],
                self.values.strides[1],
                block_output.strides[0],
                gpu.current_stream().native_handle,
            )
            for bit in range(7, (n - 1).bit_length()):
                assert self.scratch is not None
                source = self.scratch if scratch else self.result
                target = self.result if scratch else self.scratch
                self.call_merge(
                    self.values.cute_pointer,
                    source.cute_pointer,
                    target.cute_pointer,
                    n,
                    self.values.shape[1],
                    self.values.strides[0],
                    self.values.strides[1],
                    source.strides[0],
                    target.strides[0],
                    1 << bit,
                    gpu.current_stream().native_handle,
                )
                scratch = not scratch


class ScanAlgo:
    def __init__(
        self,
        values: gpu.Tensor,
        *,
        inplace: bool = False,
        scratch: Scratch | None = None,
        level: int = 0,
    ) -> None:
        if values.ndim not in (1, 2):
            raise ValueError("Scan accepts a vector or a matrix of independent rows")
        n = values.shape[-1]
        rows = 1 if values.ndim == 1 else values.shape[0]
        self.width = n
        self.rows = rows
        multirow = values.ndim == 2
        self.values = values.view(-1) if multirow else values
        self.result = values if inplace else gpu.empty_like(values)
        self.flat_result = (
            self.values
            if inplace
            else self.result.view(-1)
            if multirow
            else self.result
        )
        shape = ((n + 127) // 128,) if rows == 1 else (rows, (n + 127) // 128)
        self.prefix = None
        if n > 128:
            totals = (
                gpu.empty(shape, dtype=gpu.int32)
                if scratch is None
                else scratch(f"scan_totals_{level}", shape, gpu.int32)
            )
            self.prefix = ScanAlgo(
                totals, inplace=True, scratch=scratch, level=level + 1
            )
        kernels = backend_kernels().preparation.kernel
        self.call_local = None
        self.call_add = None
        if not n or not rows:
            return
        src = self.values
        out = self.flat_result
        if self.prefix is None:
            if inplace:
                self.call_local = gpu.BoundLaunch(
                    kernels.scan_inplace_single,
                    out.cute_pointer,
                    rows,
                    n,
                    out.strides[0],
                )
            else:
                self.call_local = gpu.BoundLaunch(
                    kernels.scan_copy_single,
                    src.cute_pointer,
                    out.cute_pointer,
                    rows,
                    n,
                    src.strides[0],
                    out.strides[0],
                )
        else:
            totals = self.prefix.values
            if inplace:
                self.call_local = gpu.BoundLaunch(
                    kernels.scan_inplace_level,
                    out.cute_pointer,
                    totals.cute_pointer,
                    rows,
                    n,
                    out.strides[0],
                    totals.strides[0],
                )
            else:
                self.call_local = gpu.BoundLaunch(
                    kernels.scan_copy_level,
                    src.cute_pointer,
                    out.cute_pointer,
                    totals.cute_pointer,
                    rows,
                    n,
                    src.strides[0],
                    out.strides[0],
                    totals.strides[0],
                )
            self.call_add = gpu.BoundLaunch(
                kernels.scan_add,
                out.cute_pointer,
                totals.cute_pointer,
                rows,
                n,
                out.strides[0],
                totals.strides[0],
            )

    def __call__(self) -> None:
        if self.call_local is not None:
            self.call_local()
            if self.prefix is not None:
                self.prefix()
                assert self.call_add is not None
                self.call_add()


def order(
    keys: gpu.Tensor, *, out: gpu.Tensor | None = None, scratch: Scratch | None = None
) -> gpu.Tensor:
    plan = OrderAlgo(keys, out=out, scratch=scratch)
    plan()
    return plan.result


def scan(
    values: gpu.Tensor, *, inplace: bool = False, scratch: Scratch | None = None
) -> gpu.Tensor:
    plan = ScanAlgo(values, inplace=inplace, scratch=scratch)
    plan()
    return plan.result


def unique(
    keys: gpu.Tensor,
    metadata: gpu.Tensor,
    offset: int,
    *,
    permutation: gpu.Tensor | None = None,
    require_pairs: bool = False,
    scratch: Scratch | None = None,
) -> tuple[gpu.Tensor, gpu.Tensor]:
    n = keys.shape[0]
    if not n:
        empty = keys.view("int32").view(0)
        return empty, empty

    # With scratch, consume these views before the next unique operation.
    def rows(name: str) -> gpu.Tensor:
        return (
            gpu.empty(n, dtype=gpu.int32)
            if scratch is None
            else scratch(name, (n,), gpu.int32)
        )

    representatives = rows("unique_representatives")
    inverse = rows("unique_inverse")
    if permutation is None:
        permutation = order(keys, out=rows("unique_order"), scratch=scratch)
    flags = rows("unique_flags")
    kernels = backend_kernels().preparation.kernel
    packed = keys.ndim == 1
    matrix = keys.view(n, 1) if packed else keys
    stream = gpu.current_stream().native_handle
    (kernels.unique_flags_64 if packed else kernels.unique_flags_32)(
        matrix.cute_pointer,
        permutation.cute_pointer,
        flags.cute_pointer,
        n,
        matrix.shape[1],
        matrix.strides[0],
        matrix.strides[1],
        permutation.strides[0],
        flags.strides[0],
        stream,
    )
    prefix = scan(flags, inplace=True, scratch=scratch)
    (kernels.unique_publish_64 if packed else kernels.unique_publish_32)(
        matrix.cute_pointer,
        permutation.cute_pointer,
        prefix.cute_pointer,
        representatives.cute_pointer,
        inverse.cute_pointer,
        metadata.cute_pointer,
        n,
        matrix.shape[1],
        matrix.strides[0],
        matrix.strides[1],
        permutation.strides[0],
        prefix.strides[0],
        representatives.strides[0],
        inverse.strides[0],
        metadata.strides[0],
        offset,
        int(require_pairs),
        stream,
    )
    return representatives, inverse
