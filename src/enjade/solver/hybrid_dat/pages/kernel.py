"""Incremental GPU contact page commits, reservations and scatter."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import warp_bitor
from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.core.geometry.indices.common import primary_vertex
from enjade.solver.hybrid_dat.pages.common import retain_clean_page, retain_row
from enjade.solver.hybrid_dat.pages.components import (
    PageControl,
    PageCounters,
    PageFlags,
)
from enjade.solver.hybrid_dat.pages.spec import PageSpec
from enjade.solver.hybrid_dat.pages.workspace import DependencyMaskWorkspace


@aot_kernel("contact_dat_search_group_commit")
class GroupCommitKernel(CuteKernel[PageSpec]):
    @classmethod
    def default_spec(cls) -> PageSpec:
        return PageSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_commit",
            tensors=(
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Canonical",
                    "int32",
                    (
                        SymDim("arg_pages_Canonical_d0"),
                        SymDim("arg_pages_Canonical_d1"),
                        SymDim("arg_pages_Canonical_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Changed",
                    "int32",
                    (
                        SymDim("arg_pages_Changed_d0"),
                        SymDim("arg_pages_Changed_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_DependencyMask",
                    "int32",
                    (
                        SymDim("arg_pages_DependencyMask_d0"),
                        SymDim("arg_pages_DependencyMask_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Free",
                    "int32",
                    (
                        SymDim("arg_pages_Free_d0"),
                        SymDim("arg_pages_Free_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Heads",
                    "int32",
                    (
                        SymDim("arg_pages_Heads_d0"),
                        SymDim("arg_pages_Heads_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Lengths",
                    "int32",
                    (
                        SymDim("arg_pages_Lengths_d0"),
                        SymDim("arg_pages_Lengths_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Mask",
                    "int32",
                    (
                        SymDim("arg_pages_Mask_d0"),
                        SymDim("arg_pages_Mask_d1"),
                        SymDim("arg_pages_Mask_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Pages",
                    "int32",
                    (
                        SymDim("arg_pages_Pages_d0"),
                        SymDim("arg_pages_Pages_d1"),
                        SymDim("arg_pages_Pages_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Queue",
                    "int32",
                    (
                        SymDim("arg_pages_Queue_d0"),
                        SymDim("arg_pages_Queue_d1"),
                        SymDim("arg_pages_Queue_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Raw",
                    "int32",
                    (
                        SymDim("arg_pages_Raw_d0"),
                        SymDim("arg_pages_Raw_d1"),
                        SymDim("arg_pages_Raw_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_State",
                    "int32",
                    (
                        SymDim("arg_pages_State_d0"),
                        SymDim("arg_pages_State_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_node_dirty",
                    "int32",
                    (
                        SymDim("arg_pages_node_dirty_d0"),
                        SymDim("arg_pages_node_dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_vertex_dirty",
                    "int32",
                    (
                        SymDim("arg_pages_vertex_dirty_d0"),
                        SymDim("arg_pages_vertex_dirty_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Counts",
                    "int32",
                    (
                        SymDim("arg_pages_Counts_d0"),
                        SymDim("arg_pages_Counts_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_control",
                    "int32",
                    (
                        SymDim("arg_pages_control_d0"),
                        SymDim("arg_pages_control_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(count, worlds, 1), block=(self.spec.threads, 1, 1), smem_bytes=128
        )

    @cute.jit
    def launch(
        self,
        arg_integration_integers: CuteTensorLike,
        arg_pages_Canonical: CuteTensorLike,
        arg_pages_Changed: CuteTensorLike,
        arg_pages_DependencyMask: CuteTensorLike,
        arg_pages_Free: CuteTensorLike,
        arg_pages_Heads: CuteTensorLike,
        arg_pages_Lengths: CuteTensorLike,
        arg_pages_Mask: CuteTensorLike,
        arg_pages_Pages: CuteTensorLike,
        arg_pages_Queue: CuteTensorLike,
        arg_pages_Raw: CuteTensorLike,
        arg_pages_State: CuteTensorLike,
        arg_pages_node_dirty: CuteTensorLike,
        arg_pages_vertex_dirty: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_pages_Counts: Addressable,
        arg_pages_control: Addressable,
        jobs: Int32,
        triangles: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_pages_control, mode=[0])
        blocks = jobs
        if blocks > 0 and worlds > 0:
            arg_integration_integers_view: GMemRead[I32] = GMemRead(
                arg_integration_integers, alignment_bytes=4
            )
            arg_pages_Canonical_view: GMemRead[I32] = GMemRead(
                arg_pages_Canonical, alignment_bytes=4
            )
            arg_pages_Changed_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Changed, alignment_bytes=4
            )
            arg_pages_DependencyMask_view: GMemRead[I32] = GMemRead(
                arg_pages_DependencyMask, alignment_bytes=4
            )
            arg_pages_Free_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Free, alignment_bytes=4
            )
            arg_pages_Heads_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Heads, alignment_bytes=4
            )
            arg_pages_Lengths_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Lengths, alignment_bytes=4
            )
            arg_pages_Mask_view: GMemRead[I32] = GMemRead(
                arg_pages_Mask, alignment_bytes=4
            )
            arg_pages_Pages_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Pages, alignment_bytes=4
            )
            arg_pages_Queue_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Queue, alignment_bytes=4
            )
            arg_pages_Raw_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Raw, alignment_bytes=4
            )
            arg_pages_State_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_State, alignment_bytes=4
            )
            arg_pages_node_dirty_view: GMemWrite[I32] = GMemWrite(
                arg_pages_node_dirty, alignment_bytes=4
            )
            arg_pages_vertex_dirty_view: GMemRead[I32] = GMemRead(
                arg_pages_vertex_dirty, alignment_bytes=4
            )
            arg_integration_status_view: GMemWrite[I32] = GMemWrite(
                PageFlags(self.spec, arg_integration_status), alignment_bytes=4
            )
            arg_pages_Counts_view: GMemReadWrite[I32] = GMemReadWrite(
                PageCounters(self.spec, arg_pages_Counts), alignment_bytes=4
            )
            arg_pages_control_view: GMemReadWrite[I32] = GMemReadWrite(
                PageControl(self.spec, arg_pages_control), alignment_bytes=4
            )
            self.kernel(
                arg_integration_integers_view,
                arg_pages_Canonical_view,
                arg_pages_Changed_view,
                arg_pages_DependencyMask_view,
                arg_pages_Free_view,
                arg_pages_Heads_view,
                arg_pages_Lengths_view,
                arg_pages_Mask_view,
                arg_pages_Pages_view,
                arg_pages_Queue_view,
                arg_pages_Raw_view,
                arg_pages_State_view,
                arg_pages_node_dirty_view,
                arg_pages_vertex_dirty_view,
                arg_integration_status_view,
                arg_pages_Counts_view,
                arg_pages_control_view,
                jobs,
                triangles,
                cute.size(arg_pages_Pages, mode=[1]),
                cute.size(arg_pages_node_dirty, mode=[1]),
                cute.size(arg_pages_Counts, mode=[1]),
                cute.size(arg_pages_control, mode=[1]),
                cute.size(arg_pages_Raw, mode=[1]),
            ).launch(
                grid=(blocks, worlds, 1),
                block=(self.spec.threads, 1, 1),
                smem=128,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_integration_integers: GMemRead[I32],
        arg_pages_Canonical: GMemRead[I32],
        arg_pages_Changed: GMemWrite[I32],
        arg_pages_DependencyMask: GMemRead[I32],
        arg_pages_Free: GMemWrite[I32],
        arg_pages_Heads: GMemReadWrite[I32],
        arg_pages_Lengths: GMemWrite[I32],
        arg_pages_Mask: GMemRead[I32],
        arg_pages_Pages: GMemReadWrite[I32],
        arg_pages_Queue: GMemWrite[I32],
        arg_pages_Raw: GMemWrite[I32],
        arg_pages_State: GMemReadWrite[I32],
        arg_pages_node_dirty: GMemWrite[I32],
        arg_pages_vertex_dirty: GMemRead[I32],
        arg_integration_status: GMemWrite[I32],
        arg_pages_Counts: GMemReadWrite[I32],
        arg_pages_control: GMemReadWrite[I32],
        jobs: Int32,
        triangles: Int32,
        arg_pages_pages_extent1: Int32,
        arg_pages_node_dirty_extent1: Int32,
        arg_pages_counts_extent1: Int32,
        arg_pages_control_extent1: Int32,
        arg_pages_raw_extent1: Int32,
    ) -> None:
        _pages = arg_pages_pages_extent1
        _nodes = arg_pages_node_dirty_extent1
        _groups = arg_pages_counts_extent1
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        warp = t // 32
        dirty_mask = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)), 4
        )
        if arg_pages_control.load((w, 0)) != 0:
            reset = arg_pages_control.load((w, 5)) != 0
            with DependencyMaskWorkspace(self.spec, dirty_mask) as mask:
                with mask.produce_stage() as dst:
                    if t < 32:
                        dst.store(arg_pages_DependencyMask.load((w, t)), t)
                cute.arch.sync_threads()
                with mask.consume_stage() as src:
                    for x in cutlass.range(
                        bx * self.spec.threads + t, _nodes, jobs * self.spec.threads
                    ):
                        arg_pages_node_dirty.store(0, (w, x))
                    lazy = arg_pages_control_extent1 > 7
                    if reset and (not lazy):
                        for page in cutlass.range(
                            bx * self.spec.threads + t, _pages, jobs * self.spec.threads
                        ):
                            arg_pages_Free.store(_pages - 1 - page, (w, page))
                            arg_pages_Pages.store(-1, (w, page, 0))
                            arg_pages_Pages.store(-1, (w, page, 1))
                            arg_pages_Pages.store(0, (w, page, 2))
                    if bx == 0 and t == 0:
                        if reset:
                            arg_pages_State.store(_pages, (w, 0))
                            arg_pages_State.store(0, (w, 1))
                            arg_pages_State.store(0, (w, 2))
                        if lazy:
                            arg_pages_control.store(
                                arg_pages_State.load((w, 1)), (w, 7)
                            )
                    I = arg_integration_integers.slice((w, None))
                    split = cutlass.Boolean(False)
                    pages = cutlass.Int32(0)
                    if not reset and _groups < jobs * (self.spec.threads // 32):
                        pages = arg_pages_State.load((w, 1))
                        split = pages >= 2 * _groups and pages <= arg_pages_State.load(
                            (w, 2)
                        )
                    for primary in cutlass.range(
                        bx * (self.spec.threads // 32) + warp,
                        _groups,
                        jobs * (self.spec.threads // 32),
                    ):
                        dirty = (
                            arg_pages_Mask.load((w, primary, lane))
                            & src.as_read_view().load(lane)
                            != 0
                        )
                        affected = cutlass.Int32(reset) | cute.arch.vote_any_sync(dirty)
                        if lane == 0:
                            arg_pages_Changed.store(affected, (w, primary))
                            if reset:
                                arg_pages_Heads.store(-1, (w, primary))
                                arg_pages_Lengths.store(0, (w, primary))
                        if not reset and (not split) and (affected != 0):
                            page = arg_pages_Heads.load((w, primary))
                            while page >= 0:
                                retain_clean_page(
                                    I,
                                    w,
                                    primary,
                                    page,
                                    lane,
                                    triangles,
                                    arg_integration_status=arg_integration_status,
                                    arg_pages_Canonical=arg_pages_Canonical,
                                    arg_pages_Counts=arg_pages_Counts,
                                    arg_pages_Queue=arg_pages_Queue,
                                    arg_pages_Raw=arg_pages_Raw,
                                    arg_pages_control=arg_pages_control,
                                    arg_pages_Pages=arg_pages_Pages,
                                    arg_pages_vertex_dirty=arg_pages_vertex_dirty,
                                    capacity=arg_pages_raw_extent1,
                                )
                                page = arg_pages_Pages.load((w, page, 0))
                    if split:
                        for page in cutlass.range(
                            bx * (self.spec.threads // 32) + warp,
                            pages,
                            jobs * (self.spec.threads // 32),
                        ):
                            primary = arg_pages_Pages.load((w, page, 1))
                            if primary >= 0 and arg_pages_Pages.load((w, page, 2)) > 0:
                                dirty = (
                                    arg_pages_Mask.load((w, primary, lane))
                                    & src.as_read_view().load(lane)
                                    != 0
                                )
                                if cute.arch.vote_any_sync(dirty):
                                    retain_clean_page(
                                        I,
                                        w,
                                        primary,
                                        page,
                                        lane,
                                        triangles,
                                        arg_integration_status=arg_integration_status,
                                        arg_pages_Canonical=arg_pages_Canonical,
                                        arg_pages_Counts=arg_pages_Counts,
                                        arg_pages_Queue=arg_pages_Queue,
                                        arg_pages_Raw=arg_pages_Raw,
                                        arg_pages_control=arg_pages_control,
                                        arg_pages_Pages=arg_pages_Pages,
                                        arg_pages_vertex_dirty=arg_pages_vertex_dirty,
                                        capacity=arg_pages_raw_extent1,
                                    )


@aot_kernel("contact_dat_search_group_prefix_tiles")
class GroupPrefixTilesKernel(CuteKernel[PageSpec]):
    @classmethod
    def default_spec(cls) -> PageSpec:
        return PageSpec(256)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_prefix_tiles",
            tensors=(
                SymbolicTensorSpec(
                    "arg_pages_Canonical",
                    "int32",
                    (
                        SymDim("arg_pages_Canonical_d0"),
                        SymDim("arg_pages_Canonical_d1"),
                        SymDim("arg_pages_Canonical_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Changed",
                    "int32",
                    (
                        SymDim("arg_pages_Changed_d0"),
                        SymDim("arg_pages_Changed_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Free",
                    "int32",
                    (
                        SymDim("arg_pages_Free_d0"),
                        SymDim("arg_pages_Free_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Heads",
                    "int32",
                    (
                        SymDim("arg_pages_Heads_d0"),
                        SymDim("arg_pages_Heads_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Lengths",
                    "int32",
                    (
                        SymDim("arg_pages_Lengths_d0"),
                        SymDim("arg_pages_Lengths_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Mask",
                    "int32",
                    (
                        SymDim("arg_pages_Mask_d0"),
                        SymDim("arg_pages_Mask_d1"),
                        SymDim("arg_pages_Mask_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Pages",
                    "int32",
                    (
                        SymDim("arg_pages_Pages_d0"),
                        SymDim("arg_pages_Pages_d1"),
                        SymDim("arg_pages_Pages_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Queue",
                    "int32",
                    (
                        SymDim("arg_pages_Queue_d0"),
                        SymDim("arg_pages_Queue_d1"),
                        SymDim("arg_pages_Queue_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Raw",
                    "int32",
                    (
                        SymDim("arg_pages_Raw_d0"),
                        SymDim("arg_pages_Raw_d1"),
                        SymDim("arg_pages_Raw_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Counts",
                    "int32",
                    (
                        SymDim("arg_pages_Counts_d0"),
                        SymDim("arg_pages_Counts_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_State",
                    "int32",
                    (
                        SymDim("arg_pages_State_d0"),
                        SymDim("arg_pages_State_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_control",
                    "int32",
                    (
                        SymDim("arg_pages_control_d0"),
                        SymDim("arg_pages_control_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 8 - 1) // 8, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_pages_Canonical: CuteTensorLike,
        arg_pages_Changed: CuteTensorLike,
        arg_pages_Free: CuteTensorLike,
        arg_pages_Heads: CuteTensorLike,
        arg_pages_Lengths: CuteTensorLike,
        arg_pages_Mask: CuteTensorLike,
        arg_pages_Pages: CuteTensorLike,
        arg_pages_Queue: CuteTensorLike,
        arg_pages_Raw: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_pages_Counts: Addressable,
        arg_pages_State: Addressable,
        arg_pages_control: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_pages_Counts, mode=[0])
        blocks = cute.ceil_div(cute.size(arg_pages_Counts, mode=[1]), 8)
        if blocks > 0 and worlds > 0:
            arg_pages_Canonical_view: GMemRead[I32] = GMemRead(
                arg_pages_Canonical, alignment_bytes=4
            )
            arg_pages_Changed_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Changed, alignment_bytes=4
            )
            arg_pages_Free_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Free, alignment_bytes=4
            )
            arg_pages_Heads_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Heads, alignment_bytes=4
            )
            arg_pages_Lengths_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Lengths, alignment_bytes=4
            )
            arg_pages_Mask_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Mask, alignment_bytes=4
            )
            arg_pages_Pages_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Pages, alignment_bytes=4
            )
            arg_pages_Queue_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Queue, alignment_bytes=4
            )
            arg_pages_Raw_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Raw, alignment_bytes=4
            )
            arg_integration_status_view: GMemWrite[I32] = GMemWrite(
                PageFlags(self.spec, arg_integration_status), alignment_bytes=4
            )
            arg_pages_Counts_view: GMemReadWrite[I32] = GMemReadWrite(
                PageCounters(self.spec, arg_pages_Counts), alignment_bytes=4
            )
            arg_pages_State_view: GMemReadWrite[I32] = GMemReadWrite(
                PageCounters(self.spec, arg_pages_State), alignment_bytes=4
            )
            arg_pages_control_view: GMemReadWrite[I32] = GMemReadWrite(
                PageControl(self.spec, arg_pages_control), alignment_bytes=4
            )
            self.kernel(
                arg_pages_Canonical_view,
                arg_pages_Changed_view,
                arg_pages_Free_view,
                arg_pages_Heads_view,
                arg_pages_Lengths_view,
                arg_pages_Mask_view,
                arg_pages_Pages_view,
                arg_pages_Queue_view,
                arg_pages_Raw_view,
                arg_integration_status_view,
                arg_pages_Counts_view,
                arg_pages_State_view,
                arg_pages_control_view,
                cute.size(arg_pages_Counts, mode=[1]),
                cute.size(arg_pages_Raw, mode=[1]),
            ).launch(
                grid=(blocks, worlds, 1),
                block=(self.spec.threads, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_pages_Canonical: GMemRead[I32],
        arg_pages_Changed: GMemReadWrite[I32],
        arg_pages_Free: GMemWrite[I32],
        arg_pages_Heads: GMemReadWrite[I32],
        arg_pages_Lengths: GMemReadWrite[I32],
        arg_pages_Mask: GMemWrite[I32],
        arg_pages_Pages: GMemReadWrite[I32],
        arg_pages_Queue: GMemWrite[I32],
        arg_pages_Raw: GMemWrite[I32],
        arg_integration_status: GMemWrite[I32],
        arg_pages_Counts: GMemReadWrite[I32],
        arg_pages_State: GMemReadWrite[I32],
        arg_pages_control: GMemReadWrite[I32],
        arg_pages_counts_extent1: Int32,
        arg_pages_raw_extent1: Int32,
    ) -> None:
        _groups = arg_pages_counts_extent1
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        t = cute.arch.thread_idx()[0]
        lane = t % 32
        primary = bx * (self.spec.threads // 32) + t // 32
        if cutlass.Int32(arg_pages_control.load((w, 0))) != 0 and primary < _groups:
            changed = arg_pages_Changed.load((w, primary)) != 0
            copy_old = not changed and arg_pages_Counts.load((w, primary)) > 0
            if changed or copy_old:
                arg_pages_Mask.store(0, (w, primary, lane))
                page = cutlass.Int32(arg_pages_Heads.load((w, primary)))
                while page >= 0:
                    next_page = cutlass.Int32(arg_pages_Pages.load((w, page, 0)))
                    if copy_old and lane < cutlass.Int32(
                        arg_pages_Pages.load((w, page, 2))
                    ):
                        retain_row(
                            w,
                            page * 16 + lane,
                            primary,
                            arg_integration_status=arg_integration_status,
                            arg_pages_Canonical=arg_pages_Canonical,
                            arg_pages_Counts=arg_pages_Counts,
                            arg_pages_Queue=arg_pages_Queue,
                            arg_pages_Raw=arg_pages_Raw,
                            arg_pages_control=arg_pages_control,
                            capacity=arg_pages_raw_extent1,
                        )
                    cute.arch.sync_warp()
                    if lane == 0:
                        slot = arg_pages_State.load((w, 0, cutlass.Int32(1)))
                        arg_pages_Free.store(page, (w, slot))
                        arg_pages_Pages.store(0, (w, page, 2))
                        arg_pages_Pages.store(-1, (w, page, 1))
                    page = next_page
                if lane == 0:
                    arg_pages_Changed.store(1, (w, primary))
                    arg_pages_Heads.store(-1, (w, primary))
                    arg_pages_State.load(
                        (w, 2, -cutlass.Int32(arg_pages_Lengths.load((w, primary))))
                    )
                    arg_pages_Lengths.store(0, (w, primary))


@aot_kernel("contact_dat_search_group_prefix_offsets")
class GroupPrefixOffsetsKernel(CuteKernel[PageSpec]):
    @classmethod
    def default_spec(cls) -> PageSpec:
        return PageSpec(256)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_prefix_offsets",
            tensors=(
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Changed",
                    "int32",
                    (
                        SymDim("arg_pages_Changed_d0"),
                        SymDim("arg_pages_Changed_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Counts",
                    "int32",
                    (
                        SymDim("arg_pages_Counts_d0"),
                        SymDim("arg_pages_Counts_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Free",
                    "int32",
                    (
                        SymDim("arg_pages_Free_d0"),
                        SymDim("arg_pages_Free_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Heads",
                    "int32",
                    (
                        SymDim("arg_pages_Heads_d0"),
                        SymDim("arg_pages_Heads_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Lengths",
                    "int32",
                    (
                        SymDim("arg_pages_Lengths_d0"),
                        SymDim("arg_pages_Lengths_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Mask",
                    "int32",
                    (
                        SymDim("arg_pages_Mask_d0"),
                        SymDim("arg_pages_Mask_d1"),
                        SymDim("arg_pages_Mask_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Pages",
                    "int32",
                    (
                        SymDim("arg_pages_Pages_d0"),
                        SymDim("arg_pages_Pages_d1"),
                        SymDim("arg_pages_Pages_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_control",
                    "int32",
                    (
                        SymDim("arg_pages_control_d0"),
                        SymDim("arg_pages_control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_State",
                    "int32",
                    (
                        SymDim("arg_pages_State_d0"),
                        SymDim("arg_pages_State_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 256 - 1) // 256, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_pages_Changed: CuteTensorLike,
        arg_pages_Counts: CuteTensorLike,
        arg_pages_Free: CuteTensorLike,
        arg_pages_Heads: CuteTensorLike,
        arg_pages_Lengths: CuteTensorLike,
        arg_pages_Mask: CuteTensorLike,
        arg_pages_Pages: CuteTensorLike,
        arg_pages_control: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_pages_State: Addressable,
        capacity: Int32,
        triangles: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_pages_Counts, mode=[0])
        blocks = cute.ceil_div(cute.size(arg_pages_Counts, mode=[1]), 256)
        if blocks > 0 and worlds > 0:
            arg_integration_integers_view: GMemRead[I32] = GMemRead(
                arg_integration_integers, alignment_bytes=4
            )
            arg_integration_positions_view: GMemRead[F32] = GMemRead(
                arg_integration_positions, alignment_bytes=4
            )
            arg_pages_Changed_view: GMemRead[I32] = GMemRead(
                arg_pages_Changed, alignment_bytes=4
            )
            arg_pages_Counts_view: GMemRead[I32] = GMemRead(
                arg_pages_Counts, alignment_bytes=4
            )
            arg_pages_Free_view: GMemRead[I32] = GMemRead(
                arg_pages_Free, alignment_bytes=4
            )
            arg_pages_Heads_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Heads, alignment_bytes=4
            )
            arg_pages_Lengths_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Lengths, alignment_bytes=4
            )
            arg_pages_Mask_view: GMemReadWrite[I32] = GMemReadWrite(
                arg_pages_Mask, alignment_bytes=4
            )
            arg_pages_Pages_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Pages, alignment_bytes=4
            )
            arg_pages_control_view: GMemRead[I32] = GMemRead(
                arg_pages_control, alignment_bytes=4
            )
            arg_integration_status_view: GMemWrite[I32] = GMemWrite(
                PageFlags(self.spec, arg_integration_status), alignment_bytes=4
            )
            arg_pages_State_view: GMemReadWrite[I32] = GMemReadWrite(
                PageCounters(self.spec, arg_pages_State), alignment_bytes=4
            )
            self.kernel(
                arg_integration_integers_view,
                arg_integration_positions_view,
                arg_pages_Changed_view,
                arg_pages_Counts_view,
                arg_pages_Free_view,
                arg_pages_Heads_view,
                arg_pages_Lengths_view,
                arg_pages_Mask_view,
                arg_pages_Pages_view,
                arg_pages_control_view,
                arg_integration_status_view,
                arg_pages_State_view,
                capacity,
                triangles,
                cute.size(arg_integration_positions, mode=[1]),
                cute.size(arg_pages_Counts, mode=[1]),
                cute.size(arg_pages_Pages, mode=[1]),
                cute.size(arg_pages_control, mode=[1]),
            ).launch(
                grid=(blocks, worlds, 1),
                block=(self.spec.threads, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_pages_Changed: GMemRead[I32],
        arg_pages_Counts: GMemRead[I32],
        arg_pages_Free: GMemRead[I32],
        arg_pages_Heads: GMemWrite[I32],
        arg_pages_Lengths: GMemWrite[I32],
        arg_pages_Mask: GMemReadWrite[I32],
        arg_pages_Pages: GMemWrite[I32],
        arg_pages_control: GMemRead[I32],
        arg_integration_status: GMemWrite[I32],
        arg_pages_State: GMemReadWrite[I32],
        capacity: Int32,
        triangles: Int32,
        arg_integration_positions_extent1: Int32,
        arg_pages_counts_extent1: Int32,
        arg_pages_pages_extent1: Int32,
        arg_pages_control_extent1: Int32,
    ) -> None:
        _n = arg_integration_positions_extent1
        _groups = arg_pages_counts_extent1
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        I = arg_integration_integers.slice((w, None))
        for t in cutlass.range(
            cute.arch.thread_idx()[0], self.spec.threads, cute.arch.block_dim()[0]
        ):
            primary = bx * self.spec.threads + t
            if primary < _groups:
                arg_pages_control_active = (
                    cutlass.Int32(arg_pages_control.load((w, 0))) != 0
                    and cutlass.Int32(arg_pages_Changed.load((w, primary))) != 0
                )
                if arg_pages_control_active:
                    count = cutlass.Int32(arg_pages_Counts.load((w, primary)))
                    needed = cute.ceil_div(count, 16)
                    end = arg_pages_State.load((w, 0, -needed))
                    old_total = arg_pages_State.load((w, 2, count))
                    if end >= needed and old_total + count <= capacity:
                        arg_pages_Lengths.store(count, (w, primary))
                        previous = cutlass.Int32(-1)
                        for j in cutlass.range(needed):
                            page = arg_pages_pages_extent1 - end + j
                            if (
                                arg_pages_control_extent1 <= 7
                                or page < arg_pages_control.load((w, 7))
                            ):
                                page = cutlass.Int32(
                                    arg_pages_Free.load((w, end - 1 - j))
                                )
                            if j == 0:
                                arg_pages_Heads.store(page, (w, primary))
                            else:
                                arg_pages_Pages.store(page, (w, previous, 0))
                            arg_pages_Pages.store(-1, (w, page, 0))
                            arg_pages_Pages.store(primary, (w, page, 1))
                            arg_pages_Pages.store(min(16, count - j * 16), (w, page, 2))
                            arg_pages_State.store(page + 1, (w, 1))
                            previous = page
                    else:
                        arg_integration_status.store(cutlass.Int32(5), (w, 2))
                    if count > 0:
                        for k in cutlass.range_constexpr(3):
                            if primary < triangles or k < 2:
                                vertex = primary_vertex(I, primary, triangles, k)
                                bucket = vertex * 1024 // _n
                                word = bucket // 32
                                bit = cutlass.Int32(cutlass.Uint32(1) << bucket % 32)
                                arg_pages_Mask.store(
                                    cutlass.Int32(
                                        arg_pages_Mask.load((w, primary, word))
                                    )
                                    | bit,
                                    (w, primary, word),
                                )


@aot_kernel("contact_dat_search_group_scatter")
class GroupScatterKernel(CuteKernel[PageSpec]):
    @classmethod
    def default_spec(cls) -> PageSpec:
        return PageSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_scatter",
            tensors=(
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Canonical",
                    "int32",
                    (
                        SymDim("arg_pages_Canonical_d0"),
                        SymDim("arg_pages_Canonical_d1"),
                        SymDim("arg_pages_Canonical_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Heads",
                    "int32",
                    (
                        SymDim("arg_pages_Heads_d0"),
                        SymDim("arg_pages_Heads_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Pages",
                    "int32",
                    (
                        SymDim("arg_pages_Pages_d0"),
                        SymDim("arg_pages_Pages_d1"),
                        SymDim("arg_pages_Pages_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Queue",
                    "int32",
                    (
                        SymDim("arg_pages_Queue_d0"),
                        SymDim("arg_pages_Queue_d1"),
                        SymDim("arg_pages_Queue_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Raw",
                    "int32",
                    (
                        SymDim("arg_pages_Raw_d0"),
                        SymDim("arg_pages_Raw_d1"),
                        SymDim("arg_pages_Raw_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Sizes",
                    "int32",
                    (
                        SymDim("arg_pages_Sizes_d0"),
                        SymDim("arg_pages_Sizes_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_control",
                    "int32",
                    (
                        SymDim("arg_pages_control_d0"),
                        SymDim("arg_pages_control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Mask",
                    "int32",
                    (
                        SymDim("arg_pages_Mask_d0"),
                        SymDim("arg_pages_Mask_d1"),
                        SymDim("arg_pages_Mask_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(count, worlds, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_pages_Canonical: CuteTensorLike,
        arg_pages_Heads: CuteTensorLike,
        arg_pages_Pages: CuteTensorLike,
        arg_pages_Queue: CuteTensorLike,
        arg_pages_Raw: CuteTensorLike,
        arg_pages_Sizes: CuteTensorLike,
        arg_pages_control: CuteTensorLike,
        arg_pages_Mask: Addressable,
        jobs: Int32,
        triangles: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_pages_control, mode=[0])
        blocks = jobs
        if blocks > 0 and worlds > 0:
            arg_integration_integers_view: GMemRead[I32] = GMemRead(
                arg_integration_integers, alignment_bytes=4
            )
            arg_integration_positions_view: GMemRead[F32] = GMemRead(
                arg_integration_positions, alignment_bytes=4
            )
            arg_pages_Canonical_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Canonical, alignment_bytes=4
            )
            arg_pages_Heads_view: GMemRead[I32] = GMemRead(
                arg_pages_Heads, alignment_bytes=4
            )
            arg_pages_Pages_view: GMemRead[I32] = GMemRead(
                arg_pages_Pages, alignment_bytes=4
            )
            arg_pages_Queue_view: GMemRead[I32] = GMemRead(
                arg_pages_Queue, alignment_bytes=4
            )
            arg_pages_Raw_view: GMemRead[I32] = GMemRead(
                arg_pages_Raw, alignment_bytes=4
            )
            arg_pages_Sizes_view: GMemWrite[I32] = GMemWrite(
                arg_pages_Sizes, alignment_bytes=4
            )
            arg_pages_control_view: GMemRead[I32] = GMemRead(
                arg_pages_control, alignment_bytes=4
            )
            arg_pages_Mask_view: GMemWrite[I32] = GMemWrite(
                PageFlags(self.spec, arg_pages_Mask), alignment_bytes=4
            )
            self.kernel(
                arg_integration_integers_view,
                arg_integration_positions_view,
                arg_pages_Canonical_view,
                arg_pages_Heads_view,
                arg_pages_Pages_view,
                arg_pages_Queue_view,
                arg_pages_Raw_view,
                arg_pages_Sizes_view,
                arg_pages_control_view,
                arg_pages_Mask_view,
                jobs,
                triangles,
                cute.size(arg_integration_positions, mode=[1]),
                cute.size(arg_pages_Raw, mode=[1]),
            ).launch(
                grid=(blocks, worlds, 1),
                block=(self.spec.threads, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_pages_Canonical: GMemWrite[I32],
        arg_pages_Heads: GMemRead[I32],
        arg_pages_Pages: GMemRead[I32],
        arg_pages_Queue: GMemRead[I32],
        arg_pages_Raw: GMemRead[I32],
        arg_pages_Sizes: GMemWrite[I32],
        arg_pages_control: GMemRead[I32],
        arg_pages_Mask: GMemWrite[I32],
        jobs: Int32,
        triangles: Int32,
        arg_integration_positions_extent1: Int32,
        arg_pages_raw_extent1: Int32,
    ) -> None:
        _n = arg_integration_positions_extent1
        _cap = arg_pages_raw_extent1
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        I = arg_integration_integers.slice((w, None))
        t = cute.arch.thread_idx()[0]
        if bx == 0 and t < 2:
            arg_pages_Sizes.store(0, (w, t))
        if arg_pages_control.load((w, 0)) != 0:
            for row in cutlass.range(
                bx * self.spec.threads + t,
                min(arg_pages_control.load((w, 1)), _cap),
                jobs * self.spec.threads,
            ):
                primary = cutlass.Int32(arg_pages_Queue.load((w, row, 0)))
                ordinal = cutlass.Int32(arg_pages_Queue.load((w, row, 1)))
                page = cutlass.Int32(arg_pages_Heads.load((w, primary)))
                for _ in cutlass.range(ordinal // 16):
                    if page >= 0:
                        page = cutlass.Int32(arg_pages_Pages.load((w, page, 0)))
                if page >= 0:
                    for k in cutlass.range_constexpr(4):
                        arg_pages_Canonical.store(
                            arg_pages_Raw.load((w, row, k)),
                            (w, page * 16 + ordinal % 16, k),
                        )
                    secondary = arg_pages_Raw.load((w, row, 3))
                    for k in cutlass.range_constexpr(2):
                        if primary >= triangles or k == 0:
                            vertex = secondary
                            if primary >= triangles:
                                vertex = I.load(
                                    I.load(Field.surface_edge_indices)
                                    + 4 * secondary
                                    + 2
                                    + k
                                )
                            bucket = vertex * 1024 // _n
                            bit = cutlass.Uint32(1) << bucket % 32
                            active = cutlass.Uint32(cute.arch.activemask())
                            peers = cute.arch.match_sync(
                                active, primary * 32 + bucket // 32, "any"
                            )
                            merged = warp_bitor(bit, peers)
                            leader = 31 - cute.arch.clz(
                                peers & ~peers + cutlass.Uint32(1)
                            )
                            if cute.arch.thread_idx()[0] % 32 == leader:
                                arg_pages_Mask.store(
                                    cutlass.Int32(merged), (w, primary, bucket // 32)
                                )
