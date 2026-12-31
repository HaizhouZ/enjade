"""Static DAT scan widths and batched per-world state updates."""

from __future__ import annotations

from cutlass.cute import Boolean, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.backend.views.components import BorrowedIntegers
from enjade.core.fields.spec import Field
from enjade.core.operators.contact_owner.common import clear_contact_slot
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.pages.components import PageCounters, PageFlags
from enjade.solver.hybrid_dat.refinement.common import (
    initialize_vertex,
    owner_id,
    pair_bounds,
    plane_accept_point,
    publish_factors,
)
from enjade.solver.hybrid_dat.refinement.components import StepMinimum
from enjade.solver.hybrid_dat.refinement.spec import (
    DATPairData,
    HeaderSpec,
    PlaneSpec,
    PrefixSpec,
)
from enjade.solver.hybrid_dat.refinement.workspace import StripWorkspace


@aot_kernel("contact_dat_refine_initialize_dat")
class InitializeDatKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_dat",
            tensors=(
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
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
                    "arg_iteration_Caps",
                    "float32",
                    (
                        SymDim("arg_iteration_Caps_d0"),
                        SymDim("arg_iteration_Caps_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_Sizes",
                    "int32",
                    (
                        SymDim("arg_search_data_Sizes_d0"),
                        SymDim("arg_search_data_Sizes_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 128 - 1) // 128, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_candidates_ActiveCount: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_iteration_Caps: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        arg_iteration_Previous: CuteTensorLike,
        arg_search_data_Sizes: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_candidates_ActiveCount_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        arg_integration_integers_view: GMemWrite[I32] = GMemWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_iteration_Caps_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Caps, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_search_data_Sizes_view: GMemWrite[I32] = GMemWrite(
            arg_search_data_Sizes, alignment_bytes=4
        )
        self.kernel(
            arg_candidates_ActiveCount_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_iteration_Caps_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            arg_search_data_Sizes_view,
            cute.size(arg_iteration_Next, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128),
                worlds,
                1,
            ),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_candidates_ActiveCount: GMemWrite[I32],
        arg_integration_integers: GMemWrite[I32],
        arg_integration_status: GMemWrite[I32],
        arg_iteration_Caps: GMemWrite[F32],
        arg_iteration_Next: GMemWrite[F32],
        arg_iteration_Previous: GMemWrite[F32],
        arg_search_data_Sizes: GMemWrite[I32],
        arg_iteration_next_extent1: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        v = _block * 128 + cute.arch.thread_idx()[0]
        initialize_vertex(
            w,
            v,
            arg_candidates_ActiveCount=arg_candidates_ActiveCount,
            arg_integration_integers=arg_integration_integers,
            arg_integration_status=arg_integration_status,
            arg_iteration_Caps=arg_iteration_Caps,
            arg_iteration_Next=arg_iteration_Next,
            arg_iteration_Previous=arg_iteration_Previous,
            arg_search_data_Sizes=arg_search_data_Sizes,
            extent=arg_iteration_next_extent1,
        )


@aot_kernel("contact_dat_refine_initialize_refinement")
class InitializeRefinementKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_refinement",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Counts",
                    "int32",
                    (
                        SymDim("arg_Counts_d0"),
                        SymDim("arg_Counts_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Cursor",
                    "int32",
                    (
                        SymDim("arg_Cursor_d0"),
                        SymDim("arg_Cursor_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dirty",
                    "int32",
                    (
                        SymDim("arg_Dirty_d0"),
                        SymDim("arg_Dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Offsets",
                    "int32",
                    (
                        SymDim("arg_Offsets_d0"),
                        SymDim("arg_Offsets_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Active",
                    "int32",
                    (
                        SymDim("arg_candidates_Active_d0"),
                        SymDim("arg_candidates_Active_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 128 - 1) // 128, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_Counts: CuteTensorLike,
        arg_Cursor: CuteTensorLike,
        arg_Dirty: CuteTensorLike,
        arg_Offsets: CuteTensorLike,
        arg_candidates_Active: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        arg_iteration_Previous: CuteTensorLike,
        arg_candidates_ActiveCount: CuteTensorLike,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_Counts_view: GMemWrite[I32] = GMemWrite(arg_Counts, alignment_bytes=4)
        arg_Cursor_view: GMemWrite[I32] = GMemWrite(arg_Cursor, alignment_bytes=4)
        arg_Dirty_view: GMemWrite[I32] = GMemWrite(arg_Dirty, alignment_bytes=4)
        arg_Offsets_view: GMemWrite[I32] = GMemWrite(arg_Offsets, alignment_bytes=4)
        arg_candidates_Active_view: GMemRead[I32] = GMemRead(
            arg_candidates_Active, alignment_bytes=4
        )
        arg_candidates_I_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemRead[F32] = GMemRead(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_candidates_ActiveCount_view: GMemRead[I32] = GMemRead(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        self.kernel(
            arg_Counts_view,
            arg_Cursor_view,
            arg_Dirty_view,
            arg_Offsets_view,
            arg_candidates_Active_view,
            arg_candidates_I_view,
            arg_integration_status_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            arg_candidates_ActiveCount_view,
            handle,
            cute.size(arg_candidates_ActiveCount, mode=[0]),
            cute.size(arg_iteration_Next, mode=[1]),
            cute.size(arg_candidates_Active, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128),
                worlds,
                1,
            ),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Counts: GMemWrite[I32],
        arg_Cursor: GMemWrite[I32],
        arg_Dirty: GMemWrite[I32],
        arg_Offsets: GMemWrite[I32],
        arg_candidates_Active: GMemRead[I32],
        arg_candidates_I: GMemWrite[I32],
        arg_integration_status: GMemRead[I32],
        arg_iteration_Next: GMemRead[F32],
        arg_iteration_Previous: GMemWrite[F32],
        arg_candidates_ActiveCount: GMemRead[I32],
        handle: Int64,
        arg_candidates_activecount_extent0: Int32,
        arg_iteration_next_extent1: Int32,
        arg_candidates_active_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        i = block * 128 + cute.arch.thread_idx()[0]
        if handle != 0 and w == 0 and (i == 0):
            active = cutlass.Boolean(False)
            for world in cutlass.range(arg_candidates_activecount_extent0):
                active = active or arg_candidates_ActiveCount.load(world) != 0
            set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))
        if i < arg_iteration_next_extent1:
            if arg_candidates_ActiveCount.load(w) == 0:
                arg_Offsets.store(0, (w, i + 1))
                arg_iteration_Previous.store(arg_iteration_Next.load((w, i)), (w, i))
            arg_Counts.store(0, (w, i))
            arg_Cursor.store(0, (w, i))
            arg_Dirty.store(0, (w, i))
        if i == 0:
            arg_candidates_I.store(
                min(
                    cutlass.Int32(arg_integration_status.load((w, 0))),
                    arg_candidates_active_extent1,
                ),
                (w, Field.candidate_count),
            )
            arg_Offsets.store(0, (w, 0))


@aot_kernel("contact_dat_refine_prefix")
class PrefixKernel(CuteKernel[PrefixSpec]):
    @classmethod
    def default_spec(cls) -> PrefixSpec:
        return PrefixSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="prefix",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Counts",
                    "int32",
                    (
                        SymDim("arg_Counts_d0"),
                        SymDim("arg_Counts_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Offsets",
                    "int32",
                    (
                        SymDim("arg_Offsets_d0"),
                        SymDim("arg_Offsets_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(worlds, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=64
        )

    @cute.jit
    def launch(
        self,
        arg_Counts: CuteTensorLike,
        arg_Offsets: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_Counts_view: GMemRead[I32] = GMemRead(arg_Counts, alignment_bytes=4)
        arg_Offsets_view: GMemWrite[I32] = GMemWrite(arg_Offsets, alignment_bytes=4)
        arg_iteration_Next_view: GMemRead[F32] = GMemRead(
            arg_iteration_Next, alignment_bytes=4
        )
        self.kernel(
            arg_Counts_view,
            arg_Offsets_view,
            arg_iteration_Next_view,
            cute.size(arg_iteration_Next, mode=[1]),
        ).launch(
            grid=(worlds, 1, 1), block=(self.spec.threads, 1, 1), smem=64, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        arg_Counts: GMemRead[I32],
        arg_Offsets: GMemWrite[I32],
        arg_iteration_Next: GMemRead[F32],
        arg_iteration_next_extent1: Int32,
    ) -> None:
        w, thread = (cute.arch.block_idx()[0], cute.arch.thread_idx()[0])
        count = arg_iteration_next_extent1
        lane, warp = (thread % 32, thread // 32)
        totals = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout((16,)), 4
        )
        (partial,) = local_arrays(1, (4,), cutlass.Int32)
        carry = cutlass.Int32(0)
        for start in cutlass.range(0, count, 2048):
            base = start + warp * 128 + lane
            for j in cutlass.range_constexpr(4):
                value = cutlass.Int32(0)
                if base + 32 * j < count:
                    value = arg_Counts.load((w, base + 32 * j))
                for level in cutlass.range_constexpr(5):
                    prior = cute.arch.shuffle_sync_up(
                        value, 1 << level, mask_and_clamp=0
                    )
                    if lane >= 1 << level:
                        value += prior
                partial[j] = value
            total = cutlass.Int32(0)
            for j in cutlass.range_constexpr(4):
                partial[j] += total
                total = cute.arch.shuffle_sync(partial[j], 31)
            with StripWorkspace(self.spec, totals) as workspace:
                with workspace.produce_stage() as out:
                    if lane == 31:
                        out.store(total, warp)
                cute.arch.sync_threads()
                value = cutlass.Int32(0)
                with workspace.consume_stage() as src:
                    if lane < 16:
                        value = src.as_read_view().load(lane)
                cute.arch.sync_threads()
            for level in cutlass.range_constexpr(4):
                prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
                if lane >= 1 << level:
                    value += prior
            offset = carry + (cute.arch.shuffle_sync(value, warp) - total)
            carry += cute.arch.shuffle_sync(value, 15)
            for j in cutlass.range_constexpr(4):
                if base + 32 * j < count:
                    arg_Offsets.store(offset + partial[j], (w, base + 32 * j + 1))


@aot_kernel("contact_dat_refine_gather")
class GatherKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="gather",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Counts",
                    "int32",
                    (
                        SymDim("arg_Counts_d0"),
                        SymDim("arg_Counts_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dirty",
                    "int32",
                    (
                        SymDim("arg_Dirty_d0"),
                        SymDim("arg_Dirty_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Entries",
                    "int32",
                    (
                        SymDim("arg_Entries_d0"),
                        SymDim("arg_Entries_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Offsets",
                    "int32",
                    (
                        SymDim("arg_Offsets_d0"),
                        SymDim("arg_Offsets_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Caps",
                    "float32",
                    (
                        SymDim("arg_iteration_Caps_d0"),
                        SymDim("arg_iteration_Caps_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 16 - 1) // 16, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Counts: CuteTensorLike,
        arg_Dirty: CuteTensorLike,
        arg_Entries: CuteTensorLike,
        arg_Offsets: CuteTensorLike,
        arg_iteration_Caps: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        arg_iteration_Previous: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_Bounds_view: GMemRead[F32] = GMemRead(arg_Bounds, alignment_bytes=4)
        arg_Counts_view: GMemRead[I32] = GMemRead(arg_Counts, alignment_bytes=4)
        arg_Dirty_view: GMemReadWrite[I32] = GMemReadWrite(arg_Dirty, alignment_bytes=4)
        arg_Entries_view: GMemRead[I32] = GMemRead(arg_Entries, alignment_bytes=4)
        arg_Offsets_view: GMemRead[I32] = GMemRead(arg_Offsets, alignment_bytes=4)
        arg_iteration_Caps_view: GMemRead[F32] = GMemRead(
            arg_iteration_Caps, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Previous, alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Counts_view,
            arg_Dirty_view,
            arg_Entries_view,
            arg_Offsets_view,
            arg_iteration_Caps_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            cute.size(arg_iteration_Next, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 16),
                worlds,
                1,
            ),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemRead[F32],
        arg_Counts: GMemRead[I32],
        arg_Dirty: GMemReadWrite[I32],
        arg_Entries: GMemRead[I32],
        arg_Offsets: GMemRead[I32],
        arg_iteration_Caps: GMemRead[F32],
        arg_iteration_Next: GMemReadWrite[F32],
        arg_iteration_Previous: GMemWrite[F32],
        arg_iteration_next_extent1: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        thread = cute.arch.thread_idx()[0]
        owner = block * 16 + thread // 8
        lane = thread % 8
        valid = owner < arg_iteration_next_extent1
        dirty = cutlass.Boolean(False)
        minimum = cutlass.Float32(1.0)
        if valid:
            dirty = cutlass.Int32(arg_Dirty.load((w, owner))) != 0
            if dirty:
                minimum = cutlass.Float32(arg_iteration_Caps.load((w, owner)))
                count = cutlass.Int32(arg_Counts.load((w, owner)))
                offset = cutlass.Int32(arg_Offsets.load((w, owner)))
                for i in cutlass.range(lane, count, 8):
                    entry = arg_Entries.load((w, offset + i))
                    minimum = min(minimum, arg_Bounds.load((w, entry // 4, entry % 4)))
        for level in cutlass.range_constexpr(3):
            minimum = min(
                minimum,
                cute.arch.shuffle_sync_down(minimum, 4 >> level, mask_and_clamp=6175),
            )
        if lane == 0 and valid:
            arg_iteration_Previous.store(
                arg_iteration_Next.load((w, owner)), (w, owner)
            )
            if dirty:
                arg_iteration_Next.store(minimum, (w, owner))
                arg_Dirty.store(0, (w, owner))


@aot_kernel("contact_dat_refine_header")
class HeaderKernel(CuteKernel[HeaderSpec]):
    @classmethod
    def default_spec(cls) -> HeaderSpec:
        return HeaderSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="header",
            tensors=(
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(worlds, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        arg_candidates_I: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        capacity: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_candidates_I, mode=[0])
        arg_candidates_I_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        self.kernel(
            arg_candidates_I_view, arg_integration_status_view, capacity
        ).launch(
            grid=(worlds, 1, 1), block=(self.spec.threads, 1, 1), smem=0, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        arg_candidates_I: GMemWrite[I32],
        arg_integration_status: GMemRead[I32],
        capacity: Int32,
    ) -> None:
        w = cute.arch.block_idx()[0]
        arg_candidates_I.store(
            min(cutlass.Int32(arg_integration_status.load((w, 0))), capacity),
            (w, Field.candidate_count),
        )


@aot_kernel("contact_dat_refine_publish")
class PublishKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="publish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_factor",
                    "float32",
                    (
                        SymDim("arg_body_factor_d0"),
                        SymDim("arg_body_factor_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_factors",
                    "float32",
                    (
                        SymDim("arg_integration_factors_d0"),
                        SymDim("arg_integration_factors_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=((count + 128 - 1) // 128, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_body_factor: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_body_factor_view: GMemWrite[F32] = GMemWrite(
            arg_body_factor, alignment_bytes=4
        )
        arg_candidates_I_view: GMemRead[I32] = GMemRead(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_factors_view: GMemWrite[F32] = GMemWrite(
            arg_integration_factors, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemRead[F32] = GMemRead(
            arg_iteration_Next, alignment_bytes=4
        )
        self.kernel(
            arg_body_factor_view,
            arg_candidates_I_view,
            arg_integration_factors_view,
            arg_iteration_Next_view,
            cute.size(arg_iteration_Next, mode=[1]),
            cute.size(arg_integration_factors, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128),
                worlds,
                1,
            ),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_factor: GMemWrite[F32],
        arg_candidates_I: GMemRead[I32],
        arg_integration_factors: GMemWrite[F32],
        arg_iteration_Next: GMemRead[F32],
        arg_iteration_next_extent1: Int32,
        arg_integration_factors_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        v = block * 128 + cute.arch.thread_idx()[0]
        if v < arg_iteration_next_extent1:
            publish_factors(
                w,
                v,
                arg_body_factor=arg_body_factor,
                arg_candidates_I=arg_candidates_I,
                arg_integration_factors=arg_integration_factors,
                arg_iteration_Next=arg_iteration_Next,
                extent=arg_integration_factors_extent1,
            )


@aot_kernel("contact_dat_refine_index")
class IndexKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="index",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Kind",
                    "int32",
                    (
                        SymDim("arg_Kind_d0"),
                        SymDim("arg_Kind_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Owners",
                    "int32",
                    (
                        SymDim("arg_Owners_d0"),
                        SymDim("arg_Owners_d1"),
                        SymDim("arg_Owners_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Values",
                    "float32",
                    (
                        SymDim("arg_Values_d0"),
                        SymDim("arg_Values_d1"),
                        SymDim("arg_Values_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Active",
                    "int32",
                    (
                        SymDim("arg_candidates_Active_d0"),
                        SymDim("arg_candidates_Active_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Coefficients",
                    "float32",
                    (
                        SymDim("arg_candidates_Coefficients_d0"),
                        SymDim("arg_candidates_Coefficients_d1"),
                        SymDim("arg_candidates_Coefficients_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_factors",
                    "float32",
                    (
                        SymDim("arg_integration_factors_d0"),
                        SymDim("arg_integration_factors_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Counts",
                    "int32",
                    (
                        SymDim("arg_Counts_d0"),
                        SymDim("arg_Counts_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(count, worlds, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        arg_Kind: CuteTensorLike,
        arg_Owners: CuteTensorLike,
        arg_Values: CuteTensorLike,
        arg_candidates_Active: CuteTensorLike,
        arg_candidates_ActiveCount: CuteTensorLike,
        arg_candidates_Coefficients: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        arg_Counts: Addressable,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_Kind_view: GMemWrite[I32] = GMemWrite(arg_Kind, alignment_bytes=4)
        arg_Owners_view: GMemWrite[I32] = GMemWrite(arg_Owners, alignment_bytes=4)
        arg_Values_view: GMemWrite[F32] = GMemWrite(arg_Values, alignment_bytes=4)
        arg_candidates_Active_view: GMemRead[I32] = GMemRead(
            arg_candidates_Active, alignment_bytes=4
        )
        arg_candidates_ActiveCount_view: GMemRead[I32] = GMemRead(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        arg_candidates_Coefficients_view: GMemRead[F32] = GMemRead(
            arg_candidates_Coefficients, alignment_bytes=4
        )
        arg_candidates_I_view: GMemRead[I32] = GMemRead(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_factors_view: GMemRead[F32] = GMemRead(
            arg_integration_factors, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemRead[F32] = GMemRead(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_Counts_view: GMemRead[I32] = GMemRead(
            PageCounters(self.spec, arg_Counts), alignment_bytes=4
        )
        self.kernel(
            arg_Kind_view,
            arg_Owners_view,
            arg_Values_view,
            arg_candidates_Active_view,
            arg_candidates_ActiveCount_view,
            arg_candidates_Coefficients_view,
            arg_candidates_I_view,
            arg_integration_factors_view,
            arg_iteration_Next_view,
            arg_Counts_view,
            jobs,
            cute.size(arg_integration_factors, mode=[1]),
            cute.size(arg_iteration_Next, mode=[1]),
        ).launch(
            grid=(jobs, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Kind: GMemWrite[I32],
        arg_Owners: GMemWrite[I32],
        arg_Values: GMemWrite[F32],
        arg_candidates_Active: GMemRead[I32],
        arg_candidates_ActiveCount: GMemRead[I32],
        arg_candidates_Coefficients: GMemRead[F32],
        arg_candidates_I: GMemRead[I32],
        arg_integration_factors: GMemRead[F32],
        arg_iteration_Next: GMemRead[F32],
        arg_Counts: GMemRead[I32],
        jobs: Int32,
        arg_integration_factors_extent1: Int32,
        arg_iteration_next_extent1: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            arg_candidates_ActiveCount.load(w),
            jobs * 128,
        ):
            e = cutlass.Int32(arg_candidates_Active.load((w, row)))
            enabled = cutlass.Boolean(True)
            (ids,) = local_arrays(1, (4,), cutlass.Int32)
            for h in cutlass.range_constexpr(4):
                v = arg_candidates_I.load(
                    (
                        w,
                        arg_candidates_I.load((w, Field.dat_candidates))
                        + 5 * e
                        + 1
                        + h,
                    )
                )
                ids[h] = owner_id(
                    arg_candidates_I,
                    w,
                    v,
                    arg_integration_factors_extent1,
                    arg_iteration_next_extent1,
                )
                if arg_candidates_I.load((w, Field.rigid_dat_disabled)) != 0 and ids[
                    h
                ] >= arg_candidates_I.load((w, Field.vertex_count)):
                    enabled = False
            arg_Kind.store(
                arg_candidates_I.load(
                    (w, arg_candidates_I.load((w, Field.dat_candidates)) + 5 * e)
                )
                if enabled
                else -1,
                (w, row),
            )
            for h in cutlass.range_constexpr(4):
                arg_Owners.store(ids[h], (w, row, h))
                if (
                    enabled
                    and cutlass.Float32(arg_candidates_Coefficients.load((w, e, 4 + h)))
                    < 0
                ):
                    arg_Counts.load((w, ids[h], cutlass.Int32(1)))
            for h in cutlass.range_constexpr(8):
                arg_Values.store(
                    cutlass.Float32(arg_candidates_Coefficients.load((w, e, h))),
                    (w, row, h),
                )


@aot_kernel("contact_dat_refine_bounds")
class BoundsKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="bounds",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Entries",
                    "int32",
                    (
                        SymDim("arg_Entries_d0"),
                        SymDim("arg_Entries_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Kind",
                    "int32",
                    (
                        SymDim("arg_Kind_d0"),
                        SymDim("arg_Kind_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Offsets",
                    "int32",
                    (
                        SymDim("arg_Offsets_d0"),
                        SymDim("arg_Offsets_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Owners",
                    "int32",
                    (
                        SymDim("arg_Owners_d0"),
                        SymDim("arg_Owners_d1"),
                        SymDim("arg_Owners_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Values",
                    "float32",
                    (
                        SymDim("arg_Values_d0"),
                        SymDim("arg_Values_d1"),
                        SymDim("arg_Values_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Cursor",
                    "int32",
                    (
                        SymDim("arg_Cursor_d0"),
                        SymDim("arg_Cursor_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dirty",
                    "int32",
                    (
                        SymDim("arg_Dirty_d0"),
                        SymDim("arg_Dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count > 0
        return LaunchConfig(
            grid=(count, worlds, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Entries: CuteTensorLike,
        arg_Kind: CuteTensorLike,
        arg_Offsets: CuteTensorLike,
        arg_Owners: CuteTensorLike,
        arg_Values: CuteTensorLike,
        arg_candidates_ActiveCount: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_iteration_Next: CuteTensorLike,
        arg_iteration_Previous: CuteTensorLike,
        arg_Cursor: Addressable,
        arg_Dirty: Addressable,
        first: Boolean,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_iteration_Next, mode=[0])
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Entries_view: GMemWrite[I32] = GMemWrite(arg_Entries, alignment_bytes=4)
        arg_Kind_view: GMemRead[I32] = GMemRead(arg_Kind, alignment_bytes=4)
        arg_Offsets_view: GMemRead[I32] = GMemRead(arg_Offsets, alignment_bytes=4)
        arg_Owners_view: GMemRead[I32] = GMemRead(arg_Owners, alignment_bytes=4)
        arg_Values_view: GMemRead[F32] = GMemRead(arg_Values, alignment_bytes=4)
        arg_candidates_ActiveCount_view: GMemRead[I32] = GMemRead(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        arg_candidates_I_view: GMemRead[I32] = GMemRead(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemRead[F32] = GMemRead(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemRead[F32] = GMemRead(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_Cursor_view: GMemRead[I32] = GMemRead(
            PageCounters(self.spec, arg_Cursor), alignment_bytes=4
        )
        arg_Dirty_view: GMemWrite[I32] = GMemWrite(
            PageFlags(self.spec, arg_Dirty), alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Entries_view,
            arg_Kind_view,
            arg_Offsets_view,
            arg_Owners_view,
            arg_Values_view,
            arg_candidates_ActiveCount_view,
            arg_candidates_I_view,
            arg_integration_scalars_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            arg_Cursor_view,
            arg_Dirty_view,
            first,
            jobs,
        ).launch(
            grid=(jobs, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Entries: GMemWrite[I32],
        arg_Kind: GMemRead[I32],
        arg_Offsets: GMemRead[I32],
        arg_Owners: GMemRead[I32],
        arg_Values: GMemRead[F32],
        arg_candidates_ActiveCount: GMemRead[I32],
        arg_candidates_I: GMemRead[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_iteration_Next: GMemRead[F32],
        arg_iteration_Previous: GMemRead[F32],
        arg_Cursor: GMemRead[I32],
        arg_Dirty: GMemWrite[I32],
        first: Boolean,
        jobs: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            arg_candidates_ActiveCount.load(w),
            jobs * 128,
        ):
            if cutlass.Int32(arg_Kind.load((w, row))) >= 0:
                (ids,) = local_arrays(1, (4,), cutlass.Int32)
                c, gaps = local_arrays(2, (4,))
                dirty = cutlass.Boolean(first)
                for h in cutlass.range_constexpr(4):
                    ids[h] = cutlass.Int32(arg_Owners.load((w, row, h)))
                    c[h] = cutlass.Float32(arg_Values.load((w, row, 4 + h)))
                    if not first:
                        lane_active = c[h] > 0
                        if lane_active:
                            arg_iteration_next_active = arg_iteration_Next.load(
                                (w, ids[h])
                            ) != arg_iteration_Previous.load((w, ids[h]))
                            if arg_iteration_next_active:
                                dirty = True
                if dirty:
                    for h in cutlass.range_constexpr(4):
                        gaps[h] = cutlass.Float32(arg_Values.load((w, row, h)))
                    (bounds,) = local_arrays(1, (4,), cutlass.Float32)
                    pair = DATPairData(arg_Kind.load((w, row)), c, gaps, ids)
                    pair_bounds(
                        w,
                        pair,
                        bounds,
                        arg_candidates_I,
                        arg_integration_scalars,
                        arg_iteration_Next,
                    )
                    for h in cutlass.range_constexpr(4):
                        if c[h] < 0:
                            changed = cutlass.Boolean(first)
                            if not first:
                                changed = bounds[h] != cutlass.Float32(
                                    arg_Bounds.load((w, row, h))
                                )
                            if changed:
                                arg_Bounds.store(bounds[h], (w, row, h))
                                arg_Dirty.store(cutlass.Int32(1), (w, ids[h]))
                            if first:
                                slot = arg_Cursor.load((w, ids[h], cutlass.Int32(1)))
                                arg_Entries.store(
                                    4 * row + h,
                                    (w, arg_Offsets.load((w, ids[h])) + slot),
                                )


@aot_kernel("contact_dat_refine_empty_refresh")
class EmptyRefreshKernel(CuteKernel[OwnerSpec]):
    @classmethod
    def default_spec(cls) -> OwnerSpec:
        return OwnerSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="empty_refresh",
            tensors=(
                SymbolicTensorSpec(
                    "arg_assembly_data_contact_ends",
                    "int32",
                    (
                        SymDim("arg_assembly_data_contact_ends_d0"),
                        SymDim("arg_assembly_data_contact_ends_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (
                        SymDim("arg_history_control_d0"),
                        SymDim("arg_history_control_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "arg_plane_data_counts",
                    "int32",
                    (SymDim("arg_plane_data_counts_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, count: int = 1) -> LaunchConfig:
        assert worlds > 0 and count >= 0
        return LaunchConfig(
            grid=((count + 128) // 128, worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem_bytes=0,
        )

    @cute.jit
    def launch(
        self,
        arg_assembly_data_contact_ends: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_plane_data_counts: CuteTensorLike,
        local_n: Int32,
        local_capacity: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_integration_integers, mode=[0])
        arg_assembly_data_contact_ends_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_contact_ends, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_plane_data_counts_view: GMemRead[I32] = GMemRead(
            arg_plane_data_counts, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_assembly_data_contact_ends_view,
            arg_history_control_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_plane_data_counts_view,
            local_n,
            local_capacity,
            flags,
        ).launch(
            grid=(cute.ceil_div(local_n + 1, 128), worlds, 1),
            block=(self.spec.threads, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_assembly_data_contact_ends: GMemWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_integration_integers: GMemReadWrite[I32],
        arg_integration_status: GMemWrite[I32],
        arg_plane_data_counts: GMemRead[I32],
        local_n: Int32,
        local_capacity: Int32,
        flags: StatusFlags[OwnerSpec],
    ) -> None:
        w = cute.arch.block_idx()[1]
        v = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        clear_contact_slot(
            w,
            v,
            arg_assembly_data_contact_ends,
            arg_history_control,
            arg_integration_integers,
            arg_integration_status,
            arg_plane_data_counts,
            local_n,
            local_capacity,
            flags,
        )


@aot_kernel("contact_dat_refine_planes")
@variants(PlaneSpec(False), PlaneSpec(True))
class PlanesKernel(CuteKernel[PlaneSpec]):
    @classmethod
    def default_spec(cls) -> PlaneSpec:
        return PlaneSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="planes",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor_d0"),
                        SymDim("arg_body_anchor_d1"),
                        SymDim("arg_body_anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_curve",
                    "float32",
                    (
                        SymDim("arg_body_curve_d0"),
                        SymDim("arg_body_curve_d1"),
                        SymDim("arg_body_curve_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_motion",
                    "float32",
                    (
                        SymDim("arg_body_motion_d0"),
                        SymDim("arg_body_motion_d1"),
                        SymDim("arg_body_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement_d0"),
                        SymDim("arg_integration_displacement_d1"),
                        SymDim("arg_integration_displacement_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_table",
                    "float32",
                    (
                        SymDim("arg_plane_data_table_d0"),
                        SymDim("arg_plane_data_table_d1"),
                        SymDim("arg_plane_data_table_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Caps",
                    "float32",
                    (
                        SymDim("arg_iteration_Caps_d0"),
                        SymDim("arg_iteration_Caps_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, remaining: int, worlds: int = 1) -> LaunchConfig:
        assert remaining > 0 and worlds > 0
        return LaunchConfig(
            grid=((remaining + 127) // 128, worlds, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_body_curve: CuteTensorLike,
        arg_body_motion: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_plane_data_table: CuteTensorLike,
        arg_iteration_Caps: Addressable,
        arg_iteration_Next: Addressable,
        plane_count: Int32,
        bodies: Int32,
        first: Int32,
        n: Int32,
        stream: CuteStreamLike,
    ) -> None:
        total = cute.size(arg_iteration_Next, mode=[1])
        remaining = n - first
        if remaining > 0:
            arg_body_anchor_view: GMemRead[F32] = GMemRead(
                arg_body_anchor, alignment_bytes=4
            )
            arg_body_curve_view: GMemRead[F32] = GMemRead(
                arg_body_curve, alignment_bytes=4
            )
            arg_body_motion_view: GMemRead[F32] = GMemRead(
                arg_body_motion, alignment_bytes=4
            )
            arg_candidates_I_view: GMemRead[I32] = GMemRead(
                arg_candidates_I, alignment_bytes=4
            )
            arg_integration_displacement_view: GMemRead[F32] = GMemRead(
                arg_integration_displacement, alignment_bytes=4
            )
            arg_integration_scalars_view: GMemRead[F32] = GMemRead(
                arg_integration_scalars, alignment_bytes=4
            )
            arg_plane_data_table_view: GMemRead[F32] = GMemRead(
                arg_plane_data_table, alignment_bytes=4
            )
            arg_iteration_Caps_view: GMemWrite[F32] = GMemWrite(
                StepMinimum(self.spec, arg_iteration_Caps), alignment_bytes=4
            )
            arg_iteration_Next_view: GMemWrite[F32] = GMemWrite(
                StepMinimum(self.spec, arg_iteration_Next), alignment_bytes=4
            )
            self.kernel(
                arg_body_anchor_view,
                arg_body_curve_view,
                arg_body_motion_view,
                arg_candidates_I_view,
                arg_integration_displacement_view,
                arg_integration_scalars_view,
                arg_plane_data_table_view,
                arg_iteration_Caps_view,
                arg_iteration_Next_view,
                plane_count,
                bodies,
                first,
                n,
                total,
                cute.size(arg_body_anchor, mode=[2]),
            ).launch(
                grid=(
                    cute.ceil_div(remaining, 128),
                    cute.size(arg_iteration_Next, mode=[0]),
                    1,
                ),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_body_curve: GMemRead[F32],
        arg_body_motion: GMemRead[F32],
        arg_candidates_I: GMemRead[I32],
        arg_integration_displacement: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_plane_data_table: GMemRead[F32],
        arg_iteration_Caps: GMemWrite[F32],
        arg_iteration_Next: GMemWrite[F32],
        plane_count: Int32,
        bodies: Int32,
        first: Int32,
        n: Int32,
        total: Int32,
        pose_extent: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        v = first + block * 128 + cute.arch.thread_idx()[0]
        if v < total:
            plane_accept_point(
                w,
                v,
                self.spec.analytic,
                plane_count,
                bodies,
                arg_body_anchor=arg_body_anchor,
                arg_body_curve=arg_body_curve,
                arg_body_motion=arg_body_motion,
                arg_candidates_I=arg_candidates_I,
                arg_integration_displacement=arg_integration_displacement,
                arg_integration_scalars=arg_integration_scalars,
                arg_plane_data_table=arg_plane_data_table,
                arg_iteration_Caps=arg_iteration_Caps,
                arg_iteration_Next=arg_iteration_Next,
                n=n,
                total=total,
                pose_extent=pose_extent,
            )


@aot_kernel("contact_dat_refine_prepare")
@variants(PlaneSpec(False), PlaneSpec(True))
class PrepareKernel(CuteKernel[PlaneSpec]):
    @classmethod
    def default_spec(cls) -> PlaneSpec:
        return PlaneSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="prepare",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor_d0"),
                        SymDim("arg_body_anchor_d1"),
                        SymDim("arg_body_anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_curve",
                    "float32",
                    (
                        SymDim("arg_body_curve_d0"),
                        SymDim("arg_body_curve_d1"),
                        SymDim("arg_body_curve_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_factor",
                    "float32",
                    (
                        SymDim("arg_body_factor_d0"),
                        SymDim("arg_body_factor_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_motion",
                    "float32",
                    (
                        SymDim("arg_body_motion_d0"),
                        SymDim("arg_body_motion_d1"),
                        SymDim("arg_body_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement_d0"),
                        SymDim("arg_integration_displacement_d1"),
                        SymDim("arg_integration_displacement_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_factors",
                    "float32",
                    (
                        SymDim("arg_integration_factors_d0"),
                        SymDim("arg_integration_factors_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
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
                    "arg_iteration_Caps",
                    "float32",
                    (
                        SymDim("arg_iteration_Caps_d0"),
                        SymDim("arg_iteration_Caps_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_table",
                    "float32",
                    (
                        SymDim("arg_plane_data_table_d0"),
                        SymDim("arg_plane_data_table_d1"),
                        SymDim("arg_plane_data_table_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_Sizes",
                    "int32",
                    (
                        SymDim("arg_search_data_Sizes_d0"),
                        SymDim("arg_search_data_Sizes_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, threads: int) -> LaunchConfig:
        assert worlds > 0 and 0 < threads <= 1024
        return LaunchConfig(grid=(worlds, 1, 1), block=(threads, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_body_curve: CuteTensorLike,
        arg_body_factor: CuteTensorLike,
        arg_body_motion: CuteTensorLike,
        arg_candidates_ActiveCount: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_iteration_Caps: Addressable,
        arg_iteration_Next: Addressable,
        arg_iteration_Previous: CuteTensorLike,
        arg_plane_data_table: CuteTensorLike,
        arg_search_data_Sizes: CuteTensorLike,
        threads: Int32,
        empty_mesh: Boolean,
        plane_count: Int32,
        bodies: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_body_curve_view: GMemRead[F32] = GMemRead(arg_body_curve, alignment_bytes=4)
        arg_body_factor_view: GMemWrite[F32] = GMemWrite(
            arg_body_factor, alignment_bytes=4
        )
        arg_body_motion_view: GMemRead[F32] = GMemRead(
            arg_body_motion, alignment_bytes=4
        )
        arg_candidates_ActiveCount_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        arg_candidates_I_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemRead[F32] = GMemRead(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_factors_view: GMemWrite[F32] = GMemWrite(
            arg_integration_factors, alignment_bytes=4
        )
        arg_integration_integers_view: GMemWrite[I32] = GMemWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_iteration_Caps_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Caps, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_plane_data_table_view: GMemRead[F32] = GMemRead(
            arg_plane_data_table, alignment_bytes=4
        )
        arg_search_data_Sizes_view: GMemWrite[I32] = GMemWrite(
            arg_search_data_Sizes, alignment_bytes=4
        )
        self.kernel(
            arg_body_anchor_view,
            arg_body_curve_view,
            arg_body_factor_view,
            arg_body_motion_view,
            arg_candidates_ActiveCount_view,
            arg_candidates_I_view,
            arg_integration_displacement_view,
            arg_integration_factors_view,
            arg_integration_integers_view,
            arg_integration_scalars_view,
            arg_integration_status_view,
            arg_iteration_Caps_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            arg_plane_data_table_view,
            arg_search_data_Sizes_view,
            empty_mesh,
            plane_count,
            bodies,
            StepMinimum(self.spec, arg_iteration_Caps),
            StepMinimum(self.spec, arg_iteration_Next),
            cute.size(arg_integration_factors, mode=[1]),
            cute.size(arg_iteration_Next, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
        ).launch(
            grid=(cute.size(arg_iteration_Next, mode=[0]), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_body_curve: GMemRead[F32],
        arg_body_factor: GMemWrite[F32],
        arg_body_motion: GMemRead[F32],
        arg_candidates_ActiveCount: GMemWrite[I32],
        arg_candidates_I: GMemReadWrite[I32],
        arg_integration_displacement: GMemRead[F32],
        arg_integration_factors: GMemWrite[F32],
        arg_integration_integers: GMemWrite[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        arg_iteration_Caps: GMemWrite[F32],
        arg_iteration_Next: GMemReadWrite[F32],
        arg_iteration_Previous: GMemWrite[F32],
        arg_plane_data_table: GMemRead[F32],
        arg_search_data_Sizes: GMemWrite[I32],
        empty_mesh: Boolean,
        plane_count: Int32,
        bodies: Int32,
        arg_iteration_Caps_minimum: StepMinimum[PlaneSpec],
        arg_iteration_Next_minimum: StepMinimum[PlaneSpec],
        n: Int32,
        total: Int32,
        pose_extent: Int32,
    ) -> None:
        w = cute.arch.block_idx()[0]
        v = cute.arch.thread_idx()[0]
        initialize_vertex(
            w,
            v,
            arg_candidates_ActiveCount=arg_candidates_ActiveCount,
            arg_integration_integers=arg_integration_integers,
            arg_integration_status=arg_integration_status,
            arg_iteration_Caps=arg_iteration_Caps,
            arg_iteration_Next=arg_iteration_Next,
            arg_iteration_Previous=arg_iteration_Previous,
            arg_search_data_Sizes=arg_search_data_Sizes,
            extent=total,
        )
        # No feature rows are produced for an empty mesh. Clear the count
        # before the block lends the table to plane and factor evaluation.
        if empty_mesh and v == 0:
            arg_candidates_I.store(0, (w, Field.candidate_count))
        cute.arch.sync_threads()
        metadata: GMemRead[I32] = GMemRead(
            BorrowedIntegers(self.spec, arg_candidates_I), alignment_bytes=4
        )
        if v < n:
            plane_accept_point(
                w,
                v,
                self.spec.analytic,
                plane_count,
                bodies,
                arg_body_anchor=arg_body_anchor,
                arg_body_curve=arg_body_curve,
                arg_body_motion=arg_body_motion,
                arg_candidates_I=metadata,
                arg_integration_displacement=arg_integration_displacement,
                arg_integration_scalars=arg_integration_scalars,
                arg_iteration_Caps=GMemWrite(
                    arg_iteration_Caps_minimum, alignment_bytes=4
                ),
                arg_iteration_Next=GMemWrite(
                    arg_iteration_Next_minimum, alignment_bytes=4
                ),
                arg_plane_data_table=arg_plane_data_table,
                n=n,
                total=total,
                pose_extent=pose_extent,
            )
        if empty_mesh:
            cute.arch.sync_threads()
            if v < total:
                publish_factors(
                    w,
                    v,
                    arg_body_factor=arg_body_factor,
                    arg_candidates_I=metadata,
                    arg_integration_factors=arg_integration_factors,
                    arg_iteration_Next=arg_iteration_Next,
                    extent=n,
                )
