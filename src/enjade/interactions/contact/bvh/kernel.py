"""Stable median BVH topology and immutable query scheduling on device."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.preparation.common import block_sort
from enjade.core.fields.spec import Field
from enjade.interactions.contact.bvh.common import bounds
from enjade.interactions.contact.bvh.components import LeafRanks
from enjade.interactions.contact.bvh.spec import QuerySpec, TreeSpec


@aot_kernel("bvh_centers")
class CentersKernel(CuteKernel[TreeSpec]):
    @classmethod
    def default_spec(cls) -> TreeSpec:
        return TreeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="centers",
            tensors=(
                SymbolicTensorSpec(
                    "Rest",
                    "float32",
                    (
                        SymDim("Rest0"),
                        SymDim("Rest1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Primitives",
                    "int32",
                    (
                        SymDim("Primitives0"),
                        SymDim("Primitives1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Centers",
                    "float32",
                    (
                        SymDim("Centers0"),
                        SymDim("Centers1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        Rest: CuteTensorLike,
        Primitives: CuteTensorLike,
        Centers: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Primitives, mode=[0])
        if n > 0:
            Rest_view: GMemRead[F32] = GMemRead(Rest, alignment_bytes=4)
            Primitives_view: GMemRead[I32] = GMemRead(Primitives, alignment_bytes=4)
            Centers_view: GMemWrite[F32] = GMemWrite(Centers, alignment_bytes=4)
            self.kernel(
                Rest_view,
                Primitives_view,
                Centers_view,
                cute.size(Primitives, mode=[0]),
                cute.size(Primitives, mode=[1]),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        Rest: GMemRead[F32],
        Primitives: GMemRead[I32],
        Centers: GMemWrite[F32],
        primitives_extent0: Int32,
        primitives_extent1: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            i = _block * 128 + _lane
            if i < primitives_extent0:
                for k in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    for c in cutlass.range(primitives_extent1):
                        value += Rest.load((cutlass.Int32(Primitives.load((i, c))), k))
                    Centers.store(
                        cute.math.div(value, cutlass.Float32(primitives_extent1)),
                        (i, k),
                    )


@aot_kernel("bvh_bvh_level")
class BvhLevelKernel(CuteKernel[TreeSpec]):
    @classmethod
    def default_spec(cls) -> TreeSpec:
        return TreeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="bvh_level",
            tensors=(
                SymbolicTensorSpec(
                    "Centers",
                    "float32",
                    (
                        SymDim("Centers0"),
                        SymDim("Centers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Current",
                    "int32",
                    (SymDim("Current0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Queue",
                    "int32",
                    (
                        SymDim("Queue0"),
                        SymDim("Queue1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tree",
                    "int32",
                    (
                        SymDim("Tree0"),
                        SymDim("Tree1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "LevelMap",
                    "int32",
                    (SymDim("LevelMap0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Keys",
                    "uint32",
                    (
                        SymDim("Keys0"),
                        SymDim("Keys1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        Centers: CuteTensorLike,
        Current: CuteTensorLike,
        Queue: CuteTensorLike,
        Tree: CuteTensorLike,
        LevelMap: CuteTensorLike,
        Keys: CuteTensorLike,
        level: Int32,
        local_sort: Int32,
        internal_offset: Int32,
        last_internal: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cutlass.Int32(1) << level
        if n > 0:
            Centers_view: GMemRead[F32] = GMemRead(Centers, alignment_bytes=4)
            Current_view: GMemReadWrite[I32] = GMemReadWrite(Current, alignment_bytes=4)
            Queue_view: GMemReadWrite[I32] = GMemReadWrite(Queue, alignment_bytes=4)
            Tree_view: GMemWrite[I32] = GMemWrite(Tree, alignment_bytes=4)
            LevelMap_view: GMemWrite[I32] = GMemWrite(LevelMap, alignment_bytes=4)
            Keys_view: GMemReadWrite[U32] = GMemReadWrite(Keys, alignment_bytes=4)
            self.kernel(
                Centers_view,
                Current_view,
                Queue_view,
                Tree_view,
                LevelMap_view,
                Keys_view,
                level,
                local_sort,
                internal_offset,
                last_internal,
                cute.size(Centers, mode=[0]),
                cute.size(Keys, mode=[1]),
            ).launch(grid=(n, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        Centers: GMemRead[F32],
        Current: GMemReadWrite[I32],
        Queue: GMemReadWrite[I32],
        Tree: GMemWrite[I32],
        LevelMap: GMemWrite[I32],
        Keys: GMemReadWrite[U32],
        level: Int32,
        local_sort: Int32,
        internal_offset: Int32,
        last_internal: Int32,
        centers_extent0: Int32,
        keys_extent1: Int32,
    ) -> None:
        smem = cutlass.utils.SmemAllocator()
        axis = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), 4
        )
        indices = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)), 4
        )
        identities = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)), 4
        )
        job = cute.arch.block_idx()[0]
        q = (cutlass.Int32(1) << level) - 1 + job
        first, last, node = (cutlass.Int32(0), centers_extent0, cutlass.Int32(0))
        if level != 0:
            first, last, node = (
                cutlass.Int32(Queue.load((q, 0))),
                cutlass.Int32(Queue.load((q, 1))),
                cutlass.Int32(Queue.load((q, 2))),
            )
        if first >= 0:
            size = last - first
            minimum, maximum = bounds(Centers, Current, first, size)
            if cute.arch.thread_idx()[0] == 0:
                axis[0] = 0
                extent = cutlass.Float32(maximum[0] - minimum[0])
                for k in cutlass.range_constexpr(1, 3):
                    if maximum[k] - minimum[k] > extent:
                        extent = maximum[k] - minimum[k]
                        axis[0] = k
                Tree.store(-1, (node, 0))
                Tree.store(-1, (node, 1))
                Tree.store(-1, (node, 3))
                Tree.store(node + 2 * size - 1, (node, 2))
                if size == 1:
                    Tree.store(cutlass.Int32(Current.load(first)), (node, 3))
                    LevelMap.store(node, first)
                else:
                    if internal_offset >= 0:
                        rank = first - job if level == last_internal else job
                        LevelMap.store(node, internal_offset + rank)
                    middle = first + size // 2
                    Tree.store(node + 1, (node, 0))
                    Tree.store(node + 2 * (size // 2), (node, 1))
                    Queue.store(first, (2 * q + 1, 0))
                    Queue.store(middle, (2 * q + 1, 1))
                    Queue.store(node + 1, (2 * q + 1, 2))
                    Queue.store(middle, (2 * q + 2, 0))
                    Queue.store(last, (2 * q + 2, 1))
                    Queue.store(node + 2 * (size // 2), (2 * q + 2, 2))
            cute.arch.sync_threads()
            for block in cutlass.range(cute.ceil_div(size, 128)):
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
                ):
                    row = first + block * 128 + lane
                    if row < last:
                        value = cutlass.Float32(
                            Centers.load((cutlass.Int32(Current.load(row)), axis[0]))
                        )
                        bits = (cutlass.Float32(0) if value == 0 else value).bitcast(
                            cutlass.Uint32
                        )
                        ordered = (
                            cutlass.Uint32(4294967295) ^ cutlass.Uint32(bits)
                            if bits >> cutlass.Uint32(31) != 0
                            else bits ^ cutlass.Uint32(2147483648)
                        )
                        Keys.store(cutlass.Uint32(first), (row, 0))
                        Keys.store(ordered if size > 1 else cutlass.Uint32(0), (row, 1))
            cute.arch.sync_threads()
            if local_sort != 0:
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
                ):
                    indices[lane] = (
                        first + lane if first + lane < last else centers_extent0
                    )
                cute.arch.sync_threads()
                block_sort(Keys, indices, centers_extent0, keys_extent1, False)
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
                ):
                    if first + lane < last:
                        identities[lane] = Current.load(indices[lane])
                cute.arch.sync_threads()
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
                ):
                    if first + lane < last:
                        Current.store(identities[lane], first + lane)


@aot_kernel("bvh_leaf_ranks")
class LeafRanksKernel(CuteKernel[TreeSpec]):
    @classmethod
    def default_spec(cls) -> TreeSpec:
        return TreeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="leaf_ranks",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (SymDim("I0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tree",
                    "int32",
                    (
                        SymDim("Tree0"),
                        SymDim("Tree1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Leaves",
                    "int32",
                    (SymDim("Leaves0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rank",
                    "int32",
                    (SymDim("Rank0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        I: CuteTensorLike,
        Tree: CuteTensorLike,
        Leaves: CuteTensorLike,
        Rank: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Leaves, mode=[0])
        if n > 0:
            I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
            Tree_view: GMemRead[I32] = GMemRead(Tree, alignment_bytes=4)
            Leaves_view: GMemRead[I32] = GMemRead(Leaves, alignment_bytes=4)
            Rank_view: GMemWrite[I32] = GMemWrite(
                LeafRanks(self.spec, Rank.iterator, cutlass.Int32(Rank.stride[0])),
                alignment_bytes=4,
            )
            self.kernel(
                I_view, Tree_view, Leaves_view, Rank_view, cute.size(Leaves, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        I: GMemRead[I32],
        Tree: GMemRead[I32],
        Leaves: GMemRead[I32],
        Rank: GMemWrite[I32],
        leaves_extent0: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            row = _block * 128 + _lane
            if row < leaves_extent0:
                triangle = cutlass.Int32(
                    Tree.load((cutlass.Int32(Leaves.load(row)), 3))
                )
                for k in cutlass.range_constexpr(3):
                    vertex = cutlass.Int32(
                        I.load(
                            cutlass.Int32(I.load(Field.surface_tri_indices))
                            + 3 * triangle
                            + k
                        )
                    )
                    Rank.store(cutlass.Int32(row), vertex)


@aot_kernel("bvh_query_extent")
class QueryExtentKernel(CuteKernel[TreeSpec]):
    @classmethod
    def default_spec(cls) -> TreeSpec:
        return TreeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="query_extent",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (SymDim("I0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rest",
                    "float32",
                    (
                        SymDim("Rest0"),
                        SymDim("Rest1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Extent",
                    "float32",
                    (SymDim("Extent0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        I: CuteTensorLike,
        Rest: CuteTensorLike,
        Extent: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = 1
        if n > 0:
            I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
            Rest_view: GMemRead[F32] = GMemRead(Rest, alignment_bytes=4)
            Extent_view: GMemWrite[F32] = GMemWrite(Extent, alignment_bytes=4)
            self.kernel(I_view, Rest_view, Extent_view).launch(
                grid=(n, 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self, I: GMemRead[I32], Rest: GMemRead[F32], Extent: GMemWrite[F32]
    ) -> None:
        lo, hi = bounds(
            Rest,
            I,
            I.load(Field.collision_vertices),
            I.load(Field.collision_vertex_count),
        )
        if cute.arch.thread_idx()[0] == 0:
            width = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                Extent.store(lo[k], k)
                width = max(width, hi[k] - lo[k])
            Extent.store(width, 3)


@aot_kernel("bvh_query_keys")
class QueryKeysKernel(CuteKernel[TreeSpec]):
    @classmethod
    def default_spec(cls) -> TreeSpec:
        return TreeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="query_keys",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (SymDim("I0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rest",
                    "float32",
                    (
                        SymDim("Rest0"),
                        SymDim("Rest1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rank",
                    "int32",
                    (SymDim("Rank0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Extent",
                    "float32",
                    (SymDim("Extent0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Keys",
                    "uint32",
                    (
                        SymDim("Keys0"),
                        SymDim("Keys1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        I: CuteTensorLike,
        Rest: CuteTensorLike,
        Rank: CuteTensorLike,
        Extent: CuteTensorLike,
        Keys: CuteTensorLike,
        leaf_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Keys, mode=[0])
        if n > 0:
            I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
            Rest_view: GMemRead[F32] = GMemRead(Rest, alignment_bytes=4)
            Rank_view: GMemRead[I32] = GMemRead(Rank, alignment_bytes=4)
            Extent_view: GMemRead[F32] = GMemRead(Extent, alignment_bytes=4)
            Keys_view: GMemWrite[U32] = GMemWrite(Keys, alignment_bytes=4)
            self.kernel(
                I_view,
                Rest_view,
                Rank_view,
                Extent_view,
                Keys_view,
                leaf_count,
                cute.size(Keys, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        I: GMemRead[I32],
        Rest: GMemRead[F32],
        Rank: GMemRead[I32],
        Extent: GMemRead[F32],
        Keys: GMemWrite[U32],
        leaf_count: Int32,
        keys_extent0: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            row = _block * 128 + _lane
            if row < keys_extent0 and row < cutlass.Int32(
                I.load(Field.collision_vertex_count)
            ):
                vertex = cutlass.Int32(
                    I.load(cutlass.Int32(I.load(Field.collision_vertices)) + row)
                )
                code = cutlass.Uint64(0)
                if (
                    cutlass.Int32(Rank.load(vertex)) >= leaf_count
                    and cutlass.Float32(Extent.load(3)) > 0
                ):
                    for k in cutlass.range_constexpr(3):
                        relative = (
                            Rest.load((vertex, k)) - Extent.load(k)
                        ) / Extent.load(3)
                        bits = cutlass.Uint64(
                            cute.math.floor(relative * cutlass.Float32((1 << 21) - 1))
                        )
                        # Spread the 21 coordinate bits across every third Morton bit.
                        masks = (
                            8725724278095871,
                            8725728556220671,
                            1157144660301377551,
                            1207822528635744451,
                            1317624576693539401,
                        )
                        for step in cutlass.range_constexpr(5):
                            bits = (
                                bits | bits << cutlass.Uint64(32 >> step)
                            ) & cutlass.Uint64(masks[step])
                        code |= bits << cutlass.Uint64(k)
                Keys.store(cutlass.Uint32(Rank.load(vertex)), (row, 0))
                Keys.store(cutlass.Uint32(code >> cutlass.Uint64(32)), (row, 1))
                Keys.store(cutlass.Uint32(code & cutlass.Uint64(4294967295)), (row, 2))
                Keys.store(cutlass.Uint32(vertex), (row, 3))
            elif row < keys_extent0:
                for k in cutlass.range_constexpr(4):
                    Keys.store(cutlass.Uint32(4294967295), (row, k))


@aot_kernel("bvh_query_plan")
@variants(QuerySpec(0), QuerySpec(1))
class QueryPlanKernel(CuteKernel[QuerySpec]):
    @classmethod
    def default_spec(cls) -> QuerySpec:
        return QuerySpec(0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"query_plan_{self.spec.kind}",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (SymDim("I0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tree",
                    "int32",
                    (
                        SymDim("Tree0"),
                        SymDim("Tree1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Leaves",
                    "int32",
                    (SymDim("Leaves0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Order",
                    "int32",
                    (SymDim("Order0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Plan",
                    "int32",
                    (
                        SymDim("Plan0"),
                        SymDim("Plan1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        I: CuteTensorLike,
        Tree: CuteTensorLike,
        Leaves: CuteTensorLike,
        Order: CuteTensorLike,
        Plan: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Order, mode=[0]) + (8 if self.spec.kind == 0 else 2)
        if n > 0:
            I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
            Tree_view: GMemRead[I32] = GMemRead(Tree, alignment_bytes=4)
            Leaves_view: GMemRead[I32] = GMemRead(Leaves, alignment_bytes=4)
            Order_view: GMemRead[I32] = GMemRead(Order, alignment_bytes=4)
            Plan_view: GMemWrite[I32] = GMemWrite(Plan, alignment_bytes=4)
            self.kernel(
                I_view,
                Tree_view,
                Leaves_view,
                Order_view,
                Plan_view,
                cute.size(Order, mode=[0]),
                cute.size(Tree, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        I: GMemRead[I32],
        Tree: GMemRead[I32],
        Leaves: GMemRead[I32],
        Order: GMemRead[I32],
        Plan: GMemWrite[I32],
        order_extent0: Int32,
        tree_extent0: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            row = _block * 128 + _lane
            if row < order_extent0:
                if self.spec.kind == 0:
                    Plan.store(
                        I.load(
                            cutlass.Int32(I.load(Field.collision_vertices))
                            + cutlass.Int32(Order.load(row))
                        )
                        if row < cutlass.Int32(I.load(Field.collision_vertex_count))
                        else 0,
                        (row, 0),
                    )
                    Plan.store(0, (row, 1))
                else:
                    Plan.store(
                        Tree.load((cutlass.Int32(Leaves.load(row)), 3)), (row, 0)
                    )
                    Plan.store(cutlass.Int32(Leaves.load(row)) + 1, (row, 1))
            elif row < order_extent0 + (8 if self.spec.kind == 0 else 2):
                part = row - order_extent0
                node = cutlass.Int32(0)
                for depth in cutlass.range_constexpr(3 if self.spec.kind == 0 else 1):
                    branch = part >> (2 if self.spec.kind == 0 else 0) - depth & 1
                    if node < tree_extent0:
                        if cutlass.Int32(Tree.load((node, 3))) < 0:
                            child = cutlass.Int32(Tree.load((node, branch)))
                            node = child if child >= 0 else tree_extent0
                        elif branch != 0:
                            node = tree_extent0
                Plan.store(node, (row, 0))
                Plan.store(
                    Tree.load((min(node, tree_extent0 - 1), 2))
                    if node < tree_extent0
                    else tree_extent0,
                    (row, 1),
                )
