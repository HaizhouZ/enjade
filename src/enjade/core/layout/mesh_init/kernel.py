"""Element and vertex operations on compiled model arrays."""

from __future__ import annotations

from cutlass.cute import Boolean, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import (
    F32,
    F64,
    I32,
    I64,
    U32,
    CuteStreamLike,
    CuteTensorLike,
    IndexLike,
)

from enjade.backend.device.common import key_lower_bound
from enjade.backend.device.components import AtomicCounts, AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cofactor, determinant, nextafter
from enjade.backend.math.spec import RealLike
from enjade.backend.views.common import local_arrays
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.core.layout.mesh_init.components import (
    ComponentParents,
    EdgeIncidence,
    IndexReport,
    ShellReport,
)
from enjade.core.layout.mesh_init.spec import ComparisonSpec, MeshSpec
from enjade.core.layout.mesh_init.workspace import ReductionWorkspace


@aot_kernel("mesh_plate_bending_kernel")
class PlateBendingKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="plate_bending_kernel",
            tensors=(
                SymbolicTensorSpec(
                    "TriIndices",
                    "int32",
                    (
                        SymDim("TriIndices0"),
                        SymDim("TriIndices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "TriAreas",
                    "float32",
                    (SymDim("TriAreas0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "EdgeIndices",
                    "int32",
                    (
                        SymDim("EdgeIndices0"),
                        SymDim("EdgeIndices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "EdgeRestLength",
                    "float32",
                    (SymDim("EdgeRestLength0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "EdgeBendingProperties",
                    "float32",
                    (
                        SymDim("EdgeBendingProperties0"),
                        SymDim("EdgeBendingProperties1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Offsets",
                    "int32",
                    (SymDim("Offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Entries",
                    "int32",
                    (SymDim("Entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        TriIndices: CuteTensorLike,
        TriAreas: CuteTensorLike,
        EdgeIndices: CuteTensorLike,
        EdgeRestLength: CuteTensorLike,
        EdgeBendingProperties: CuteTensorLike,
        Offsets: CuteTensorLike,
        Entries: CuteTensorLike,
        modulus: RealLike,
        damping: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(EdgeIndices, mode=[0])
        if n > 0:
            TriIndices_view: GMemRead[I32] = GMemRead(TriIndices, alignment_bytes=4)
            TriAreas_view: GMemRead[F32] = GMemRead(TriAreas, alignment_bytes=4)
            EdgeIndices_view: GMemRead[I32] = GMemRead(EdgeIndices, alignment_bytes=4)
            EdgeRestLength_view: GMemRead[F32] = GMemRead(
                EdgeRestLength, alignment_bytes=4
            )
            EdgeBendingProperties_view: GMemReadWrite[F32] = GMemReadWrite(
                EdgeBendingProperties, alignment_bytes=4
            )
            Offsets_view: GMemRead[I32] = GMemRead(Offsets, alignment_bytes=4)
            Entries_view: GMemRead[I32] = GMemRead(Entries, alignment_bytes=4)
            self.kernel(
                TriIndices_view,
                TriAreas_view,
                EdgeIndices_view,
                EdgeRestLength_view,
                EdgeBendingProperties_view,
                Offsets_view,
                Entries_view,
                modulus,
                damping,
                cute.size(EdgeIndices, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        TriIndices: GMemRead[I32],
        TriAreas: GMemRead[F32],
        EdgeIndices: GMemRead[I32],
        EdgeRestLength: GMemRead[F32],
        EdgeBendingProperties: GMemReadWrite[F32],
        Offsets: GMemRead[I32],
        Entries: GMemRead[I32],
        modulus: RealLike,
        damping: RealLike,
        edgeindices_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            edge = _block * 128 + _lane
            if edge < edgeindices_extent0:
                if cutlass.Int32(EdgeIndices.load((edge, 1))) >= 0:
                    u, v = (
                        cutlass.Int32(EdgeIndices.load((edge, 2))),
                        cutlass.Int32(EdgeIndices.load((edge, 3))),
                    )
                    area = cutlass.Float32(0)
                    entry = cutlass.Int32(Offsets.load(u))
                    while entry < cutlass.Int32(Offsets.load(u + 1)):
                        triangle = cutlass.Int32(Entries.load(entry)) // 3
                        contains = cutlass.Boolean(False)
                        for i in cutlass.range_constexpr(3):
                            contains = contains or TriIndices.load((triangle, i)) == v
                        if contains:
                            area += cutlass.Float32(TriAreas.load(triangle))
                        entry += 1
                    EdgeBendingProperties.store(
                        cutlass.Float32(
                            modulus * cutlass.Float32(EdgeRestLength.load(edge)) / area
                        ),
                        (edge, 0),
                    )
                EdgeBendingProperties.store(
                    cutlass.Float32(
                        EdgeBendingProperties.load((edge, 0)) * cutlass.Float32(damping)
                    ),
                    (edge, 1),
                )


@aot_kernel("mesh_tag_components")
class TagComponentsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tag_components",
            tensors=(
                SymbolicTensorSpec(
                    "parent",
                    "int32",
                    (SymDim("parent0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        parent: CuteTensorLike,
        flags: CuteTensorLike,
        first: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(parent, mode=[0])
        if n > 0:
            parent_view: GMemRead[I32] = GMemRead(parent, alignment_bytes=4)
            flags_view: GMemReadWrite[I32] = GMemReadWrite(flags, alignment_bytes=4)
            self.kernel(
                parent_view, flags_view, first, cute.size(parent, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        parent: GMemRead[I32],
        flags: GMemReadWrite[I32],
        first: IndexLike,
        parent_extent0: IndexLike,
    ) -> None:
        vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if vertex < parent_extent0:
            root = cutlass.Int32(vertex)
            while parent.load(root) != root:
                root = parent.load(root)
            flags.store(flags.load(vertex) & 3 | first + root + 1 << 2, vertex)


@aot_kernel("mesh_component_keys")
class ComponentKeysKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="component_keys",
            tensors=(
                SymbolicTensorSpec(
                    "Parent",
                    "int32",
                    (SymDim("Parent0"),),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Parent: CuteTensorLike, Keys: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Parent, mode=[0])
        if n > 0:
            Parent_view: GMemRead[I32] = GMemRead(Parent, alignment_bytes=4)
            Keys_view: GMemWrite[U32] = GMemWrite(Keys, alignment_bytes=4)
            self.kernel(Parent_view, Keys_view, cute.size(Parent, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Parent: GMemRead[I32], Keys: GMemWrite[U32], parent_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < parent_extent0:
            root = cutlass.Int32(index)
            while cutlass.Int32(Parent.load(root)) != root:
                root = cutlass.Int32(Parent.load(root))
            Keys.store(cutlass.Uint32(root), (index, 0))


@aot_kernel("mesh_topology_keys")
class TopologyKeysKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="topology_keys",
            tensors=(
                SymbolicTensorSpec(
                    "Edges",
                    "int32",
                    (
                        SymDim("Edges0"),
                        SymDim("Edges1"),
                    ),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Edges: CuteTensorLike, Keys: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Edges, mode=[0])
        if n > 0:
            Edges_view: GMemRead[I32] = GMemRead(Edges, alignment_bytes=4)
            Keys_view: GMemWrite[U32] = GMemWrite(Keys, alignment_bytes=4)
            self.kernel(Edges_view, Keys_view, cute.size(Edges, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Edges: GMemRead[I32], Keys: GMemWrite[U32], edges_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < edges_extent0:
            u, v = (
                cutlass.Int32(Edges.load((index, 2))),
                cutlass.Int32(Edges.load((index, 3))),
            )
            if u == v:
                v = -1 - index
            Keys.store(cutlass.Uint32(min(u, v)), (index, 0))
            Keys.store(cutlass.Uint32(max(u, v)), (index, 1))


@aot_kernel("mesh_pack_vertices")
class PackVerticesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pack_vertices",
            tensors=(
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Prefix",
                    "int32",
                    (SymDim("Prefix0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Vertices",
                    "int32",
                    (SymDim("Vertices0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Meta",
                    "int32",
                    (SymDim("Meta0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Mask: CuteTensorLike,
        Prefix: CuteTensorLike,
        Vertices: CuteTensorLike,
        Meta: CuteTensorLike,
        slot: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Mask, mode=[0])
        if n > 0:
            Mask_view: GMemRead[I32] = GMemRead(Mask, alignment_bytes=4)
            Prefix_view: GMemRead[I32] = GMemRead(Prefix, alignment_bytes=4)
            Vertices_view: GMemWrite[I32] = GMemWrite(Vertices, alignment_bytes=4)
            Meta_view: GMemWrite[I32] = GMemWrite(Meta, alignment_bytes=4)
            self.kernel(
                Mask_view,
                Prefix_view,
                Vertices_view,
                Meta_view,
                slot,
                cute.size(Mask, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Mask: GMemRead[I32],
        Prefix: GMemRead[I32],
        Vertices: GMemWrite[I32],
        Meta: GMemWrite[I32],
        slot: IndexLike,
        mask_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < mask_extent0:
            active = cutlass.Int32(Prefix.load(index))
            if cutlass.Int32(Mask.load(index)) != 0:
                Vertices.store(index, active - 1)
            else:
                Vertices.store(index, mask_extent0 - 1 - index + active)
            if index == mask_extent0 - 1:
                Meta.store(cutlass.Int32(Prefix.load(index)), slot)


@aot_kernel("mesh_body_points")
class BodyPointsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_points",
            tensors=(
                SymbolicTensorSpec(
                    "Points",
                    "float32",
                    (
                        SymDim("Points0"),
                        SymDim("Points1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Pose",
                    "float32",
                    (SymDim("Pose0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "float32",
                    (
                        SymDim("Result0"),
                        SymDim("Result1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Points: CuteTensorLike,
        Pose: CuteTensorLike,
        Result: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Points, mode=[0])
        if n > 0:
            Points_view: GMemRead[F32] = GMemRead(Points, alignment_bytes=4)
            Pose_view: GMemRead[F32] = GMemRead(Pose, alignment_bytes=4)
            Result_view: GMemWrite[F32] = GMemWrite(Result, alignment_bytes=4)
            self.kernel(
                Points_view, Pose_view, Result_view, cute.size(Points, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Points: GMemRead[F32],
        Pose: GMemRead[F32],
        Result: GMemWrite[F32],
        points_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < points_extent0:
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                r = cute.make_rmem_tensor(
                    cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
                )
                for i in cutlass.range_constexpr(4):
                    q[i] = cutlass.Float32(Pose.load(3 + i))
                quaternion_matrix(q, r)
                for i in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    for j in cutlass.range_constexpr(3):
                        value += cutlass.Float32(Points.load((index, j))) * r[i, j]
                    Result.store(
                        cutlass.Float32(value + cutlass.Float32(Pose.load(i))),
                        (index, i),
                    )


@aot_kernel("mesh_offset_indices")
class OffsetIndicesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="offset_indices",
            tensors=(
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (
                        SymDim("Rows0"),
                        SymDim("Rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Indices",
                    "int32",
                    (
                        SymDim("Indices0"),
                        SymDim("Indices1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Rows: CuteTensorLike,
        Indices: CuteTensorLike,
        offset: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Rows, mode=[0])
        if n > 0:
            Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
            Indices_view: GMemWrite[I32] = GMemWrite(Indices, alignment_bytes=4)
            self.kernel(
                Rows_view,
                Indices_view,
                offset,
                cute.size(Rows, mode=[0]),
                cute.size(Rows, mode=[1]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Rows: GMemRead[I32],
        Indices: GMemWrite[I32],
        offset: IndexLike,
        rows_extent0: IndexLike,
        rows_extent1: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < rows_extent0:
                for i in cutlass.range(rows_extent1):
                    value = cutlass.Int32(Rows.load((index, i)))
                    Indices.store(value if value < 0 else value + offset, (index, i))


@aot_kernel("mesh_collision_filter")
class CollisionFilterKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="collision_filter",
            tensors=(
                SymbolicTensorSpec(
                    "Ids",
                    "int32",
                    (
                        SymDim("Ids0"),
                        SymDim("Ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Filter",
                    "int32",
                    (
                        SymDim("Filter0"),
                        SymDim("Filter1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Ids: CuteTensorLike, Filter: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Ids, mode=[0])
        if n > 0:
            Ids_view: GMemRead[I32] = GMemRead(Ids, alignment_bytes=4)
            Filter_view: GMemWrite[I32] = GMemWrite(Filter, alignment_bytes=4)
            self.kernel(Ids_view, Filter_view, cute.size(Ids, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Ids: GMemRead[I32], Filter: GMemWrite[I32], ids_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < ids_extent0:
            parent, child = (
                cutlass.Int32(Ids.load((index, 0))),
                cutlass.Int32(Ids.load((index, 1))),
            )
            if parent >= 0 and Ids.load((index, 2)) == 0:
                Filter.store(1, (parent, child))
                Filter.store(1, (child, parent))


@aot_kernel("mesh_rigid_edges")
class RigidEdgesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="rigid_edges",
            tensors=(
                SymbolicTensorSpec(
                    "Keys",
                    "uint32",
                    (
                        SymDim("Keys0"),
                        SymDim("Keys1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Reps",
                    "int32",
                    (SymDim("Reps0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Edges",
                    "int32",
                    (
                        SymDim("Edges0"),
                        SymDim("Edges1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Keys: CuteTensorLike,
        Reps: CuteTensorLike,
        Edges: CuteTensorLike,
        offset: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Edges, mode=[0])
        if n > 0:
            Keys_view: GMemRead[U32] = GMemRead(Keys, alignment_bytes=4)
            Reps_view: GMemRead[I32] = GMemRead(Reps, alignment_bytes=4)
            Edges_view: GMemWrite[I32] = GMemWrite(Edges, alignment_bytes=4)
            self.kernel(
                Keys_view, Reps_view, Edges_view, offset, cute.size(Edges, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Keys: GMemRead[U32],
        Reps: GMemRead[I32],
        Edges: GMemWrite[I32],
        offset: IndexLike,
        edges_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < edges_extent0:
                Edges.store(-1, (index, 0))
                Edges.store(-1, (index, 1))
                Edges.store(
                    cutlass.Int32(Keys.load((cutlass.Int32(Reps.load(index)), 0)))
                    + offset,
                    (index, 2),
                )
                Edges.store(
                    cutlass.Int32(Keys.load((cutlass.Int32(Reps.load(index)), 1)))
                    + offset,
                    (index, 3),
                )


@aot_kernel("mesh_solid_mass")
class SolidMassKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solid_mass",
            tensors=(
                SymbolicTensorSpec(
                    "Q",
                    "float32",
                    (
                        SymDim("Q0"),
                        SymDim("Q1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tet",
                    "int32",
                    (
                        SymDim("Tet0"),
                        SymDim("Tet1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Offsets",
                    "int32",
                    (SymDim("Offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Entries",
                    "int32",
                    (SymDim("Entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mass",
                    "float32",
                    (SymDim("Mass0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Q: CuteTensorLike,
        Tet: CuteTensorLike,
        Offsets: CuteTensorLike,
        Entries: CuteTensorLike,
        Mass: CuteTensorLike,
        density: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Mass, mode=[0])
        if n > 0:
            Q_view: GMemRead[F32] = GMemRead(Q, alignment_bytes=4)
            Tet_view: GMemRead[I32] = GMemRead(Tet, alignment_bytes=4)
            Offsets_view: GMemRead[I32] = GMemRead(Offsets, alignment_bytes=4)
            Entries_view: GMemRead[I32] = GMemRead(Entries, alignment_bytes=4)
            Mass_view: GMemWrite[F32] = GMemWrite(Mass, alignment_bytes=4)
            self.kernel(
                Q_view,
                Tet_view,
                Offsets_view,
                Entries_view,
                Mass_view,
                density,
                cute.size(Mass, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Q: GMemRead[F32],
        Tet: GMemRead[I32],
        Offsets: GMemRead[I32],
        Entries: GMemRead[I32],
        Mass: GMemWrite[F32],
        density: RealLike,
        mass_extent0: IndexLike,
    ) -> None:
        vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if vertex < mass_extent0:
            value = cutlass.Float64(0)
            edges = cute.make_rmem_tensor((3, 3), cutlass.Float64)
            entry = cutlass.Int32(Offsets.load(vertex))
            while entry < cutlass.Int32(Offsets.load(vertex + 1)):
                cell = cutlass.Int32(Entries.load(entry)) // 4
                for i in cutlass.range_constexpr(3):
                    origin = cutlass.Float64(Q.load((Tet.load((cell, 0)), i)))
                    for j in cutlass.range_constexpr(3):
                        edges[i, j] = (
                            cutlass.Float64(Q.load((Tet.load((cell, j + 1)), i)))
                            - origin
                        )
                value += determinant(edges)
                entry += 1
            Mass.store(cutlass.Float32(value * cutlass.Float64(density) / 24.0), vertex)


@aot_kernel("mesh_shell_mass")
class ShellMassKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shell_mass",
            tensors=(
                SymbolicTensorSpec(
                    "Q",
                    "float32",
                    (
                        SymDim("Q0"),
                        SymDim("Q1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Offsets",
                    "int32",
                    (SymDim("Offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Entries",
                    "int32",
                    (SymDim("Entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mass",
                    "float32",
                    (SymDim("Mass0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Q: CuteTensorLike,
        Tri: CuteTensorLike,
        Offsets: CuteTensorLike,
        Entries: CuteTensorLike,
        Mass: CuteTensorLike,
        density: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Mass, mode=[0])
        if n > 0:
            Q_view: GMemRead[F32] = GMemRead(Q, alignment_bytes=4)
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Offsets_view: GMemRead[I32] = GMemRead(Offsets, alignment_bytes=4)
            Entries_view: GMemRead[I32] = GMemRead(Entries, alignment_bytes=4)
            Mass_view: GMemWrite[F32] = GMemWrite(Mass, alignment_bytes=4)
            self.kernel(
                Q_view,
                Tri_view,
                Offsets_view,
                Entries_view,
                Mass_view,
                density,
                cute.size(Mass, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Q: GMemRead[F32],
        Tri: GMemRead[I32],
        Offsets: GMemRead[I32],
        Entries: GMemRead[I32],
        Mass: GMemWrite[F32],
        density: RealLike,
        mass_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            vertex = _block * 128 + _lane
            if vertex < mass_extent0:
                value = cutlass.Float32(0)
                for corner in cutlass.range(3):
                    entry = cutlass.Int32(Offsets.load(vertex))
                    while entry < cutlass.Int32(Offsets.load(vertex + 1)):
                        encoded = cutlass.Int32(Entries.load(entry))
                        if encoded % 3 == corner:
                            triangle = encoded // 3
                            u, v = local_arrays(2, (3,), cutlass.Float32)
                            square = cutlass.Float32(0)
                            for i in cutlass.range_constexpr(3):
                                u[i] = cutlass.Float32(
                                    Q.load((cutlass.Int32(Tri.load((triangle, 1))), i))
                                ) - cutlass.Float32(
                                    Q.load((cutlass.Int32(Tri.load((triangle, 0))), i))
                                )
                                v[i] = cutlass.Float32(
                                    Q.load((cutlass.Int32(Tri.load((triangle, 2))), i))
                                ) - cutlass.Float32(
                                    Q.load((cutlass.Int32(Tri.load((triangle, 0))), i))
                                )
                            for i in cutlass.range_constexpr(3):
                                j, k = ((i + 1) % 3, (i + 2) % 3)
                                cross = u[j] * v[k] - u[k] * v[j]
                                square += cross * cross
                            value += cute.math.sqrt(square) / 2 * density / 3
                        entry += 1
                Mass.store(cutlass.Float32(value), vertex)


@aot_kernel("mesh_membership_initialize_geometry")
class MembershipInitializeGeometryKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="membership_initialize_geometry",
            tensors=(
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Mask: CuteTensorLike, soft: IndexLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Mask, mode=[0])
        if n > 0:
            Mask_view: GMemWrite[I32] = GMemWrite(Mask, alignment_bytes=4)
            self.kernel(Mask_view, soft, cute.size(Mask, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Mask: GMemWrite[I32], soft: IndexLike, mask_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < mask_extent0:
            Mask.store(cutlass.Int32(index < soft), index)


@aot_kernel("mesh_membership_tetrahedra")
class MembershipTetrahedraKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="membership_tetrahedra",
            tensors=(
                SymbolicTensorSpec(
                    "Tet",
                    "int32",
                    (
                        SymDim("Tet0"),
                        SymDim("Tet1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Tet: CuteTensorLike, Mask: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Tet, mode=[0])
        if n > 0:
            Tet_view: GMemRead[I32] = GMemRead(Tet, alignment_bytes=4)
            Mask_view: GMemWrite[I32] = GMemWrite(Mask, alignment_bytes=4)
            self.kernel(Tet_view, Mask_view, cute.size(Tet, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Tet: GMemRead[I32], Mask: GMemWrite[I32], tet_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < tet_extent0:
            for h in cutlass.range_constexpr(4):
                Mask.store(0, cutlass.Int32(Tet.load((index, h))))


@aot_kernel("mesh_membership_explicit")
class MembershipExplicitKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="membership_explicit",
            tensors=(
                SymbolicTensorSpec(
                    "Explicit",
                    "int32",
                    (SymDim("Explicit0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Explicit: CuteTensorLike, Mask: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Explicit, mode=[0])
        if n > 0:
            Explicit_view: GMemRead[I32] = GMemRead(Explicit, alignment_bytes=4)
            Mask_view: GMemReadWrite[I32] = GMemReadWrite(Mask, alignment_bytes=4)
            self.kernel(Explicit_view, Mask_view, cute.size(Mask, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Explicit: GMemRead[I32], Mask: GMemReadWrite[I32], mask_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < mask_extent0:
            Mask.store(
                cutlass.Int32(Mask.load(index)) & cutlass.Int32(Explicit.load(index)),
                index,
            )


@aot_kernel("mesh_soft_faces")
class SoftFacesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="soft_faces",
            tensors=(
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Flags",
                    "int32",
                    (SymDim("Flags0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Tri: CuteTensorLike,
        Flags: CuteTensorLike,
        soft: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Tri, mode=[0])
        if n > 0:
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Flags_view: GMemWrite[I32] = GMemWrite(Flags, alignment_bytes=4)
            self.kernel(Tri_view, Flags_view, soft, cute.size(Tri, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Tri: GMemRead[I32],
        Flags: GMemWrite[I32],
        soft: IndexLike,
        tri_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < tri_extent0:
                Flags.store(
                    cutlass.Int32(cutlass.Int32(Tri.load((index, 0))) < soft), index
                )


@aot_kernel("mesh_proxy_faces")
class ProxyFacesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="proxy_faces",
            tensors=(
                SymbolicTensorSpec(
                    "Proxies",
                    "int32",
                    (SymDim("Proxies0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Proxies: CuteTensorLike, Tri: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Proxies, mode=[0])
        if n > 0:
            Proxies_view: GMemRead[I32] = GMemRead(Proxies, alignment_bytes=4)
            Tri_view: GMemWrite[I32] = GMemWrite(Tri, alignment_bytes=4)
            self.kernel(Proxies_view, Tri_view, cute.size(Proxies, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Proxies: GMemRead[I32], Tri: GMemWrite[I32], proxies_extent0: IndexLike
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < proxies_extent0:
                for i in cutlass.range_constexpr(3):
                    Tri.store(cutlass.Int32(Proxies.load(index)), (index, i))


@aot_kernel("mesh_shape_routes_mark")
class ShapeRoutesMarkKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shape_routes_mark",
            tensors=(
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Tri: CuteTensorLike, Mask: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Tri, mode=[0])
        if n > 0:
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Mask_view: GMemWrite[I32] = GMemWrite(Mask, alignment_bytes=4)
            self.kernel(Tri_view, Mask_view, cute.size(Tri, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Tri: GMemRead[I32], Mask: GMemWrite[I32], tri_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < tri_extent0:
                for i in cutlass.range_constexpr(3):
                    Mask.store(0, cutlass.Int32(Tri.load((index, i))))


@aot_kernel("mesh_shape_routes_publish")
class ShapeRoutesPublishKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shape_routes_publish",
            tensors=(
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Prefix",
                    "int32",
                    (SymDim("Prefix0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Samples",
                    "int32",
                    (
                        SymDim("Samples0"),
                        SymDim("Samples1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Plane",
                    "int32",
                    (
                        SymDim("Plane0"),
                        SymDim("Plane1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Proxies",
                    "int32",
                    (SymDim("Proxies0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Mask: CuteTensorLike,
        Prefix: CuteTensorLike,
        Samples: CuteTensorLike,
        Plane: CuteTensorLike,
        Proxies: CuteTensorLike,
        offset: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Mask, mode=[0])
        if n > 0:
            Mask_view: GMemRead[I32] = GMemRead(Mask, alignment_bytes=4)
            Prefix_view: GMemRead[I32] = GMemRead(Prefix, alignment_bytes=4)
            Samples_view: GMemRead[I32] = GMemRead(Samples, alignment_bytes=4)
            Plane_view: GMemWrite[I32] = GMemWrite(Plane, alignment_bytes=4)
            Proxies_view: GMemWrite[I32] = GMemWrite(Proxies, alignment_bytes=4)
            self.kernel(
                Mask_view,
                Prefix_view,
                Samples_view,
                Plane_view,
                Proxies_view,
                offset,
                cute.size(Mask, mode=[0]),
                cute.size(Samples, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Mask: GMemRead[I32],
        Prefix: GMemRead[I32],
        Samples: GMemRead[I32],
        Plane: GMemWrite[I32],
        Proxies: GMemWrite[I32],
        offset: IndexLike,
        mask_extent0: IndexLike,
        samples_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < mask_extent0:
                Plane.store(-1, (index, 0))
                Plane.store(-1, (index, 1))
                if cutlass.Int32(Mask.load(index)) != 0:
                    Plane.store(-2, (index, 0))
                    Plane.store(-2, (index, 1))
                    route = cutlass.Int32(Prefix.load(index)) - 1
                    if route < samples_extent0:
                        Plane.store(Samples.load((route, 0)), (index, 0))
                        Plane.store(Samples.load((route, 1)), (index, 1))
                        Proxies.store(offset + index, route)


@aot_kernel("mesh_polygon_points")
class PolygonPointsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="polygon_points",
            tensors=(
                SymbolicTensorSpec(
                    "Raw",
                    "float32",
                    (
                        SymDim("Raw0"),
                        SymDim("Raw1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Owners",
                    "int32",
                    (SymDim("Owners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Data",
                    "float32",
                    (
                        SymDim("Data0"),
                        SymDim("Data1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "float32",
                    (
                        SymDim("Result0"),
                        SymDim("Result1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Raw: CuteTensorLike,
        Owners: CuteTensorLike,
        Data: CuteTensorLike,
        Result: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Raw, mode=[0])
        if n > 0:
            Raw_view: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
            Owners_view: GMemRead[I32] = GMemRead(Owners, alignment_bytes=4)
            Data_view: GMemRead[F32] = GMemRead(Data, alignment_bytes=4)
            Result_view: GMemWrite[F32] = GMemWrite(Result, alignment_bytes=4)
            self.kernel(
                Raw_view,
                Owners_view,
                Data_view,
                Result_view,
                cute.size(Owners, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Raw: GMemRead[F32],
        Owners: GMemRead[I32],
        Data: GMemRead[F32],
        Result: GMemWrite[F32],
        owners_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < owners_extent0:
                shape = cutlass.Int32(Owners.load(index))
                for i in cutlass.range_constexpr(3):
                    value = cutlass.Float32(Raw.load((index, i)))
                    if shape >= 0:
                        value = 0
                        for j in cutlass.range_constexpr(3):
                            value += (
                                cutlass.Float32(Raw.load((index, j)))
                                * cutlass.Float32(Data.load((shape, 12 + j)))
                                * cutlass.Float32(Data.load((shape, 3 + 3 * i + j)))
                            )
                        value += cutlass.Float32(Data.load((shape, i)))
                    Result.store(cutlass.Float32(value), (index, i))


@aot_kernel("mesh_polygon_normals")
class PolygonNormalsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="polygon_normals",
            tensors=(
                SymbolicTensorSpec(
                    "Points",
                    "float32",
                    (
                        SymDim("Points0"),
                        SymDim("Points1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Faces",
                    "int32",
                    (
                        SymDim("Faces0"),
                        SymDim("Faces1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Corners",
                    "int32",
                    (SymDim("Corners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Normals",
                    "float32",
                    (
                        SymDim("Normals0"),
                        SymDim("Normals1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Points: CuteTensorLike,
        Faces: CuteTensorLike,
        Corners: CuteTensorLike,
        Normals: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Points, mode=[0])
        if n > 0:
            Points_view: GMemRead[F32] = GMemRead(Points, alignment_bytes=4)
            Faces_view: GMemRead[I32] = GMemRead(Faces, alignment_bytes=4)
            Corners_view: GMemRead[I32] = GMemRead(Corners, alignment_bytes=4)
            Normals_view: GMemWrite[F32] = GMemWrite(Normals, alignment_bytes=4)
            self.kernel(
                Points_view,
                Faces_view,
                Corners_view,
                Normals_view,
                cute.size(Faces, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Points: GMemRead[F32],
        Faces: GMemRead[I32],
        Corners: GMemRead[I32],
        Normals: GMemWrite[F32],
        faces_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < faces_extent0:
                start, count = (
                    cutlass.Int32(Faces.load((index, 0))),
                    cutlass.Int32(Faces.load((index, 1))),
                )
                center, normal = local_arrays(2, (3,), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    center[i], normal[i] = (cutlass.Float32(0), cutlass.Float32(0))
                    h = cutlass.Int32(0)
                    while h < count:
                        center[i] += cutlass.Float32(
                            Points.load((Corners.load(start + h), i))
                        )
                        h += 1
                    center[i] /= cutlass.Float32(max(count, 1))
                h = cutlass.Int32(0)
                while h < count:
                    a, b = (
                        cutlass.Int32(Corners.load(start + h)),
                        cutlass.Int32(Corners.load(start + (h + 1) % count)),
                    )
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        normal[i] += (
                            cutlass.Float32(Points.load((a, j))) - center[j]
                        ) * (cutlass.Float32(Points.load((b, k))) - center[k]) - (
                            cutlass.Float32(Points.load((a, k))) - center[k]
                        ) * (cutlass.Float32(Points.load((b, j))) - center[j])
                    h += 1
                square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    square += normal[i] * normal[i]
                for i in cutlass.range_constexpr(3):
                    Normals.store(
                        cutlass.Float32(normal[i] / cute.math.sqrt(square))
                        if count > 0
                        else cutlass.Float32(0),
                        (index, i),
                    )


@aot_kernel("mesh_shape_tags_native")
class ShapeTagsNativeKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shape_tags_native",
            tensors=(
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tags",
                    "int32",
                    (
                        SymDim("Tags0"),
                        SymDim("Tags1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Tri: CuteTensorLike, Tags: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Tri, mode=[0])
        if n > 0:
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Tags_view: GMemWrite[I32] = GMemWrite(Tags, alignment_bytes=4)
            self.kernel(Tri_view, Tags_view, cute.size(Tri, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Tri: GMemRead[I32], Tags: GMemWrite[I32], tri_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < tri_extent0:
                for h in cutlass.range_constexpr(3):
                    Tags.store(-1, (cutlass.Int32(Tri.load((index, h))), 0))


@aot_kernel("mesh_translate")
class TranslateKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="translate",
            tensors=(
                SymbolicTensorSpec(
                    "Q",
                    "float32",
                    (
                        SymDim("Q0"),
                        SymDim("Q1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Translation",
                    "float32",
                    (SymDim("Translation0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "float32",
                    (
                        SymDim("Result0"),
                        SymDim("Result1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Q: CuteTensorLike,
        Translation: CuteTensorLike,
        Result: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Q, mode=[0])
        if n > 0:
            Q_view: GMemRead[F32] = GMemRead(Q, alignment_bytes=4)
            Translation_view: GMemRead[F32] = GMemRead(Translation, alignment_bytes=4)
            Result_view: GMemWrite[F32] = GMemWrite(Result, alignment_bytes=4)
            self.kernel(
                Q_view, Translation_view, Result_view, cute.size(Q, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Q: GMemRead[F32],
        Translation: GMemRead[F32],
        Result: GMemWrite[F32],
        q_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < q_extent0:
                for i in cutlass.range_constexpr(3):
                    Result.store(
                        cutlass.Float32(Q.load((index, i)))
                        + cutlass.Float32(Translation.load(i)),
                        (index, i),
                    )


@aot_kernel("mesh_tet_boundary_faces")
class TetBoundaryFacesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tet_boundary_faces",
            tensors=(
                SymbolicTensorSpec(
                    "Tet",
                    "int32",
                    (
                        SymDim("Tet0"),
                        SymDim("Tet1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Faces",
                    "int32",
                    (
                        SymDim("Faces0"),
                        SymDim("Faces1"),
                    ),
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Tet: CuteTensorLike,
        Faces: CuteTensorLike,
        Keys: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = 4 * cute.size(Tet, mode=[0])
        if n > 0:
            Tet_view: GMemRead[I32] = GMemRead(Tet, alignment_bytes=4)
            Faces_view: GMemWrite[I32] = GMemWrite(Faces, alignment_bytes=4)
            Keys_view: GMemWrite[U32] = GMemWrite(Keys, alignment_bytes=4)
            self.kernel(
                Tet_view, Faces_view, Keys_view, cute.size(Tet, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Tet: GMemRead[I32],
        Faces: GMemWrite[I32],
        Keys: GMemWrite[U32],
        tet_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < tet_extent0 * 4:
                f, t = (index % 4, index // 4)
                u = 1 if f == 3 else 0
                v = 2 if f == 0 else 1 if f == 1 else 3 if f == 2 else 2
                w = 1 if f == 0 else 2 if f == 2 else 3
                x, y, z = (
                    cutlass.Int32(Tet.load((t, u))),
                    cutlass.Int32(Tet.load((t, v))),
                    cutlass.Int32(Tet.load((t, w))),
                )
                Faces.store(x, (index, 0))
                Faces.store(y, (index, 1))
                Faces.store(z, (index, 2))
                low, high = (min(x, min(y, z)), max(x, max(y, z)))
                Keys.store(cutlass.Uint32(low), (index, 0))
                Keys.store(cutlass.Uint32(x + y + z - low - high), (index, 1))
                Keys.store(cutlass.Uint32(high), (index, 2))


@aot_kernel("mesh_broadcast")
class BroadcastKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="broadcast",
            tensors=(
                SymbolicTensorSpec(
                    "Values",
                    "int32",
                    (SymDim("Values0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "int32",
                    (
                        SymDim("Result0"),
                        SymDim("Result1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Values: CuteTensorLike, Result: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Result, mode=[0]) * cute.size(Result, mode=[1])
        if n > 0:
            Values_view: GMemRead[I32] = GMemRead(Values, alignment_bytes=4)
            Result_view: GMemWrite[I32] = GMemWrite(Result, alignment_bytes=4)
            self.kernel(
                Values_view,
                Result_view,
                cute.size(Result, mode=[1]),
                cute.size(Result, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Values: GMemRead[I32],
        Result: GMemWrite[I32],
        result_extent1: IndexLike,
        result_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        width = result_extent1
        if index < result_extent0 * width:
            Result.store(Values.load(index % width), (index // width, index % width))


@aot_kernel("mesh_pins")
class PinsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pins",
            tensors=(
                SymbolicTensorSpec(
                    "Pins",
                    "int32",
                    (SymDim("Pins0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Flags",
                    "int32",
                    (SymDim("Flags0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Pins: CuteTensorLike, Flags: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Pins, mode=[0])
        if n > 0:
            Pins_view: GMemRead[I32] = GMemRead(Pins, alignment_bytes=4)
            Flags_view: GMemWrite[I32] = GMemWrite(Flags, alignment_bytes=4)
            self.kernel(Pins_view, Flags_view, cute.size(Pins, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Pins: GMemRead[I32], Flags: GMemWrite[I32], pins_extent0: IndexLike
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < pins_extent0:
                Flags.store(0, cutlass.Int32(Pins.load(index)))


@aot_kernel("mesh_normalize_planes")
class NormalizePlanesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="normalize_planes",
            tensors=(
                SymbolicTensorSpec(
                    "Raw",
                    "float32",
                    (
                        SymDim("Raw0"),
                        SymDim("Raw1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Planes",
                    "float32",
                    (
                        SymDim("Planes0"),
                        SymDim("Planes1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Raw: CuteTensorLike, Planes: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Raw, mode=[0])
        if n > 0:
            Raw_view: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
            Planes_view: GMemWrite[F32] = GMemWrite(Planes, alignment_bytes=4)
            self.kernel(Raw_view, Planes_view, cute.size(Raw, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Raw: GMemRead[F32], Planes: GMemWrite[F32], raw_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < raw_extent0:
                square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    square += cutlass.Float32(Raw.load((index, i))) * cutlass.Float32(
                        Raw.load((index, i))
                    )
                for i in cutlass.range_constexpr(4):
                    Planes.store(
                        cutlass.Float32(
                            cutlass.Float32(Raw.load((index, i)))
                            / cute.math.sqrt(square)
                        ),
                        (index, i),
                    )


@aot_kernel("mesh_scale_planes")
class ScalePlanesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scale_planes",
            tensors=(
                SymbolicTensorSpec(
                    "Planes",
                    "float32",
                    (
                        SymDim("Planes0"),
                        SymDim("Planes1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Planes: CuteTensorLike, factor: RealLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Planes, mode=[0])
        if n > 0:
            Planes_view: GMemReadWrite[F32] = GMemReadWrite(Planes, alignment_bytes=4)
            self.kernel(Planes_view, factor, cute.size(Planes, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Planes: GMemReadWrite[F32], factor: RealLike, planes_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < planes_extent0:
                Planes.store(Planes.load((index, 3)) * factor, (index, 3))


@aot_kernel("mesh_scale_columns")
class ScaleColumnsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scale_columns",
            tensors=(
                SymbolicTensorSpec(
                    "Values",
                    "float32",
                    (
                        SymDim("Values0"),
                        SymDim("Values1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Values: CuteTensorLike,
        columns: IndexLike,
        factor: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Values, mode=[0])
        if n > 0:
            Values_view: GMemReadWrite[F32] = GMemReadWrite(Values, alignment_bytes=4)
            self.kernel(
                Values_view, columns, factor, cute.size(Values, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Values: GMemReadWrite[F32],
        columns: IndexLike,
        factor: RealLike,
        values_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < values_extent0:
                for i in cutlass.range(columns):
                    Values.store(Values.load((index, i)) * factor, (index, i))


@aot_kernel("mesh_contact_area_initial")
class ContactAreaInitialKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact_area_initial",
            tensors=(
                SymbolicTensorSpec(
                    "TriAreas",
                    "float32",
                    (SymDim("TriAreas0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Offsets",
                    "int32",
                    (SymDim("Offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Entries",
                    "int32",
                    (SymDim("Entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Owners",
                    "int32",
                    (SymDim("Owners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Meta",
                    "int32",
                    (SymDim("Meta0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "float32",
                    (SymDim("Result0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Labels",
                    "int32",
                    (SymDim("Labels0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        TriAreas: CuteTensorLike,
        Offsets: CuteTensorLike,
        Entries: CuteTensorLike,
        Owners: CuteTensorLike,
        Meta: CuteTensorLike,
        Result: CuteTensorLike,
        Labels: CuteTensorLike,
        Error: Addressable,
        soft: IndexLike,
        reference: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Result, mode=[0])
        if n > 0:
            TriAreas_view: GMemRead[F32] = GMemRead(TriAreas, alignment_bytes=4)
            Offsets_view: GMemRead[I32] = GMemRead(Offsets, alignment_bytes=4)
            Entries_view: GMemRead[I32] = GMemRead(Entries, alignment_bytes=4)
            Owners_view: GMemRead[I32] = GMemRead(Owners, alignment_bytes=4)
            Meta_view: GMemRead[I32] = GMemRead(Meta, alignment_bytes=4)
            Result_view: GMemWrite[F32] = GMemWrite(Result, alignment_bytes=4)
            Labels_view: GMemWrite[I32] = GMemWrite(Labels, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                TriAreas_view,
                Offsets_view,
                Entries_view,
                Owners_view,
                Meta_view,
                Result_view,
                Labels_view,
                Error_view,
                soft,
                reference,
                cute.size(Result, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        TriAreas: GMemRead[F32],
        Offsets: GMemRead[I32],
        Entries: GMemRead[I32],
        Owners: GMemRead[I32],
        Meta: GMemRead[I32],
        Result: GMemWrite[F32],
        Labels: GMemWrite[I32],
        Error: GMemWrite[I32],
        soft: IndexLike,
        reference: RealLike,
        result_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            vertex = _block * 128 + _lane
            if vertex < result_extent0:
                if vertex < soft:
                    value = cutlass.Float32(0)
                    entry = cutlass.Int32(Offsets.load(vertex))
                    while entry < cutlass.Int32(Offsets.load(vertex + 1)):
                        value += (
                            cutlass.Float32(
                                TriAreas.load(cutlass.Int32(Entries.load(entry)) // 3)
                            )
                            / 3
                        )
                        entry += 1
                    if value <= 0:
                        Error.store(cutlass.Int32(1), 0)
                    Result.store(cutlass.Float32(value / reference), vertex)
                else:
                    Result.store(cutlass.Float32(1), vertex)
                    Labels.store(
                        Meta.load(0) + cutlass.Int32(Owners.load(vertex)), vertex
                    )


@aot_kernel("mesh_incidence_offsets")
class IncidenceOffsetsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="incidence_offsets",
            tensors=(
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Offsets",
                    "int32",
                    (SymDim("Offsets0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Rows: CuteTensorLike, Offsets: Addressable, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Rows, mode=[0])
        if n > 0:
            Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
            Offsets_view: GMemWrite[I32] = GMemWrite(
                AtomicCounts(
                    self.spec,
                    Offsets.iterator,
                    cutlass.Int32(cute.get(Offsets.stride, mode=[0])),
                ),
                alignment_bytes=4,
            )
            self.kernel(Rows_view, Offsets_view, cute.size(Rows, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Rows: GMemRead[I32], Offsets: GMemWrite[I32], rows_extent0: IndexLike
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < rows_extent0:
            vertex = cutlass.Int32(Rows.load(index))
            if vertex >= 0:
                Offsets.store(cutlass.Int32(1), vertex + 1)


@aot_kernel("mesh_mesh_edge_publish")
class MeshEdgePublishKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mesh_edge_publish",
            tensors=(
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Reps",
                    "int32",
                    (SymDim("Reps0"),),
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
                    "Second",
                    "int32",
                    (
                        SymDim("Second0"),
                        SymDim("Second1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "int32",
                    (
                        SymDim("Result0"),
                        SymDim("Result1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Tri: CuteTensorLike,
        Reps: CuteTensorLike,
        Order: CuteTensorLike,
        Second: CuteTensorLike,
        Result: CuteTensorLike,
        Error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Order, mode=[0])
        if n > 0:
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Reps_view: GMemRead[I32] = GMemRead(Reps, alignment_bytes=4)
            Order_view: GMemRead[I32] = GMemRead(Order, alignment_bytes=4)
            Second_view: GMemRead[I32] = GMemRead(Second, alignment_bytes=4)
            Result_view: GMemWrite[I32] = GMemWrite(Result, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Tri_view,
                Reps_view,
                Order_view,
                Second_view,
                Result_view,
                Error_view,
                cute.size(Order, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Tri: GMemRead[I32],
        Reps: GMemRead[I32],
        Order: GMemRead[I32],
        Second: GMemRead[I32],
        Result: GMemWrite[I32],
        Error: GMemWrite[I32],
        order_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < order_extent0:
                group = cutlass.Int32(Order.load(index))
                first = cutlass.Int32(Reps.load(group))
                t, h = (first // 3, first % 3)
                u, v = (
                    cutlass.Int32(Tri.load((t, h))),
                    cutlass.Int32(Tri.load((t, (h + 1) % 3))),
                )
                Result.store(cutlass.Int32(Tri.load((t, (h + 2) % 3))), (index, 0))
                Result.store(-1, (index, 1))
                Result.store(u, (index, 2))
                Result.store(v, (index, 3))
                if cutlass.Int32(Second.load((group, 1))) > 1:
                    Error.store(cutlass.Int32(1), 0)
                if cutlass.Int32(Second.load((group, 1))) == 1:
                    other = cutlass.Int32(Second.load((group, 0)))
                    t2, h2 = (other // 3, other % 3)
                    if (
                        cutlass.Int32(Tri.load((t2, h2))) != v
                        or cutlass.Int32(Tri.load((t2, (h2 + 1) % 3))) != u
                    ):
                        Error.store(cutlass.Int32(2), 0)
                    Result.store(
                        cutlass.Int32(Tri.load((t2, (h2 + 2) % 3))), (index, 1)
                    )


@aot_kernel("mesh_tet_boundary_count")
class TetBoundaryCountKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tet_boundary_count",
            tensors=(
                SymbolicTensorSpec(
                    "Inverse",
                    "int32",
                    (SymDim("Inverse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Counts",
                    "int32",
                    (SymDim("Counts0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Inverse: CuteTensorLike, Counts: Addressable, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Inverse, mode=[0])
        if n > 0:
            Inverse_view: GMemRead[I32] = GMemRead(Inverse, alignment_bytes=4)
            Counts_view: GMemWrite[I32] = GMemWrite(
                AtomicCounts(
                    self.spec,
                    Counts.iterator,
                    cutlass.Int32(cute.get(Counts.stride, mode=[0])),
                ),
                alignment_bytes=4,
            )
            self.kernel(Inverse_view, Counts_view, cute.size(Inverse, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Inverse: GMemRead[I32], Counts: GMemWrite[I32], inverse_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < inverse_extent0:
                Counts.store(cutlass.Int32(1), cutlass.Int32(Inverse.load(index)))


@aot_kernel("mesh_tet_boundary_keep")
class TetBoundaryKeepKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tet_boundary_keep",
            tensors=(
                SymbolicTensorSpec(
                    "Reps",
                    "int32",
                    (SymDim("Reps0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Inverse",
                    "int32",
                    (SymDim("Inverse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Counts",
                    "int32",
                    (SymDim("Counts0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Keep",
                    "int32",
                    (SymDim("Keep0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Reps: CuteTensorLike,
        Inverse: CuteTensorLike,
        Counts: CuteTensorLike,
        Keep: CuteTensorLike,
        Error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Inverse, mode=[0])
        if n > 0:
            Reps_view: GMemRead[I32] = GMemRead(Reps, alignment_bytes=4)
            Inverse_view: GMemRead[I32] = GMemRead(Inverse, alignment_bytes=4)
            Counts_view: GMemRead[I32] = GMemRead(Counts, alignment_bytes=4)
            Keep_view: GMemWrite[I32] = GMemWrite(Keep, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Reps_view,
                Inverse_view,
                Counts_view,
                Keep_view,
                Error_view,
                cute.size(Inverse, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Reps: GMemRead[I32],
        Inverse: GMemRead[I32],
        Counts: GMemRead[I32],
        Keep: GMemWrite[I32],
        Error: GMemWrite[I32],
        inverse_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < inverse_extent0:
                group = cutlass.Int32(Inverse.load(index))
                Keep.store(
                    cutlass.Int32(
                        cutlass.Int32(Counts.load(group)) == 1
                        and cutlass.Int32(Reps.load(group)) == index
                    ),
                    index,
                )
                if cutlass.Int32(Counts.load(group)) > 2:
                    Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_validate_ownership")
class ValidateOwnershipKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="validate_ownership",
            tensors=(
                SymbolicTensorSpec(
                    "Owners",
                    "int32",
                    (SymDim("Owners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Ranges",
                    "int32",
                    (SymDim("Ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mass",
                    "float32",
                    (SymDim("Mass0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Flags",
                    "int32",
                    (SymDim("Flags0"),),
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
                    "Expected",
                    "float32",
                    (
                        SymDim("Expected0"),
                        SymDim("Expected1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Groups",
                    "int32",
                    (SymDim("Groups0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Owners: CuteTensorLike,
        Ranges: CuteTensorLike,
        Mass: CuteTensorLike,
        Flags: CuteTensorLike,
        Rest: CuteTensorLike,
        Expected: CuteTensorLike,
        Groups: CuteTensorLike,
        Error: Addressable,
        soft: IndexLike,
        check_groups: IndexLike,
        tolerance: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Owners, mode=[0])
        if n > 0:
            Owners_view: GMemRead[I32] = GMemRead(Owners, alignment_bytes=4)
            Ranges_view: GMemRead[I32] = GMemRead(Ranges, alignment_bytes=4)
            Mass_view: GMemRead[F32] = GMemRead(Mass, alignment_bytes=4)
            Flags_view: GMemRead[I32] = GMemRead(Flags, alignment_bytes=4)
            Rest_view: GMemRead[F32] = GMemRead(Rest, alignment_bytes=4)
            Expected_view: GMemRead[F32] = GMemRead(Expected, alignment_bytes=4)
            Groups_view: GMemRead[I32] = GMemRead(Groups, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Owners_view,
                Ranges_view,
                Mass_view,
                Flags_view,
                Rest_view,
                Expected_view,
                Groups_view,
                Error_view,
                soft,
                check_groups,
                tolerance,
                cute.size(Owners, mode=[0]),
                cute.size(Ranges, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Owners: GMemRead[I32],
        Ranges: GMemRead[I32],
        Mass: GMemRead[F32],
        Flags: GMemRead[I32],
        Rest: GMemRead[F32],
        Expected: GMemRead[F32],
        Groups: GMemRead[I32],
        Error: GMemWrite[I32],
        soft: IndexLike,
        check_groups: IndexLike,
        tolerance: RealLike,
        owners_extent0: IndexLike,
        ranges_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < owners_extent0:
                if cutlass.Int32(check_groups) != 0:
                    group = cutlass.Int32(Groups.load(index))
                    if (
                        group < 0
                        or group >= owners_extent0
                        or cutlass.Int32(Groups.load(group)) != group
                    ):
                        Error.store(cutlass.Int32(1), 0)
                if index < soft:
                    if cutlass.Int32(Owners.load(index)) != -1:
                        Error.store(cutlass.Int32(1), 0)
                else:
                    owner = cutlass.Int32(0)
                    searching = cutlass.Boolean(True)
                    while owner < ranges_extent0 - 1 and searching:
                        if index >= cutlass.Int32(Ranges.load(owner + 1)):
                            owner += 1
                        else:
                            searching = False
                    if (
                        cutlass.Int32(Owners.load(index)) != owner
                        or Mass.load(index) != 0
                        or Flags.load(index) != 0
                    ):
                        Error.store(cutlass.Int32(1), 0)
                    for i in cutlass.range_constexpr(3):
                        if abs(
                            cutlass.Float32(Rest.load((index, i)))
                            - cutlass.Float32(Expected.load((index, i)))
                        ) > tolerance + cutlass.Float32(1e-06) * abs(
                            cutlass.Float32(Expected.load((index, i)))
                        ):
                            Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_validate_planes")
class ValidatePlanesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="validate_planes",
            tensors=(
                SymbolicTensorSpec(
                    "Planes",
                    "float32",
                    (
                        SymDim("Planes0"),
                        SymDim("Planes1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Planes: CuteTensorLike, Error: Addressable, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Planes, mode=[0])
        if n > 0:
            Planes_view: GMemRead[F32] = GMemRead(Planes, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(Planes_view, Error_view, cute.size(Planes, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, Planes: GMemRead[F32], Error: GMemWrite[I32], planes_extent0: IndexLike
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < planes_extent0:
                square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    square += cutlass.Float32(
                        Planes.load((index, i))
                    ) * cutlass.Float32(Planes.load((index, i)))
                if not abs(
                    cute.math.sqrt(square) - cutlass.Float32(1)
                ) <= cutlass.Float32(1.1e-05):
                    Error.store(cutlass.Int32(1), 0)
                # Word 3 in the validation record identifies a non-default plane.
                if (
                    (Planes.load((index, 0)) != 0.0)
                    or (Planes.load((index, 1)) != 0.0)
                    or (Planes.load((index, 2)) != 1.0)
                    or (Planes.load((index, 3)) != 0.0)
                ):
                    Error.store(cutlass.Int32(1), 3)


@aot_kernel("mesh_validate_matrices")
class ValidateMatricesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="validate_matrices",
            tensors=(
                SymbolicTensorSpec(
                    "Values",
                    "float32",
                    (
                        SymDim("Values0"),
                        SymDim("Values1"),
                        SymDim("Values2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, Values: CuteTensorLike, Error: Addressable, stream: CuteStreamLike
    ) -> None:
        n = cute.size(Values, mode=[0])
        if n > 0:
            Values_view: GMemRead[F32] = GMemRead(Values, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Values_view,
                Error_view,
                cute.size(Values, mode=[0]),
                cute.size(Values, mode=[1]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Values: GMemRead[F32],
        Error: GMemWrite[I32],
        values_extent0: IndexLike,
        values_extent1: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < values_extent0:
                det = cutlass.Float32(0)
                if cutlass.Int32(values_extent1) == 2:
                    det = cutlass.Float32(Values.load((index, 0, 0))) * cutlass.Float32(
                        Values.load((index, 1, 1))
                    ) - cutlass.Float32(Values.load((index, 0, 1))) * cutlass.Float32(
                        Values.load((index, 1, 0))
                    )
                else:
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        det += cutlass.Float32(Values.load((index, 0, i))) * (
                            cutlass.Float32(Values.load((index, 1, j)))
                            * cutlass.Float32(Values.load((index, 2, k)))
                            - cutlass.Float32(Values.load((index, 1, k)))
                            * cutlass.Float32(Values.load((index, 2, j)))
                        )
                if not det > 0:
                    Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_scale")
class ScaleKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scale",
            tensors=(
                SymbolicTensorSpec(
                    "A",
                    "float32",
                    (SymDim("A0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, A: CuteTensorLike, factor: RealLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(A, mode=[0])
        if n > 0:
            A_view: GMemReadWrite[F32] = GMemReadWrite(A, alignment_bytes=4)
            self.kernel(A_view, factor, cute.size(A, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, A: GMemReadWrite[F32], factor: RealLike, a_extent0: IndexLike
    ) -> None:
        _block = cute.arch.block_idx()[0]
        _lane = cute.arch.thread_idx()[0]
        index = _block * 128 + _lane
        if index < a_extent0:
            A.store(A.load(index) * cutlass.Float32(factor), index)


@aot_kernel("mesh_validate")
class ValidateKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="validate",
            tensors=(
                SymbolicTensorSpec(
                    "A",
                    "float32",
                    (SymDim("A0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        A: CuteTensorLike,
        Error: Addressable,
        lower: RealLike,
        upper: RealLike,
        binary: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(A, mode=[0])
        if n > 0:
            A_view: GMemRead[F32] = GMemRead(A, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                A_view, Error_view, lower, upper, binary, cute.size(A, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        A: GMemRead[F32],
        Error: GMemWrite[I32],
        lower: RealLike,
        upper: RealLike,
        binary: IndexLike,
        a_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < a_extent0:
            value = cutlass.Float32(A.load(index))
            if (
                not cute.math.isfinite(value)
                or value < lower
                or value > upper
                or (cutlass.Int32(binary) != 0 and value != 0 and (value != 1))
            ):
                Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_equal")
@variants(ComparisonSpec("float32"), ComparisonSpec("int32"))
class EqualKernel(CuteKernel[ComparisonSpec]):
    @classmethod
    def default_spec(cls) -> ComparisonSpec:
        return ComparisonSpec("float32")

    def aot_signature(self) -> AotSpec:
        assert self.spec.dtype in ("float32", "int32")
        return AotSpec(
            name=f"equal_{self.spec.dtype}",
            tensors=(
                SymbolicTensorSpec(
                    "A",
                    self.spec.dtype,
                    (SymDim("A0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "B",
                    self.spec.dtype,
                    (SymDim("B0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        A: CuteTensorLike,
        B: CuteTensorLike,
        Error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(A, mode=[0])
        if n > 0:
            A_view: GMemRead[F32 | I32] = GMemRead(A, alignment_bytes=4)
            B_view: GMemRead[F32 | I32] = GMemRead(B, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(A_view, B_view, Error_view, cute.size(A, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        A: GMemRead[F32 | I32],
        B: GMemRead[F32 | I32],
        Error: GMemWrite[I32],
        a_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < a_extent0:
                index_active = A.load(index) != B.load(index)
                if index_active:
                    Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_validate_integer")
@variants(ComparisonSpec("int32"), ComparisonSpec("int64"))
class ValidateIntegerKernel(CuteKernel[ComparisonSpec]):
    @classmethod
    def default_spec(cls) -> ComparisonSpec:
        return ComparisonSpec("int32")

    def aot_signature(self) -> AotSpec:
        assert self.spec.dtype in ("int32", "int64")
        return AotSpec(
            name=f"validate_integer_{self.spec.dtype}",
            tensors=(
                SymbolicTensorSpec(
                    "A",
                    self.spec.dtype,
                    (SymDim("A0"),),
                    8 if self.spec.dtype == "int64" else 4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        A: CuteTensorLike,
        Error: Addressable,
        lower: Int64,
        upper: Int64,
        binary: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(A, mode=[0])
        if n > 0:
            A_view: GMemRead[I32 | I64] = GMemRead(
                A, alignment_bytes=8 if self.spec.dtype == "int64" else 4
            )
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                A_view, Error_view, lower, upper, binary, cute.size(A, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        A: GMemRead[I32 | I64],
        Error: GMemWrite[I32],
        lower: Int64,
        upper: Int64,
        binary: IndexLike,
        a_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < a_extent0:
            value = cutlass.Int64(A.load(index))
            if (
                value < lower
                or value > upper
                or (cutlass.Int32(binary) != 0 and value != 0 and (value != 1))
            ):
                Error.store(cutlass.Int32(1), 0)


@aot_kernel("mesh_shape_tags_proxy")
class ShapeTagsProxyKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shape_tags_proxy",
            tensors=(
                SymbolicTensorSpec(
                    "Shapes",
                    "int32",
                    (
                        SymDim("Shapes0"),
                        SymDim("Shapes1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Proxies",
                    "int32",
                    (SymDim("Proxies0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Radii",
                    "float32",
                    (SymDim("Radii0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Origins",
                    "float32",
                    (
                        SymDim("Origins0"),
                        SymDim("Origins1"),
                    ),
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
                    "Tags",
                    "int32",
                    (
                        SymDim("Tags0"),
                        SymDim("Tags1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Shapes: CuteTensorLike,
        Proxies: CuteTensorLike,
        Radii: CuteTensorLike,
        Origins: CuteTensorLike,
        Rest: CuteTensorLike,
        Tags: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Shapes, mode=[0])
        if n > 0:
            Shapes_view: GMemRead[I32] = GMemRead(Shapes, alignment_bytes=4)
            Proxies_view: GMemRead[I32] = GMemRead(Proxies, alignment_bytes=4)
            Radii_view: GMemRead[F32] = GMemRead(Radii, alignment_bytes=4)
            Origins_view: GMemRead[F32] = GMemRead(Origins, alignment_bytes=4)
            Rest_view: GMemRead[F32] = GMemRead(Rest, alignment_bytes=4)
            Tags_view: GMemWrite[I32] = GMemWrite(Tags, alignment_bytes=4)
            self.kernel(
                Shapes_view,
                Proxies_view,
                Radii_view,
                Origins_view,
                Rest_view,
                Tags_view,
                cute.size(Shapes, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Shapes: GMemRead[I32],
        Proxies: GMemRead[I32],
        Radii: GMemRead[F32],
        Origins: GMemRead[F32],
        Rest: GMemRead[F32],
        Tags: GMemWrite[I32],
        shapes_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index < shapes_extent0:
                proxy, body = (
                    cutlass.Int32(Proxies.load(index)),
                    cutlass.Int32(Shapes.load((index, 1))),
                )
                square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    value = cutlass.Float32(Rest.load((proxy, i))) - cutlass.Float32(
                        Origins.load((body, i))
                    )
                    square += value * value
                extent = nextafter(
                    Radii.load(index) + cute.math.sqrt(square),
                    cutlass.Float32(float("inf")),
                )
                Tags.store(index + 1, (proxy, 0))
                Tags.store(cutlass.Float32(extent).bitcast(cutlass.Int32), (proxy, 1))


@aot_kernel("mesh_shape_radii")
class ShapeRadiiKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shape_radii",
            tensors=(
                SymbolicTensorSpec(
                    "Shapes",
                    "int32",
                    (
                        SymDim("Shapes0"),
                        SymDim("Shapes1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Data",
                    "float32",
                    (
                        SymDim("Data0"),
                        SymDim("Data1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Vertices",
                    "float32",
                    (
                        SymDim("Vertices0"),
                        SymDim("Vertices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Radii",
                    "float32",
                    (SymDim("Radii0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Shapes: CuteTensorLike,
        Data: CuteTensorLike,
        Vertices: CuteTensorLike,
        Radii: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Shapes, mode=[0])
        if n > 0:
            Shapes_view: GMemRead[I32] = GMemRead(Shapes, alignment_bytes=4)
            Data_view: GMemRead[F32] = GMemRead(Data, alignment_bytes=4)
            Vertices_view: GMemRead[F32] = GMemRead(Vertices, alignment_bytes=4)
            Radii_view: GMemWrite[F32] = GMemWrite(Radii, alignment_bytes=4)
            self.kernel(
                Shapes_view,
                Data_view,
                Vertices_view,
                Radii_view,
                cute.size(Shapes, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Shapes: GMemRead[I32],
        Data: GMemRead[F32],
        Vertices: GMemRead[F32],
        Radii: GMemWrite[F32],
        shapes_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < shapes_extent0:
                kind = cutlass.Int32(Shapes.load((index, 0)))
                t = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    t[i] = cutlass.Float32(0)
                    for j in cutlass.range_constexpr(3):
                        t[i] += cutlass.Float32(
                            Data.load((index, 3 + 3 * j + i))
                        ) * cutlass.Float32(Data.load((index, j)))
                radius = cutlass.Float32(0)
                size0, size1 = (
                    cutlass.Float32(Data.load((index, 12))),
                    cutlass.Float32(Data.load((index, 13))),
                )
                if kind == 0:
                    radius = (
                        cute.math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + size0
                    )
                elif kind == 1:
                    for i in cutlass.range_constexpr(3):
                        value = abs(t[i]) + cutlass.Float32(Data.load((index, 12 + i)))
                        radius += value * value
                    radius = cute.math.sqrt(radius)
                elif kind == 2:
                    z = abs(t[2]) + size1
                    radius = cute.math.sqrt(t[0] * t[0] + t[1] * t[1] + z * z) + size0
                elif kind == 3:
                    radial = cute.math.sqrt(t[0] * t[0] + t[1] * t[1]) + size0
                    z = abs(t[2]) + size1
                    radius = cute.math.sqrt(radial * radial + z * z)
                else:
                    vertex = cutlass.Int32(0)
                    while vertex < cutlass.Int32(Shapes.load((index, 3))):
                        square = cutlass.Float32(0)
                        for i in cutlass.range_constexpr(3):
                            value = cutlass.Float32(
                                Vertices.load(
                                    (cutlass.Int32(Shapes.load((index, 2))) + vertex, i)
                                )
                            )
                            square += value * value
                        radius = max(radius, cutlass.Float32(cute.math.sqrt(square)))
                        vertex += 1
                if kind < 4:
                    radius *= cutlass.Float32(1.0000009536743164)
                Radii.store(
                    nextafter(cutlass.Float32(radius), cutlass.Float32(float("inf"))),
                    index,
                )


@aot_kernel("mesh_contact_flags")
class ContactFlagsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact_flags",
            tensors=(
                SymbolicTensorSpec(
                    "plane",
                    "int32",
                    (
                        SymDim("plane0"),
                        SymDim("plane1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mask",
                    "int32",
                    (SymDim("mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        plane: CuteTensorLike,
        mask: CuteTensorLike,
        flags: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(mask, mode=[0])
        if n > 0:
            plane_view: GMemRead[I32] = GMemRead(plane, alignment_bytes=4)
            mask_view: GMemRead[I32] = GMemRead(mask, alignment_bytes=4)
            flags_view: GMemWrite[I32] = GMemWrite(flags, alignment_bytes=4)
            self.kernel(
                plane_view, mask_view, flags_view, cute.size(mask, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        plane: GMemRead[I32],
        mask: GMemRead[I32],
        flags: GMemWrite[I32],
        mask_extent0: IndexLike,
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < mask_extent0:
            flags.store(cutlass.Int32(plane.load((i, 0)) != -2 or mask.load(i) != 0), i)


@aot_kernel("mesh_contact_sites")
class ContactSitesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact_sites",
            tensors=(
                SymbolicTensorSpec(
                    "prefix",
                    "int32",
                    (SymDim("prefix0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "vertices",
                    "int32",
                    (SymDim("vertices0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "slots",
                    "int32",
                    (SymDim("slots0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ranges",
                    "int32",
                    (SymDim("ranges0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        prefix: CuteTensorLike,
        vertices: CuteTensorLike,
        slots: CuteTensorLike,
        ranges: CuteTensorLike,
        soft: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(prefix, mode=[0]), cute.size(ranges, mode=[0]))
        if n > 0:
            prefix_view: GMemRead[I32] = GMemRead(prefix, alignment_bytes=4)
            vertices_view: GMemWrite[I32] = GMemWrite(vertices, alignment_bytes=4)
            slots_view: GMemWrite[I32] = GMemWrite(slots, alignment_bytes=4)
            ranges_view: GMemReadWrite[I32] = GMemReadWrite(ranges, alignment_bytes=4)
            self.kernel(
                prefix_view,
                vertices_view,
                slots_view,
                ranges_view,
                soft,
                cute.size(prefix, mode=[0]),
                cute.size(ranges, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        prefix: GMemRead[I32],
        vertices: GMemWrite[I32],
        slots: GMemWrite[I32],
        ranges: GMemReadWrite[I32],
        soft: IndexLike,
        prefix_extent0: IndexLike,
        ranges_extent0: IndexLike,
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < prefix_extent0:
            count = prefix.load(i)
            before = cutlass.Int32(0)
            if i > 0:
                before = prefix.load(i - 1)
            if count != before:
                vertices.store(i, count - 1)
                if i >= soft:
                    slots.store(i - soft, count - 1 - soft)
        if i < ranges_extent0:
            end = cutlass.Int32(ranges.load(i))
            if end > 0:
                ranges.store(prefix.load(soft + end - 1) - soft, i)


@aot_kernel("mesh_contact_counts")
class ContactCountsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact_counts",
            tensors=(
                SymbolicTensorSpec(
                    "Prefix",
                    "int32",
                    (SymDim("Prefix0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Counts",
                    "int32",
                    (SymDim("Counts0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Prefix: CuteTensorLike,
        Counts: CuteTensorLike,
        soft: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = 1
        if n > 0:
            Prefix_view: GMemRead[I32] = GMemRead(Prefix, alignment_bytes=4)
            Counts_view: GMemReadWrite[I32] = GMemReadWrite(Counts, alignment_bytes=4)
            self.kernel(
                Prefix_view, Counts_view, soft, cute.size(Prefix, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Prefix: GMemRead[I32],
        Counts: GMemReadWrite[I32],
        soft: IndexLike,
        prefix_extent0: IndexLike,
    ) -> None:
        if cute.arch.thread_idx()[0] == 0:
            Counts.store(
                cutlass.Int32(Prefix.load(max(soft - 1, 0)))
                if cutlass.Int32(soft) > 0
                else 0,
                0,
            )
            Counts.store(
                Prefix.load(prefix_extent0 - 1) - cutlass.Int32(Counts.load(0)), 1
            )
            Counts.store(0, 2)
            Counts.store(0, 3)


@aot_kernel("mesh_membership_geometry_surface")
class MembershipGeometrySurfaceKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="membership_geometry_surface",
            tensors=(
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Edge",
                    "int32",
                    (
                        SymDim("Edge0"),
                        SymDim("Edge1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Mask",
                    "int32",
                    (SymDim("Mask0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Tri: CuteTensorLike,
        Edge: CuteTensorLike,
        Mask: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(Tri, mode=[0]), cute.size(Edge, mode=[0]))
        if n > 0:
            Tri_view: GMemRead[I32] = GMemRead(Tri, alignment_bytes=4)
            Edge_view: GMemRead[I32] = GMemRead(Edge, alignment_bytes=4)
            Mask_view: GMemWrite[I32] = GMemWrite(Mask, alignment_bytes=4)
            self.kernel(
                Tri_view,
                Edge_view,
                Mask_view,
                cute.size(Tri, mode=[0]),
                cute.size(Edge, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Tri: GMemRead[I32],
        Edge: GMemRead[I32],
        Mask: GMemWrite[I32],
        tri_extent0: IndexLike,
        edge_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < tri_extent0:
            for h in cutlass.range_constexpr(3):
                Mask.store(1, cutlass.Int32(Tri.load((index, h))))
        if index < edge_extent0:
            for h in cutlass.range_constexpr(2):
                vertex = cutlass.Int32(Edge.load((index, h + 2)))
                if vertex >= 0:
                    Mask.store(1, vertex)


@aot_kernel("mesh_grid")
class GridKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="grid",
            tensors=(
                SymbolicTensorSpec(
                    "Q",
                    "float32",
                    (
                        SymDim("Q0"),
                        SymDim("Q1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Tri",
                    "int32",
                    (
                        SymDim("Tri0"),
                        SymDim("Tri1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Q: CuteTensorLike,
        Tri: CuteTensorLike,
        resolution: IndexLike,
        size: RealLike,
        x: RealLike,
        y: RealLike,
        z: RealLike,
        alternating: Boolean,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(Q, mode=[0]), cute.size(Tri, mode=[0]))
        if n > 0:
            Q_view: GMemWrite[F32] = GMemWrite(Q, alignment_bytes=4)
            Tri_view: GMemWrite[I32] = GMemWrite(Tri, alignment_bytes=4)
            self.kernel(
                Q_view,
                Tri_view,
                resolution,
                size,
                x,
                y,
                z,
                alternating,
                cute.size(Q, mode=[0]),
                cute.size(Tri, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Q: GMemWrite[F32],
        Tri: GMemWrite[I32],
        resolution: IndexLike,
        size: RealLike,
        x: RealLike,
        y: RealLike,
        z: RealLike,
        alternating: Boolean,
        q_extent0: IndexLike,
        tri_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < q_extent0:
                step = size / cutlass.Float32(resolution - 1)
                for axis in cutlass.range_constexpr(2):
                    i = index % resolution if axis == 0 else index // resolution
                    origin = x if axis == 0 else y
                    position = cutlass.Float32(
                        cute.math.add(origin, cute.math.mul(cutlass.Float32(i), step))
                    )
                    if not alternating:
                        resolution_active = i == resolution - 1
                        if resolution_active:
                            position = size / cutlass.Float32(2)
                    Q.store(position, (index, axis))
                Q.store(z, (index, 2))
            if index < tri_extent0:
                cell, side = (index // 2, index % 2)
                i, j = (cell % (resolution - 1), cell // (resolution - 1))
                a = j * resolution + i
                b, d, c = (a + 1, a + resolution, a + resolution + 1)
                if alternating and i + j & 1 != 0:
                    Tri.store(a if side == 0 else b, (index, 0))
                    Tri.store(b if side == 0 else c, (index, 1))
                    Tri.store(d, (index, 2))
                else:
                    Tri.store(a, (index, 0))
                    Tri.store(b if side == 0 else c, (index, 1))
                    Tri.store(c if side == 0 else d, (index, 2))


@aot_kernel("mesh_collision_edges")
class CollisionEdgesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="collision_edges",
            tensors=(
                SymbolicTensorSpec(
                    "Edges",
                    "int32",
                    (
                        SymDim("Edges0"),
                        SymDim("Edges1"),
                    ),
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
                    "Flags",
                    "int32",
                    (SymDim("Flags0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Edges: CuteTensorLike,
        Keys: CuteTensorLike,
        Order: CuteTensorLike,
        Flags: CuteTensorLike,
        soft: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Edges, mode=[0])
        if n > 0:
            Edges_view: GMemRead[I32] = GMemRead(Edges, alignment_bytes=4)
            Keys_view: GMemRead[U32] = GMemRead(Keys, alignment_bytes=4)
            Order_view: GMemRead[I32] = GMemRead(Order, alignment_bytes=4)
            Flags_view: GMemWrite[I32] = GMemWrite(Flags, alignment_bytes=4)
            self.kernel(
                Edges_view,
                Keys_view,
                Order_view,
                Flags_view,
                soft,
                cute.size(Edges, mode=[0]),
                cute.size(Order, mode=[0]),
                cute.size(Keys, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Edges: GMemRead[I32],
        Keys: GMemRead[U32],
        Order: GMemRead[I32],
        Flags: GMemWrite[I32],
        soft: IndexLike,
        edges_extent0: IndexLike,
        order_extent0: IndexLike,
        keys_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < edges_extent0:
                u, v = (
                    cutlass.Int32(Edges.load((index, 2))),
                    cutlass.Int32(Edges.load((index, 3))),
                )
                low, high = (cutlass.Uint32(min(u, v)), cutlass.Uint32(max(u, v)))
                begin = key_lower_bound(Keys, Order, order_extent0, low, high)
                found = cutlass.Boolean(u < soft)
                if begin < keys_extent0:
                    row = cutlass.Int32(Order.load(begin))
                    found = found or (
                        Keys.load((row, 0)) == low and Keys.load((row, 1)) == high
                    )
                Flags.store(cutlass.Int32(found), index)


@aot_kernel("mesh_mesh_edge_second")
class MeshEdgeSecondKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mesh_edge_second",
            tensors=(
                SymbolicTensorSpec(
                    "Reps",
                    "int32",
                    (SymDim("Reps0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Inverse",
                    "int32",
                    (SymDim("Inverse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Second",
                    "int32",
                    (
                        SymDim("Second0"),
                        SymDim("Second1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Reps: CuteTensorLike,
        Inverse: CuteTensorLike,
        Second: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Inverse, mode=[0])
        if n > 0:
            Reps_view: GMemRead[I32] = GMemRead(Reps, alignment_bytes=4)
            Inverse_view: GMemRead[I32] = GMemRead(Inverse, alignment_bytes=4)
            Second_view: GMemWrite[I32] = GMemWrite(
                EdgeIncidence(
                    self.spec,
                    Second.iterator,
                    cutlass.Int32(cute.get(Second.stride, mode=[0])),
                    cutlass.Int32(cute.get(Second.stride, mode=[1])),
                ),
                alignment_bytes=4,
            )
            self.kernel(
                Reps_view, Inverse_view, Second_view, cute.size(Inverse, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Reps: GMemRead[I32],
        Inverse: GMemRead[I32],
        Second: GMemWrite[I32],
        inverse_extent0: IndexLike,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < inverse_extent0:
            group = cutlass.Int32(Inverse.load(index))
            if index != cutlass.Int32(Reps.load(group)):
                Second.store(index, group)


@aot_kernel("mesh_validate_indices")
class ValidateIndicesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="validate_indices",
            tensors=(
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (
                        SymDim("Rows0"),
                        SymDim("Rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Rows: CuteTensorLike,
        Error: Addressable,
        vertices: IndexLike,
        lower: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(Rows, mode=[0])
        if n > 0:
            Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                IndexReport(
                    self.spec,
                    Error.iterator,
                    cutlass.Int32(cute.get(Error.stride, mode=[0])),
                ),
                alignment_bytes=4,
            )
            self.kernel(
                Rows_view,
                Error_view,
                vertices,
                lower,
                cute.size(Rows, mode=[0]),
                cute.size(Rows, mode=[1]),
                cute.size(Error, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Rows: GMemRead[I32],
        Error: GMemWrite[I32],
        vertices: IndexLike,
        lower: IndexLike,
        rows_extent0: IndexLike,
        rows_extent1: IndexLike,
        error_extent0: IndexLike,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < rows_extent0:
                missing = cutlass.Boolean(False)
                for i in cutlass.range(rows_extent1):
                    value = cutlass.Int32(Rows.load((index, i)))
                    missing = missing or value < 0
                    if value < lower or value >= vertices:
                        Error.store(cutlass.Int32(1), 0)
                    if value >= 0:
                        for j in cutlass.range(i):
                            if Rows.load((index, j)) == value:
                                Error.store(cutlass.Int32(1), 0)
                if lower < 0 and cutlass.Int32(error_extent0) > 1 and missing:
                    Error.store(cutlass.Int32(1), 1)


@aot_kernel("mesh_sum")
class SumKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="sum",
            tensors=(
                SymbolicTensorSpec(
                    "A",
                    "float32",
                    (SymDim("A0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Result",
                    "float32",
                    (SymDim("Result0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, A: CuteTensorLike, Result: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(A, mode=[0])
        if n > 0:
            A_view: GMemRead[F32] = GMemRead(A, alignment_bytes=4)
            Result_view: GMemWrite[F32] = GMemWrite(Result, alignment_bytes=4)
            self.kernel(A_view, Result_view, cute.size(A, mode=[0])).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, A: GMemRead[F32], Result: GMemWrite[F32], a_extent0: IndexLike
    ) -> None:
        block = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        index = block * self.spec.threads + lane
        total = (
            cutlass.Float32(A.load(index)) if index < a_extent0 else cutlass.Float32(0)
        )
        smem = cutlass.utils.SmemAllocator()
        values = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_ordered_layout((self.spec.threads,), order=(0,)),
            4,
        )
        with ReductionWorkspace(self.spec, (values,)) as ws:
            for step in cutlass.range_constexpr(7):
                stride = 64 >> step
                with ws.produce_stage() as dst:
                    if lane >= stride and lane < 2 * stride:
                        dst.store(total, lane)
                cute.arch.sync_threads()
                with ws.consume_stage() as src:
                    if lane < stride:
                        total += src.as_read_view().load(lane + stride)
        if lane == 0:
            Result.store(total, block)


@aot_kernel("mesh_topology_features")
class TopologyFeaturesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="topology_features",
            tensors=(
                SymbolicTensorSpec(
                    "Triangles",
                    "int32",
                    (
                        SymDim("Triangles0"),
                        SymDim("Triangles1"),
                    ),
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
                    "Features",
                    "int32",
                    (SymDim("Features0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Triangles: CuteTensorLike,
        Keys: CuteTensorLike,
        Order: CuteTensorLike,
        Features: CuteTensorLike,
        Error: Addressable,
        vertex_count: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n = max(1, max(cute.size(Triangles, mode=[0]), cute.size(Order, mode=[0])))
        if n > 0:
            Triangles_view: GMemRead[I32] = GMemRead(Triangles, alignment_bytes=4)
            Keys_view: GMemRead[U32] = GMemRead(Keys, alignment_bytes=4)
            Order_view: GMemRead[I32] = GMemRead(Order, alignment_bytes=4)
            Features_view: GMemWrite[I32] = GMemWrite(Features, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Triangles_view,
                Keys_view,
                Order_view,
                Features_view,
                Error_view,
                vertex_count,
                cute.size(Order, mode=[0]),
                cute.size(Triangles, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Triangles: GMemRead[I32],
        Keys: GMemRead[U32],
        Order: GMemRead[I32],
        Features: GMemWrite[I32],
        Error: GMemWrite[I32],
        vertex_count: IndexLike,
        order_extent0: IndexLike,
        triangles_extent0: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            if index == 0:
                Features.store(vertex_count, 0)
                Features.store(vertex_count + order_extent0, 1)
                Features.store(vertex_count + order_extent0 + triangles_extent0, 2)
            if index < cutlass.Int32(order_extent0) and index > 0:
                prev, curr = (
                    cutlass.Int32(Order.load(index - 1)),
                    cutlass.Int32(Order.load(index)),
                )
                if Keys.load((prev, 0)) == Keys.load((curr, 0)) and Keys.load(
                    (prev, 1)
                ) == Keys.load((curr, 1)):
                    Error.store(cutlass.Int32(1), 0)
            if index < cutlass.Int32(triangles_extent0):
                proxy = cutlass.Int32(Triangles.load((index, 0))) == cutlass.Int32(
                    Triangles.load((index, 1))
                ) and cutlass.Int32(Triangles.load((index, 0))) == cutlass.Int32(
                    Triangles.load((index, 2))
                )
                for h in cutlass.range_constexpr(3):
                    u, v = (
                        cutlass.Int32(Triangles.load((index, (h + 1) % 3))),
                        cutlass.Int32(Triangles.load((index, (h + 2) % 3))),
                    )
                    low, high = (cutlass.Uint32(min(u, v)), cutlass.Uint32(max(u, v)))
                    begin = key_lower_bound(Keys, Order, order_extent0, low, high)
                    result = cutlass.Int32(-1)
                    if not proxy:
                        if begin < order_extent0:
                            row = cutlass.Int32(Order.load(begin))
                            if (
                                Keys.load((row, 0)) == low
                                and Keys.load((row, 1)) == high
                            ):
                                result = vertex_count + row
                        if result < 0:
                            Error.store(cutlass.Int32(2), 0)
                    Features.store(result, 3 + 3 * index + h)


@aot_kernel("mesh_components")
class ComponentsKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="components",
            tensors=(
                SymbolicTensorSpec(
                    "cells",
                    "int32",
                    (SymDim("Elements"), SymDim("Corners")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "parents",
                    "int32",
                    (SymDim("Vertices"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, cells: CuteTensorLike, parents: Addressable, stream: CuteStreamLike
    ) -> None:
        count = cute.size(cells, mode=[0])
        if count > 0:
            indices: GMemRead[I32] = GMemRead(cells, alignment_bytes=4)
            links: GMemReadWrite[I32] = GMemReadWrite(
                ComponentParents(
                    self.spec,
                    parents.iterator,
                    cutlass.Int32(cute.size(parents, mode=[0])),
                    cutlass.Int32(cute.get(parents.stride, mode=[0])),
                ),
                alignment_bytes=4,
            )
            self.kernel(indices, links, count, cute.size(cells, mode=[1])).launch(
                grid=(cute.ceil_div(count, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        cells: GMemRead[I32],
        parents: GMemReadWrite[I32],
        count: IndexLike,
        corners: IndexLike,
    ) -> None:
        row = cute.arch.block_idx()[0] * self.spec.threads + cute.arch.thread_idx()[0]
        if row < count:
            for corner in cutlass.range(1, corners):
                parents.store(cells.load((row, corner)), cells.load((row, 0)))


@aot_kernel("mesh_surface_keys")
class SurfaceKeysKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="surface_keys",
            tensors=(
                SymbolicTensorSpec(
                    "triangles",
                    "int32",
                    (
                        SymDim("triangles0"),
                        SymDim("triangles1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "keys",
                    "uint32",
                    (
                        SymDim("keys0"),
                        SymDim("keys1"),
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
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, triangles: CuteTensorLike, keys: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = 3 * cute.size(triangles, mode=[0])
        if n > 0:
            triangles_view: GMemRead[I32] = GMemRead(triangles, alignment_bytes=4)
            keys_view: GMemWrite[U32] = GMemWrite(keys, alignment_bytes=4)
            self.kernel(
                triangles_view, keys_view, cute.size(triangles, mode=[0])
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, triangles: GMemRead[I32], keys: GMemWrite[U32], triangles_extent0: Int32
    ) -> None:
        block = cute.arch.block_idx()[0]
        index = block * 128 + cute.arch.thread_idx()[0]
        if index < 3 * triangles_extent0:
            triangle, corner = (index // 3, index % 3)
            a = cutlass.Int32(triangles.load((triangle, corner)))
            b = cutlass.Int32(triangles.load((triangle, (corner + 1) % 3)))
            keys.store(cutlass.Uint32(min(a, b)), (index, 0))
            keys.store(cutlass.Uint32(max(a, b)), (index, 1))


@aot_kernel("mesh_mesh_reference")
class MeshReferenceKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mesh_reference",
            tensors=(
                SymbolicTensorSpec(
                    "Q",
                    "float32",
                    (
                        SymDim("Q0"),
                        SymDim("Q1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tri_indices",
                    "int32",
                    (
                        SymDim("tri_indices0"),
                        SymDim("tri_indices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tri_poses",
                    "float32",
                    (
                        SymDim("tri_poses0"),
                        SymDim("tri_poses1"),
                        SymDim("tri_poses2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tri_areas",
                    "float32",
                    (SymDim("tri_areas0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_indices",
                    "int32",
                    (
                        SymDim("edge_indices0"),
                        SymDim("edge_indices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_rest_length",
                    "float32",
                    (SymDim("edge_rest_length0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_rest_angle",
                    "float32",
                    (SymDim("edge_rest_angle0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tet_indices",
                    "int32",
                    (
                        SymDim("tet_indices0"),
                        SymDim("tet_indices1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tet_poses",
                    "float32",
                    (
                        SymDim("tet_poses0"),
                        SymDim("tet_poses1"),
                        SymDim("tet_poses2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Error",
                    "int32",
                    (SymDim("Error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Q: CuteTensorLike,
        tri_indices: CuteTensorLike,
        tri_poses: CuteTensorLike,
        tri_areas: CuteTensorLike,
        edge_indices: CuteTensorLike,
        edge_rest_length: CuteTensorLike,
        edge_rest_angle: CuteTensorLike,
        tet_indices: CuteTensorLike,
        tet_poses: CuteTensorLike,
        Error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = max(
            cute.size(tri_indices, mode=[0]),
            max(cute.size(edge_indices, mode=[0]), cute.size(tet_indices, mode=[0])),
        )
        if n > 0:
            Q_view: GMemRead[F32] = GMemRead(Q, alignment_bytes=4)
            tri_indices_view: GMemRead[I32] = GMemRead(tri_indices, alignment_bytes=4)
            tri_poses_view: GMemWrite[F32] = GMemWrite(tri_poses, alignment_bytes=4)
            tri_areas_view: GMemWrite[F32] = GMemWrite(tri_areas, alignment_bytes=4)
            edge_indices_view: GMemRead[I32] = GMemRead(edge_indices, alignment_bytes=4)
            edge_rest_length_view: GMemWrite[F32] = GMemWrite(
                edge_rest_length, alignment_bytes=4
            )
            edge_rest_angle_view: GMemWrite[F32] = GMemWrite(
                edge_rest_angle, alignment_bytes=4
            )
            tet_indices_view: GMemRead[I32] = GMemRead(tet_indices, alignment_bytes=4)
            tet_poses_view: GMemWrite[F32] = GMemWrite(tet_poses, alignment_bytes=4)
            Error_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, Error.iterator), alignment_bytes=4
            )
            self.kernel(
                Q_view,
                tri_indices_view,
                tri_poses_view,
                tri_areas_view,
                edge_indices_view,
                edge_rest_length_view,
                edge_rest_angle_view,
                tet_indices_view,
                tet_poses_view,
                Error_view,
                cute.size(tri_indices, mode=[0]),
                cute.size(edge_indices, mode=[0]),
                cute.size(tet_indices, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        Q: GMemRead[F32],
        tri_indices: GMemRead[I32],
        tri_poses: GMemWrite[F32],
        tri_areas: GMemWrite[F32],
        edge_indices: GMemRead[I32],
        edge_rest_length: GMemWrite[F32],
        edge_rest_angle: GMemWrite[F32],
        tet_indices: GMemRead[I32],
        tet_poses: GMemWrite[F32],
        Error: GMemWrite[I32],
        tri_indices_extent0: Int32,
        edge_indices_extent0: Int32,
        tet_indices_extent0: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = _block * 128 + _lane
            if index < tri_indices_extent0:
                u, v, cross = local_arrays(3, (3,), cutlass.Float32)
                square = cutlass.Float32(0)
                product = cutlass.Float32(0)
                cross_square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    u[i] = cutlass.Float32(
                        Q.load((cutlass.Int32(tri_indices.load((index, 1))), i))
                    ) - cutlass.Float32(
                        Q.load((cutlass.Int32(tri_indices.load((index, 0))), i))
                    )
                    v[i] = cutlass.Float32(
                        Q.load((cutlass.Int32(tri_indices.load((index, 2))), i))
                    ) - cutlass.Float32(
                        Q.load((cutlass.Int32(tri_indices.load((index, 0))), i))
                    )
                    square += u[i] * u[i]
                    product += u[i] * v[i]
                for i in cutlass.range_constexpr(3):
                    j, k = ((i + 1) % 3, (i + 2) % 3)
                    cross[i] = u[j] * v[k] - u[k] * v[j]
                    cross_square += cross[i] * cross[i]
                length, area2 = (cute.math.sqrt(square), cute.math.sqrt(cross_square))
                if area2 < 1e-12:
                    Error.store(cutlass.Int32(4), 0)
                tri_poses.store(
                    cutlass.Float32(cutlass.Float32(1) / length), (index, 0, 0)
                )
                tri_poses.store(
                    cutlass.Float32(-product / (length * area2)), (index, 0, 1)
                )
                tri_poses.store(cutlass.Float32(0), (index, 1, 0))
                tri_poses.store(cutlass.Float32(length / area2), (index, 1, 1))
                tri_areas.store(cutlass.Float32(area2 * cutlass.Float32(0.5)), index)
            if index < edge_indices_extent0:
                ev, n1, n2 = local_arrays(3, (3,), cutlass.Float32)
                square = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    ev[i] = cutlass.Float32(
                        Q.load((cutlass.Int32(edge_indices.load((index, 3))), i))
                    ) - cutlass.Float32(
                        Q.load((cutlass.Int32(edge_indices.load((index, 2))), i))
                    )
                    square += ev[i] * ev[i]
                length = cute.math.sqrt(square)
                edge_rest_length.store(cutlass.Float32(length), index)
                edge_rest_angle.store(cutlass.Float32(0), index)
                if (
                    cutlass.Int32(edge_indices.load((index, 0))) >= 0
                    and cutlass.Int32(edge_indices.load((index, 1))) >= 0
                ):
                    vectors = cute.make_rmem_tensor(
                        cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
                    )
                    for i in cutlass.range_constexpr(3):
                        for vector in cutlass.range_constexpr(4):
                            head = 3 if vector == 1 or vector == 2 else 2
                            vectors[vector, i] = cutlass.Float32(
                                Q.load(
                                    (cutlass.Int32(edge_indices.load((index, head))), i)
                                )
                            ) - cutlass.Float32(
                                Q.load(
                                    (
                                        cutlass.Int32(
                                            edge_indices.load((index, vector // 2))
                                        ),
                                        i,
                                    )
                                )
                            )
                    square1 = cutlass.Float32(0)
                    square2 = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        n1[i] = cutlass.Float32(
                            cutlass.Float32(
                                cutlass.Float32(vectors[0, j] * vectors[1, k])
                                - cutlass.Float32(vectors[0, k] * vectors[1, j])
                            )
                        )
                        n2[i] = cutlass.Float32(
                            cutlass.Float32(
                                cutlass.Float32(vectors[2, j] * vectors[3, k])
                                - cutlass.Float32(vectors[2, k] * vectors[3, j])
                            )
                        )
                        square1 += n1[i] * n1[i]
                        square2 += n2[i] * n2[i]
                    for i in cutlass.range_constexpr(3):
                        n1[i] /= cute.math.sqrt(square1)
                        n2[i] /= cute.math.sqrt(square2)
                    sine = cutlass.Float32(0)
                    cosine = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        sine += (n1[j] * n2[k] - n1[k] * n2[j]) * (ev[i] / length)
                        cosine += n1[i] * n2[i]
                    edge_rest_angle.store(
                        cutlass.Float32(
                            cute.math.atan2(
                                sine,
                                min(
                                    cutlass.Float32(1), max(cutlass.Float32(-1), cosine)
                                ),
                            )
                        ),
                        index,
                    )
            if index < tet_indices_extent0:
                dm, cof = local_arrays(2, (3, 3), cutlass.Float32)
                for _index in cutlass.range_constexpr(9):
                    i, j = (_index // 3, _index % 3)
                    dm[i, j] = cutlass.Float32(
                        Q.load((cutlass.Int32(tet_indices.load((index, j + 1))), i))
                    ) - cutlass.Float32(
                        Q.load((cutlass.Int32(tet_indices.load((index, 0))), i))
                    )
                for _index in cutlass.range_constexpr(9):
                    i, j = (_index // 3, _index % 3)
                    cof[i, j] = cofactor(dm, i, j)
                det = dm[0, 0] * cof[0, 0] + dm[0, 1] * cof[0, 1] + dm[0, 2] * cof[0, 2]
                if det <= 1e-12:
                    Error.store(cutlass.Int32(8), 0)
                for _index in cutlass.range_constexpr(9):
                    i, j = (_index // 3, _index % 3)
                    tet_poses.store(cutlass.Float32(cof[j, i] / det), (index, i, j))


@aot_kernel("mesh_mark_tet_vertices")
class MarkTetVerticesKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mark_tet_vertices",
            tensors=(
                SymbolicTensorSpec(
                    "tets",
                    "int32",
                    (
                        SymDim("tets0"),
                        SymDim("tets1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "membership",
                    "int32",
                    (SymDim("membership0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self, tets: CuteTensorLike, membership: Addressable, stream: CuteStreamLike
    ) -> None:
        n = 4 * cute.size(tets, mode=[0])
        if n > 0:
            tets_view: GMemRead[I32] = GMemRead(tets, alignment_bytes=4)
            membership_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, membership.iterator), alignment_bytes=4
            )
            self.kernel(
                tets_view,
                membership_view,
                cute.size(tets, mode=[0]),
                cute.size(membership, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        tets: GMemRead[I32],
        membership: GMemWrite[I32],
        tets_extent0: Int32,
        membership_extent0: Int32,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < tets_extent0 * 4:
            vertex = cutlass.Int32(tets.load((index // 4, index % 4)))
            if 0 <= vertex < membership_extent0:
                membership.store(cutlass.Int32(1), vertex)


@aot_kernel("mesh_validate_shell")
@variants(
    ComparisonSpec("float32"),
    ComparisonSpec("int32"),
    ComparisonSpec("float64"),
    ComparisonSpec("int64"),
)
class ValidateShellKernel(CuteKernel[ComparisonSpec]):
    @classmethod
    def default_spec(cls) -> ComparisonSpec:
        return ComparisonSpec("float32")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"validate_shell_{self.spec.dtype}",
            tensors=(
                SymbolicTensorSpec(
                    "triangles",
                    "int32",
                    (
                        SymDim("triangles0"),
                        SymDim("triangles1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "membership",
                    "int32",
                    (SymDim("membership0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "thickness",
                    self.spec.dtype,
                    (SymDim("thickness0"),),
                    8 if self.spec.dtype in ("float64", "int64") else 4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "error",
                    "int32",
                    (SymDim("error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.spec.threads - 1) // self.spec.threads, 1, 1),
            block=(self.spec.threads, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        triangles: CuteTensorLike,
        tet_count: Int32,
        membership: CuteTensorLike,
        thickness: CuteTensorLike,
        error: Addressable,
        require_positive: Int32,
        compute_max: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = max(
            3 * cute.size(triangles, mode=[0]),
            cute.size(thickness, mode=[0]) if compute_max != 0 else 0,
        )
        if n > 0:
            triangles_view: GMemRead[I32] = GMemRead(triangles, alignment_bytes=4)
            membership_view: GMemRead[I32] = GMemRead(membership, alignment_bytes=4)
            thickness_view: GMemRead[F32 | F64 | I32 | I64] = GMemRead(
                thickness,
                alignment_bytes=8 if self.spec.dtype in ("float64", "int64") else 4,
            )
            error_view: GMemWrite[I32] = GMemWrite(
                ShellReport(self.spec, error.iterator), alignment_bytes=4
            )
            self.kernel(
                triangles_view,
                tet_count,
                membership_view,
                thickness_view,
                error_view,
                require_positive,
                compute_max,
                cute.size(thickness, mode=[0]),
                cute.size(triangles, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, self.spec.threads), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        triangles: GMemRead[I32],
        tet_count: Int32,
        membership: GMemRead[I32],
        thickness: GMemRead[F32 | F64 | I32 | I64],
        error: GMemWrite[I32],
        require_positive: Int32,
        compute_max: Int32,
        thickness_extent0: Int32,
        triangles_extent0: Int32,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        index = cute.arch.block_idx()[0] * 128 + tid
        if compute_max != 0:
            maximum = cutlass.Float64(0)
            if index < thickness_extent0:
                value = cutlass.Float64(thickness.load(index))
                if value > 0:
                    maximum = value
            for level in cutlass.range_constexpr(5):
                maximum = max(
                    maximum, cute.arch.shuffle_sync_down(maximum, 16 >> level)
                )
            if tid % 32 == 0:
                bits = maximum.bitcast(cutlass.Uint64)
                error.store(bits, 4)
        if index < triangles_extent0 * 3:
            vertex = cutlass.Int32(triangles.load((index // 3, index % 3)))
            shell = cutlass.Boolean(False)
            if 0 <= vertex < thickness_extent0:
                if tet_count == 0:
                    shell = True
                else:
                    shell = cutlass.Int32(membership.load(vertex)) == 0
                if shell and require_positive != 0:
                    shell = cutlass.Float64(thickness.load(vertex)) <= 0
            if shell:
                error.store(cutlass.Int32(1), 2)
