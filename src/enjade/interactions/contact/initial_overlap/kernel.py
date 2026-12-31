"""Detect round primitive overlaps while preserving report capacity."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.features.components import ShapeStateData
from enjade.core.geometry.queries.common import mesh_eligible
from enjade.core.geometry.simplex.common import segment_witness, shape_segment
from enjade.interactions.contact.initial_overlap.components import OverlapCounter
from enjade.interactions.contact.initial_overlap.spec import OverlapSpec


@aot_kernel("contact_preparation_initial_overlaps")
class InitialOverlapsKernel(CuteKernel[OverlapSpec]):
    @classmethod
    def default_spec(cls) -> OverlapSpec:
        return OverlapSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initial_overlaps",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (SymDim("integers"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "F",
                    "float32",
                    (SymDim("scalars"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Pose",
                    "float32",
                    (SymDim("worlds"), SymDim("bodies"), SymDim("pose_fields")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Hits",
                    "int32",
                    (SymDim("rows"), SymDim("hit_fields")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, count: int) -> LaunchConfig:
        assert count > 0
        return LaunchConfig(grid=(count, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        count: Int32,
        I: CuteTensorLike,
        F: CuteTensorLike,
        Pose: CuteTensorLike,
        Hits: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
        F_view: GMemRead[F32] = GMemRead(F, alignment_bytes=4)
        Pose_view: GMemRead[F32] = GMemRead(Pose, alignment_bytes=4)
        Hits_view: GMemWrite[I32] = GMemWrite(Hits, alignment_bytes=4)
        counter = OverlapCounter(self.spec, Hits.iterator)
        if count > 0:
            self.kernel(
                count,
                I_view,
                F_view,
                Pose_view,
                Hits_view,
                counter,
                cute.size(Pose, mode=[2]),
                cute.size(Hits, mode=[0]),
            ).launch(grid=(count, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        count: Int32,
        I: GMemRead[I32],
        F: GMemRead[F32],
        Pose: GMemRead[F32],
        Hits: GMemWrite[I32],
        counter: OverlapCounter,
        pose_extent: Int32,
        hit_capacity: Int32,
    ) -> None:
        a = cute.arch.block_idx()[0]
        state = ShapeStateData.from_packed(I, F, Pose, pose_extent)
        shapes, data = state.shapes, state.data
        proxies = I.load(I.load(Field.shape_geometry) + S.proxies)
        if shapes.load(a, 0) == 0 or shapes.load(a, 0) == 2:
            origin, center, axis, p0, p1, q0, q1, left, right = local_arrays(9)
            (ids,) = local_arrays(1, (4,), cutlass.Int32)
            (ownership,) = local_arrays(1, (2,), cutlass.Int32)
            ids[0] = I.load(proxies + a)
            for k in cutlass.range_constexpr(3):
                origin[k] = Pose.load((0, shapes.load(a, 1), k))
            shape_segment(state, 0, a, origin, center, axis, p0, p1)
            for b in cutlass.range(a + 1 + cute.arch.thread_idx()[0], count, 128):
                if shapes.load(b, 0) == 0 or shapes.load(b, 0) == 2:
                    for h in cutlass.range_constexpr(1, 4):
                        ids[h] = I.load(proxies + b)
                    if mesh_eligible(I, 0, ids, ownership):
                        shape_segment(state, 0, b, origin, center, axis, q0, q1)
                        segment_witness(p0, p1, q0, q1, left, right, centered=True)
                        square = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            square += (left[k] - right[k]) * (left[k] - right[k])
                        gap = (
                            cute.math.sqrt(square) - data.load(a, 12) - data.load(b, 12)
                        )
                        if gap < 0:
                            row = counter.reserve()
                            if row < hit_capacity:
                                Hits.store(a, (row, 0))
                                Hits.store(b, (row, 1))
                                Hits.store((-gap).bitcast(cutlass.Int32), (row, 2))
