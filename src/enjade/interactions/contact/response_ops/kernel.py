"""Build contact response geometry from the complete search queue."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.views.components import BorrowedIntegers
from enjade.interactions.contact.reset.common import reset_rows
from enjade.interactions.contact.reset.spec import ResetSpec
from enjade.interactions.contact.response_ops.common import (
    emit_pair,
    persistent_rows,
)
from enjade.interactions.contact.response_ops.components import (
    CarrierAtomics,
)
from enjade.interactions.contact.response_ops.spec import (
    ResponseGeometrySpec,
    RoundHistorySpec,
)


@aot_kernel("contact_contact_area_response_geometry")
@variants(
    ResponseGeometrySpec(False, False, False),
    ResponseGeometrySpec(True, False, False),
    ResponseGeometrySpec(True, True, False),
    ResponseGeometrySpec(True, False, True),
    ResponseGeometrySpec(True, True, True),
)
class ResponseGeometryKernel(CuteKernel[ResponseGeometrySpec]):
    @classmethod
    def default_spec(cls) -> ResponseGeometrySpec:
        return ResponseGeometrySpec(False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="response_geometry",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor0"),
                        SymDim("arg_body_anchor1"),
                        SymDim("arg_body_anchor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_keys",
                    "int32",
                    (
                        SymDim("arg_history_keys0"),
                        SymDim("arg_history_keys1"),
                        SymDim("arg_history_keys2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_geometry",
                    "float32",
                    (
                        SymDim("arg_history_response_geometry0"),
                        SymDim("arg_history_response_geometry1"),
                        SymDim("arg_history_response_geometry2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_heads",
                    "int32",
                    (
                        SymDim("arg_history_response_heads0"),
                        SymDim("arg_history_response_heads1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions0"),
                        SymDim("arg_integration_positions1"),
                        SymDim("arg_integration_positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_settings",
                    "float32",
                    (
                        SymDim("arg_integration_settings0"),
                        SymDim("arg_integration_settings1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_pages_Queue",
                    "int32",
                    (
                        SymDim("arg_search_pages_Queue0"),
                        SymDim("arg_search_pages_Queue1"),
                        SymDim("arg_search_pages_Queue2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_pages_Sizes",
                    "int32",
                    (
                        SymDim("arg_search_pages_Sizes0"),
                        SymDim("arg_search_pages_Sizes1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_history_data: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_search_pages_Queue: CuteTensorLike,
        arg_search_pages_Sizes: CuteTensorLike,
        jobs_limit: Int32,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_keys_view: GMemRead[I32] = GMemRead(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_search_pages_Queue_view: GMemRead[I32] = GMemRead(
            arg_search_pages_Queue, alignment_bytes=4
        )
        arg_search_pages_Sizes_view: GMemRead[I32] = GMemRead(
            arg_search_pages_Sizes, alignment_bytes=4
        )
        atomics = CarrierAtomics(
            self.spec,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            arg_integration_status.iterator,
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_body_anchor_view,
            arg_history_data_view,
            arg_history_keys_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_search_pages_Queue_view,
            arg_search_pages_Sizes_view,
            jobs_limit,
            first,
            cute.size(arg_search_pages_Queue, mode=[1]),
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_body_anchor, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
            atomics,
        ).launch(
            grid=(
                min(
                    cute.ceil_div(
                        cute.size(arg_history_response_geometry, mode=[1]), 128
                    ),
                    jobs_limit,
                ),
                cute.size(arg_search_pages_Sizes, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_history_data: GMemRead[F32],
        arg_history_keys: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        arg_search_pages_Queue: GMemRead[I32],
        arg_search_pages_Sizes: GMemRead[I32],
        jobs_limit: Int32,
        first: Int32,
        arg_search_pages_Queue_extent1: Int32,
        arg_history_response_geometry_extent1: Int32,
        arg_body_anchor_extent1: Int32,
        arg_body_anchor_extent2: Int32,
        atomics: CarrierAtomics[ResponseGeometrySpec],
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        vt = arg_search_pages_Sizes.load((world, 0))
        ee = arg_search_pages_Sizes.load((world, 1))
        for slot in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            vt + ee,
            cute.arch.grid_dim()[0] * 128,
        ):
            source = (
                slot if slot < vt else arg_search_pages_Queue_extent1 - 1 - (slot - vt)
            )
            emit_pair(
                cutlass.Int32(slot >= vt),
                arg_search_pages_Queue.load((world, source, 0)),
                arg_search_pages_Queue.load((world, source, 1)),
                world,
                self.spec.analytic,
                self.spec.mesh_support,
                self.spec.extended,
                first,
                arg_body_anchor,
                arg_history_data,
                arg_history_keys,
                arg_history_response_geometry,
                arg_history_response_heads,
                arg_integration_integers,
                arg_integration_positions,
                arg_integration_scalars,
                arg_integration_settings,
                atomics,
                arg_history_response_geometry_extent1,
                arg_body_anchor_extent1,
                arg_body_anchor_extent2,
            )


@aot_kernel("contact_contact_area_persistent_geometry")
@variants(
    ResponseGeometrySpec(False, False, False),
    ResponseGeometrySpec(True, False, False),
    ResponseGeometrySpec(True, True, False),
    ResponseGeometrySpec(True, False, True),
    ResponseGeometrySpec(True, True, True),
)
class PersistentGeometryKernel(CuteKernel[ResponseGeometrySpec]):
    @classmethod
    def default_spec(cls) -> ResponseGeometrySpec:
        return ResponseGeometrySpec(False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="persistent_geometry",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor0"),
                        SymDim("arg_body_anchor1"),
                        SymDim("arg_body_anchor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (SymDim("arg_history_control0"), SymDim("arg_history_control1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_ids",
                    "int32",
                    (
                        SymDim("arg_history_ids0"),
                        SymDim("arg_history_ids1"),
                        SymDim("arg_history_ids2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_keys",
                    "int32",
                    (
                        SymDim("arg_history_keys0"),
                        SymDim("arg_history_keys1"),
                        SymDim("arg_history_keys2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_previous",
                    "int32",
                    (SymDim("arg_history_previous0"), SymDim("arg_history_previous1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_geometry",
                    "float32",
                    (
                        SymDim("arg_history_response_geometry0"),
                        SymDim("arg_history_response_geometry1"),
                        SymDim("arg_history_response_geometry2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_heads",
                    "int32",
                    (
                        SymDim("arg_history_response_heads0"),
                        SymDim("arg_history_response_heads1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_state",
                    "float32",
                    (
                        SymDim("arg_history_state0"),
                        SymDim("arg_history_state1"),
                        SymDim("arg_history_state2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_weights",
                    "float32",
                    (
                        SymDim("arg_history_weights0"),
                        SymDim("arg_history_weights1"),
                        SymDim("arg_history_weights2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions0"),
                        SymDim("arg_integration_positions1"),
                        SymDim("arg_integration_positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_settings",
                    "float32",
                    (
                        SymDim("arg_integration_settings0"),
                        SymDim("arg_integration_settings1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_previous: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        history_jobs: Int32,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_history_control_view: GMemRead[I32] = GMemRead(
            arg_history_control, alignment_bytes=4
        )
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemRead[I32] = GMemRead(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_keys_view: GMemRead[I32] = GMemRead(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_previous_view: GMemRead[I32] = GMemRead(
            arg_history_previous, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_history_state_view: GMemRead[F32] = GMemRead(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemRead[F32] = GMemRead(
            arg_history_weights, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        atomics = CarrierAtomics(
            self.spec,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            arg_integration_status.iterator,
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_body_anchor_view,
            arg_history_control_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_keys_view,
            arg_history_previous_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            history_jobs,
            first,
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_body_anchor, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
            atomics,
        ).launch(
            grid=(history_jobs, cute.size(arg_integration_integers, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_history_control: GMemRead[I32],
        arg_history_data: GMemRead[F32],
        arg_history_ids: GMemRead[I32],
        arg_history_keys: GMemRead[I32],
        arg_history_previous: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_history_state: GMemRead[F32],
        arg_history_weights: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        history_jobs: Int32,
        first: Int32,
        arg_history_response_geometry_extent1: Int32,
        arg_body_anchor_extent1: Int32,
        arg_body_anchor_extent2: Int32,
        atomics: CarrierAtomics[ResponseGeometrySpec],
    ) -> None:
        persistent_rows(
            self.spec.analytic,
            self.spec.mesh_support,
            self.spec.extended,
            arg_body_anchor,
            arg_history_control,
            arg_history_data,
            arg_history_ids,
            arg_history_keys,
            arg_history_previous,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_state,
            arg_history_weights,
            arg_integration_integers,
            arg_integration_positions,
            arg_integration_scalars,
            arg_integration_settings,
            history_jobs,
            first,
            atomics,
            arg_history_response_geometry_extent1,
            arg_body_anchor_extent1,
            arg_body_anchor_extent2,
        )


@aot_kernel("contact_contact_area_round_history")
@variants(RoundHistorySpec(True, False))
class RoundHistoryKernel(CuteKernel[RoundHistorySpec]):
    @classmethod
    def default_spec(cls) -> RoundHistorySpec:
        return RoundHistorySpec(True, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="round_history",
            tensors=(
                SymbolicTensorSpec(
                    "arg_cursor",
                    "int32",
                    (SymDim("arg_cursor0"), SymDim("arg_cursor1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_degrees",
                    "int32",
                    (SymDim("arg_degrees0"), SymDim("arg_degrees1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (SymDim("arg_history_control0"), SymDim("arg_history_control1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_numeric_counts",
                    "int32",
                    (
                        SymDim("arg_history_numeric_counts0"),
                        SymDim("arg_history_numeric_counts1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_trial",
                    "float32",
                    (
                        SymDim("arg_integration_trial0"),
                        SymDim("arg_integration_trial1"),
                        SymDim("arg_integration_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor0"),
                        SymDim("arg_body_anchor1"),
                        SymDim("arg_body_anchor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_ids",
                    "int32",
                    (
                        SymDim("arg_history_ids0"),
                        SymDim("arg_history_ids1"),
                        SymDim("arg_history_ids2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_keys",
                    "int32",
                    (
                        SymDim("arg_history_keys0"),
                        SymDim("arg_history_keys1"),
                        SymDim("arg_history_keys2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_previous",
                    "int32",
                    (SymDim("arg_history_previous0"), SymDim("arg_history_previous1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_geometry",
                    "float32",
                    (
                        SymDim("arg_history_response_geometry0"),
                        SymDim("arg_history_response_geometry1"),
                        SymDim("arg_history_response_geometry2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_response_heads",
                    "int32",
                    (
                        SymDim("arg_history_response_heads0"),
                        SymDim("arg_history_response_heads1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_state",
                    "float32",
                    (
                        SymDim("arg_history_state0"),
                        SymDim("arg_history_state1"),
                        SymDim("arg_history_state2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_weights",
                    "float32",
                    (
                        SymDim("arg_history_weights0"),
                        SymDim("arg_history_weights1"),
                        SymDim("arg_history_weights2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions0"),
                        SymDim("arg_integration_positions1"),
                        SymDim("arg_integration_positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_settings",
                    "float32",
                    (
                        SymDim("arg_integration_settings0"),
                        SymDim("arg_integration_settings1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_cursor: CuteTensorLike,
        arg_degrees: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_history_numeric_counts: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_trial: CuteTensorLike,
        arg_body_anchor: CuteTensorLike,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_previous: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_cursor_view: GMemWrite[I32] = GMemWrite(arg_cursor, alignment_bytes=4)
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_numeric_counts_view: GMemWrite[I32] = GMemWrite(
            arg_history_numeric_counts, alignment_bytes=4
        )
        arg_integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemRead[I32] = GMemRead(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_keys_view: GMemRead[I32] = GMemRead(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_previous_view: GMemRead[I32] = GMemRead(
            arg_history_previous, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_history_state_view: GMemRead[F32] = GMemRead(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemRead[F32] = GMemRead(
            arg_history_weights, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        atomics = CarrierAtomics(
            self.spec,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            arg_integration_status.iterator,
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        flags = StatusFlags(
            ResetSpec(),
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_cursor_view,
            arg_degrees_view,
            arg_history_control_view,
            arg_history_numeric_counts_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_body_anchor_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_keys_view,
            arg_history_previous_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            first,
            cute.size(arg_integration_trial, mode=[1]),
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_body_anchor, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
            atomics,
            flags,
        ).launch(
            grid=(cute.size(arg_integration_status, mode=[0]), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_cursor: GMemWrite[I32],
        arg_degrees: GMemWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_history_numeric_counts: GMemWrite[I32],
        arg_integration_integers: GMemReadWrite[I32],
        arg_integration_status: GMemReadWrite[I32],
        arg_integration_trial: GMemRead[F32],
        arg_body_anchor: GMemRead[F32],
        arg_history_data: GMemRead[F32],
        arg_history_ids: GMemRead[I32],
        arg_history_keys: GMemRead[I32],
        arg_history_previous: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_history_state: GMemRead[F32],
        arg_history_weights: GMemRead[F32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        first: Int32,
        arg_integration_trial_extent1: Int32,
        arg_history_response_geometry_extent1: Int32,
        arg_body_anchor_extent1: Int32,
        arg_body_anchor_extent2: Int32,
        atomics: CarrierAtomics[RoundHistorySpec],
        flags: StatusFlags[ResetSpec],
    ) -> None:
        reset_rows(
            arg_cursor,
            arg_degrees,
            arg_history_control,
            arg_history_numeric_counts,
            arg_integration_integers,
            arg_integration_status,
            cutlass.Int32(1),
            arg_integration_trial_extent1,
            flags,
        )
        cute.arch.sync_threads()
        integers_read: GMemRead[I32] = GMemRead(
            BorrowedIntegers(self.spec, arg_integration_integers), alignment_bytes=4
        )
        persistent_rows(
            self.spec.analytic,
            False,
            self.spec.extended,
            arg_body_anchor,
            arg_history_control,
            arg_history_data,
            arg_history_ids,
            arg_history_keys,
            arg_history_previous,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_state,
            arg_history_weights,
            integers_read,
            arg_integration_positions,
            arg_integration_scalars,
            arg_integration_settings,
            cutlass.Int32(1),
            first,
            atomics,
            arg_history_response_geometry_extent1,
            arg_body_anchor_extent1,
            arg_body_anchor_extent2,
        )
