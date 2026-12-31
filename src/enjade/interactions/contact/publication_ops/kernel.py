"""Publish staged contact responses and allocate live history slots."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.operators.blocks.common import retire_rows_typed
from enjade.core.operators.blocks.components import (
    RetirementControl,
    RetirementCounter,
    RetirementStatus,
)
from enjade.core.operators.blocks.spec import RetirementSpec
from enjade.interactions.contact.publication_ops.common import (
    publish_fused_rows,
    response_birth_rows,
)
from enjade.interactions.contact.publication_ops.components import (
    BorrowedFree,
    FreeCounter,
    PublicationAtomics,
)
from enjade.interactions.contact.publication_ops.spec import (
    PublishSpec,
    RoundPublishSpec,
)


@aot_kernel("contact_contact_area_response_publish_fused")
@variants(PublishSpec(False, False), PublishSpec(True, False), PublishSpec(False, True))
class ResponsePublishFusedKernel(CuteKernel[PublishSpec]):
    @classmethod
    def default_spec(cls) -> PublishSpec:
        return PublishSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="response_publish_fused",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (SymDim("prior0"), SymDim("prior1"), SymDim("prior2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.analytic,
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
                    "arg_history_births",
                    "int32",
                    (SymDim("arg_history_births0"), SymDim("arg_history_births1")),
                    4,
                    "readwrite",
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
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_corner_masks",
                    "int32",
                    (
                        SymDim("arg_history_corner_masks0"),
                        SymDim("arg_history_corner_masks1"),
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
                    "arg_history_rows",
                    "int32",
                    (SymDim("arg_history_rows0"), SymDim("arg_history_rows1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_seen",
                    "int32",
                    (SymDim("arg_history_seen0"), SymDim("arg_history_seen1")),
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_inputs",
                    "float32",
                    (
                        SymDim("arg_inputs0"),
                        SymDim("arg_inputs1"),
                        SymDim("arg_inputs2"),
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
                    "arg_trial_pose",
                    "float32",
                    (
                        SymDim("arg_trial_pose0"),
                        SymDim("arg_trial_pose1"),
                        SymDim("arg_trial_pose2"),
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
        arg_body_prior: CuteTensorLike | None,
        arg_degrees: Addressable,
        arg_history_births: CuteTensorLike,
        arg_history_control: Addressable,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_history_rows: CuteTensorLike,
        arg_history_seen: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_trial: CuteTensorLike,
        arg_trial_pose: CuteTensorLike,
        publish_jobs: Int32,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_prior_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_prior is None
            else (GMemRead(arg_body_prior, alignment_bytes=4),)
        )
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_history_births_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_births, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_keys_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemRead[I32] = GMemRead(
            arg_history_corner_masks, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_history_rows_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_seen_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_seen, alignment_bytes=4
        )
        arg_history_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_weights, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_trial_pose_view: GMemRead[F32] = GMemRead(arg_trial_pose, alignment_bytes=4)
        atomics = PublicationAtomics(
            self.spec,
            arg_degrees.iterator,
            arg_history_control.iterator,
            arg_integration_status.iterator,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            cutlass.Int64(arg_degrees.stride[0]),
            cutlass.Int64(arg_history_control.stride[0]),
            cutlass.Int64(arg_integration_status.stride[0]),
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
        )
        self.kernel(
            arg_body_prior_views,
            arg_degrees_view,
            arg_history_births_view,
            arg_history_control_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_keys_view,
            arg_history_corner_masks_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_history_rows_view,
            arg_history_seen_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_integration_integers_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_trial_pose_view,
            publish_jobs,
            first,
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_history_rows, mode=[1]),
            cute.size(arg_history_data, mode=[1]),
            cutlass.Int32(cute.size(arg_body_prior, mode=[2]))
            if arg_body_prior is not None
            else cutlass.Int32(0),
            atomics,
        ).launch(
            grid=(publish_jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_prior_views: tuple[GMemRead[F32], ...],
        arg_degrees: GMemWrite[I32],
        arg_history_births: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_history_data: GMemReadWrite[F32],
        arg_history_ids: GMemReadWrite[I32],
        arg_history_keys: GMemReadWrite[I32],
        arg_history_corner_masks: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_history_rows: GMemReadWrite[I32],
        arg_history_seen: GMemReadWrite[I32],
        arg_history_state: GMemReadWrite[F32],
        arg_history_weights: GMemReadWrite[F32],
        arg_inputs: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemReadWrite[I32],
        arg_integration_trial: GMemRead[F32],
        arg_trial_pose: GMemRead[F32],
        publish_jobs: Int32,
        first: Int32,
        geometry_capacity: Int32,
        row_capacity: Int32,
        data_extent: Int32,
        pose_extent: Int32,
        atomics: PublicationAtomics[PublishSpec],
    ) -> None:
        arg_body_prior = (
            arg_body_prior_views[0]
            if cutlass.const_expr(len(arg_body_prior_views) > 0)
            else None
        )
        publish_fused_rows(
            self.spec.analytic,
            self.spec.cloth_fb,
            arg_body_prior,
            arg_history_births,
            arg_history_control,
            arg_history_data,
            arg_history_ids,
            arg_history_keys,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_rows,
            arg_history_seen,
            arg_history_state,
            arg_history_weights,
            arg_integration_integers,
            arg_integration_scalars,
            arg_integration_settings,
            arg_integration_status,
            publish_jobs,
            first,
            atomics,
            geometry_capacity,
            row_capacity,
            data_extent,
            pose_extent,
        )


@aot_kernel("contact_contact_area_response_birth")
@variants(PublishSpec(False, False), PublishSpec(True, False), PublishSpec(False, True))
class ResponseBirthKernel(CuteKernel[PublishSpec]):
    @classmethod
    def default_spec(cls) -> PublishSpec:
        return PublishSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="response_birth",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (SymDim("prior0"), SymDim("prior1"), SymDim("prior2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.analytic,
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
                    "arg_history_births",
                    "int32",
                    (SymDim("arg_history_births0"), SymDim("arg_history_births1")),
                    4,
                    "readwrite",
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
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_free",
                    "int32",
                    (SymDim("arg_history_free0"), SymDim("arg_history_free1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_free_count",
                    "int32",
                    (SymDim("arg_history_free_count0"),),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_corner_masks",
                    "int32",
                    (
                        SymDim("arg_history_corner_masks0"),
                        SymDim("arg_history_corner_masks1"),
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
                    "arg_history_rows",
                    "int32",
                    (SymDim("arg_history_rows0"), SymDim("arg_history_rows1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_seen",
                    "int32",
                    (SymDim("arg_history_seen0"), SymDim("arg_history_seen1")),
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_inputs",
                    "float32",
                    (
                        SymDim("arg_inputs0"),
                        SymDim("arg_inputs1"),
                        SymDim("arg_inputs2"),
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
                    "arg_trial_pose",
                    "float32",
                    (
                        SymDim("arg_trial_pose0"),
                        SymDim("arg_trial_pose1"),
                        SymDim("arg_trial_pose2"),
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
        arg_body_prior: CuteTensorLike | None,
        arg_degrees: Addressable,
        arg_history_births: CuteTensorLike,
        arg_history_control: Addressable,
        arg_history_data: CuteTensorLike,
        arg_history_free: CuteTensorLike,
        arg_history_free_count: Addressable,
        arg_history_ids: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_history_rows: CuteTensorLike,
        arg_history_seen: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_trial: CuteTensorLike,
        arg_trial_pose: CuteTensorLike,
        birth_jobs: Int32,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_prior_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_prior is None
            else (GMemRead(arg_body_prior, alignment_bytes=4),)
        )
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_history_births_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_births, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_data, alignment_bytes=4
        )
        arg_history_free_view: GMemRead[I32] = GMemRead(
            arg_history_free, alignment_bytes=4
        )
        arg_history_free_count_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_free_count, alignment_bytes=4
        )
        arg_history_ids_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_keys_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemRead[I32] = GMemRead(
            arg_history_corner_masks, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_history_rows_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_seen_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_seen, alignment_bytes=4
        )
        arg_history_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_weights, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_trial_pose_view: GMemRead[F32] = GMemRead(arg_trial_pose, alignment_bytes=4)
        atomics = PublicationAtomics(
            self.spec,
            arg_degrees.iterator,
            arg_history_control.iterator,
            arg_integration_status.iterator,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            cutlass.Int64(arg_degrees.stride[0]),
            cutlass.Int64(arg_history_control.stride[0]),
            cutlass.Int64(arg_integration_status.stride[0]),
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
        )
        free_counter = FreeCounter(
            self.spec,
            arg_history_free_count.iterator,
            cutlass.Int64(arg_history_free_count.stride[0]),
        )
        self.kernel(
            arg_body_prior_views,
            arg_degrees_view,
            arg_history_births_view,
            arg_history_control_view,
            arg_history_data_view,
            arg_history_free_view,
            arg_history_free_count_view,
            arg_history_ids_view,
            arg_history_keys_view,
            arg_history_corner_masks_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_history_rows_view,
            arg_history_seen_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_integration_integers_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_trial_pose_view,
            birth_jobs,
            first,
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_history_data, mode=[1]),
            cutlass.Int32(cute.size(arg_body_prior, mode=[2]))
            if arg_body_prior is not None
            else cutlass.Int32(0),
            cute.size(arg_history_keys, mode=[2]),
            atomics,
            free_counter,
        ).launch(
            grid=(birth_jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_prior_views: tuple[GMemRead[F32], ...],
        arg_degrees: GMemWrite[I32],
        arg_history_births: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_history_data: GMemReadWrite[F32],
        arg_history_free: GMemRead[I32],
        arg_history_free_count: GMemReadWrite[I32],
        arg_history_ids: GMemReadWrite[I32],
        arg_history_keys: GMemReadWrite[I32],
        arg_history_corner_masks: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_history_rows: GMemReadWrite[I32],
        arg_history_seen: GMemReadWrite[I32],
        arg_history_state: GMemReadWrite[F32],
        arg_history_weights: GMemReadWrite[F32],
        arg_inputs: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemReadWrite[I32],
        arg_integration_trial: GMemRead[F32],
        arg_trial_pose: GMemRead[F32],
        birth_jobs: Int32,
        first: Int32,
        geometry_capacity: Int32,
        data_extent: Int32,
        pose_extent: Int32,
        key_capacity: Int32,
        atomics: PublicationAtomics[PublishSpec],
        free_counter: FreeCounter[PublishSpec],
    ) -> None:
        arg_body_prior = (
            arg_body_prior_views[0]
            if cutlass.const_expr(len(arg_body_prior_views) > 0)
            else None
        )
        response_birth_rows(
            self.spec.analytic,
            self.spec.cloth_fb,
            arg_body_prior,
            arg_history_births,
            arg_history_control,
            arg_history_data,
            arg_history_free,
            free_counter,
            arg_history_ids,
            arg_history_keys,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_rows,
            arg_history_seen,
            arg_history_state,
            arg_history_weights,
            arg_integration_integers,
            arg_integration_scalars,
            arg_integration_settings,
            arg_integration_status,
            birth_jobs,
            first,
            atomics,
            geometry_capacity,
            data_extent,
            pose_extent,
            key_capacity,
        )


@aot_kernel("contact_contact_area_round_publish")
@variants(RoundPublishSpec(True))
class RoundPublishKernel(CuteKernel[RoundPublishSpec]):
    @classmethod
    def default_spec(cls) -> RoundPublishSpec:
        return RoundPublishSpec(True)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="round_publish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (
                        SymDim("arg_body_prior0"),
                        SymDim("arg_body_prior1"),
                        SymDim("arg_body_prior2"),
                    ),
                    4,
                    "read",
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
                    "arg_history_births",
                    "int32",
                    (SymDim("arg_history_births0"), SymDim("arg_history_births1")),
                    4,
                    "readwrite",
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
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_corner_masks",
                    "int32",
                    (
                        SymDim("arg_history_corner_masks0"),
                        SymDim("arg_history_corner_masks1"),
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
                    "arg_history_rows",
                    "int32",
                    (SymDim("arg_history_rows0"), SymDim("arg_history_rows1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_seen",
                    "int32",
                    (SymDim("arg_history_seen0"), SymDim("arg_history_seen1")),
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_inputs",
                    "float32",
                    (
                        SymDim("arg_inputs0"),
                        SymDim("arg_inputs1"),
                        SymDim("arg_inputs2"),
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
                    "arg_trial_pose",
                    "float32",
                    (
                        SymDim("arg_trial_pose0"),
                        SymDim("arg_trial_pose1"),
                        SymDim("arg_trial_pose2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_contact_sources",
                    "int32",
                    (
                        SymDim("arg_assembly_data_contact_sources0"),
                        SymDim("arg_assembly_data_contact_sources1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_order_rank",
                    "int32",
                    (
                        SymDim("arg_history_order_rank0"),
                        SymDim("arg_history_order_rank1"),
                    ),
                    4,
                    "readwrite",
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
                    "arg_history_free",
                    "int32",
                    (SymDim("arg_history_free0"), SymDim("arg_history_free1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_free_count",
                    "int32",
                    (SymDim("arg_history_free_count0"),),
                    4,
                    "readwrite",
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
        arg_body_prior: CuteTensorLike,
        arg_degrees: Addressable,
        arg_history_births: CuteTensorLike,
        arg_history_control: Addressable,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_keys: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_response_geometry: Addressable,
        arg_history_response_heads: Addressable,
        arg_history_rows: CuteTensorLike,
        arg_history_seen: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_trial: CuteTensorLike,
        arg_trial_pose: CuteTensorLike,
        arg_assembly_data_contact_sources: CuteTensorLike,
        arg_history_order_rank: CuteTensorLike,
        arg_history_previous: CuteTensorLike,
        arg_history_free: CuteTensorLike,
        arg_history_free_count: Addressable,
        first: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_prior_view: GMemRead[F32] = GMemRead(arg_body_prior, alignment_bytes=4)
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_history_births_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_births, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_keys_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_keys, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemRead[I32] = GMemRead(
            arg_history_corner_masks, alignment_bytes=4
        )
        arg_history_response_geometry_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_response_geometry, alignment_bytes=4
        )
        arg_history_response_heads_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_response_heads, alignment_bytes=4
        )
        arg_history_rows_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_seen_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_seen, alignment_bytes=4
        )
        arg_history_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_weights, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_trial_pose_view: GMemRead[F32] = GMemRead(arg_trial_pose, alignment_bytes=4)
        arg_assembly_data_contact_sources_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_contact_sources, alignment_bytes=4
        )
        arg_history_order_rank_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_order_rank, alignment_bytes=4
        )
        arg_history_previous_view: GMemRead[I32] = GMemRead(
            arg_history_previous, alignment_bytes=4
        )
        arg_history_free_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_free, alignment_bytes=4
        )
        arg_history_free_count_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_free_count, alignment_bytes=4
        )
        atomics = PublicationAtomics(
            self.spec,
            arg_degrees.iterator,
            arg_history_control.iterator,
            arg_integration_status.iterator,
            arg_history_response_heads.iterator,
            arg_history_response_geometry.iterator,
            cutlass.Int64(arg_degrees.stride[0]),
            cutlass.Int64(arg_history_control.stride[0]),
            cutlass.Int64(arg_integration_status.stride[0]),
            cutlass.Int64(arg_history_response_heads.stride[0]),
            cute.size(arg_history_response_heads, mode=[1]),
            cutlass.Int64(arg_history_response_geometry.stride[0]),
            cutlass.Int64(arg_history_response_geometry.stride[1]),
        )
        free_counter = FreeCounter(
            self.spec,
            arg_history_free_count.iterator,
            cutlass.Int64(arg_history_free_count.stride[0]),
        )
        retire_status = RetirementStatus(
            RetirementSpec(), arg_integration_status.iterator
        )
        retire_counter = RetirementCounter(
            RetirementSpec(), arg_history_free_count.iterator
        )
        retire_control = RetirementControl(
            RetirementSpec(), arg_history_control.iterator
        )
        self.kernel(
            arg_body_prior_view,
            arg_degrees_view,
            arg_history_births_view,
            arg_history_control_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_keys_view,
            arg_history_corner_masks_view,
            arg_history_response_geometry_view,
            arg_history_response_heads_view,
            arg_history_rows_view,
            arg_history_seen_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_integration_integers_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_trial_pose_view,
            arg_assembly_data_contact_sources_view,
            arg_history_order_rank_view,
            arg_history_previous_view,
            arg_history_free_view,
            arg_history_free_count_view,
            first,
            cute.size(arg_history_response_geometry, mode=[1]),
            cute.size(arg_history_rows, mode=[1]),
            cute.size(arg_history_data, mode=[1]),
            cute.size(arg_body_prior, mode=[2]),
            cute.size(arg_history_keys, mode=[2]),
            cute.size(arg_history_ids, mode=[2]),
            cute.size(arg_history_control, mode=[1]),
            atomics,
            free_counter,
            retire_status,
            retire_counter,
            retire_control,
        ).launch(
            grid=(cute.size(arg_integration_status, mode=[0]), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_prior: GMemRead[F32],
        arg_degrees: GMemWrite[I32],
        arg_history_births: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_history_data: GMemReadWrite[F32],
        arg_history_ids: GMemReadWrite[I32],
        arg_history_keys: GMemReadWrite[I32],
        arg_history_corner_masks: GMemRead[I32],
        arg_history_response_geometry: GMemReadWrite[F32],
        arg_history_response_heads: GMemReadWrite[I32],
        arg_history_rows: GMemReadWrite[I32],
        arg_history_seen: GMemReadWrite[I32],
        arg_history_state: GMemReadWrite[F32],
        arg_history_weights: GMemReadWrite[F32],
        arg_inputs: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemReadWrite[I32],
        arg_integration_trial: GMemRead[F32],
        arg_trial_pose: GMemRead[F32],
        arg_assembly_data_contact_sources: GMemWrite[I32],
        arg_history_order_rank: GMemReadWrite[I32],
        arg_history_previous: GMemRead[I32],
        arg_history_free: GMemReadWrite[I32],
        arg_history_free_count: GMemReadWrite[I32],
        first: Int32,
        geometry_capacity: Int32,
        row_capacity: Int32,
        data_extent: Int32,
        pose_extent: Int32,
        key_capacity: Int32,
        id_capacity: Int32,
        control_width: Int32,
        atomics: PublicationAtomics[RoundPublishSpec],
        free_counter: FreeCounter[RoundPublishSpec],
        retire_status: RetirementStatus,
        retire_counter: RetirementCounter,
        retire_control: RetirementControl,
    ) -> None:
        publish_fused_rows(
            self.spec.analytic,
            False,
            arg_body_prior,
            arg_history_births,
            arg_history_control,
            arg_history_data,
            arg_history_ids,
            arg_history_keys,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_rows,
            arg_history_seen,
            arg_history_state,
            arg_history_weights,
            arg_integration_integers,
            arg_integration_scalars,
            arg_integration_settings,
            arg_integration_status,
            cutlass.Int32(1),
            first,
            atomics,
            geometry_capacity,
            row_capacity,
            data_extent,
            pose_extent,
        )
        cute.arch.sync_threads()
        free_borrow = BorrowedFree(self.spec, arg_history_free)
        free_write: GMemWrite[I32] = GMemWrite(free_borrow, alignment_bytes=4)
        free_read: GMemRead[I32] = GMemRead(free_borrow, alignment_bytes=4)
        retired_status: GMemWrite[I32] = GMemWrite(retire_status, alignment_bytes=4)
        retired_count: GMemRead[I32] = GMemRead(retire_counter, alignment_bytes=4)
        retire_rows_typed(
            arg_assembly_data_contact_sources,
            arg_history_control,
            arg_history_order_rank,
            arg_history_previous,
            arg_history_seen,
            free_write,
            retired_status,
            retired_count,
            retire_control,
            control_width,
            id_capacity,
        )
        cute.arch.sync_threads()
        response_birth_rows(
            self.spec.analytic,
            False,
            arg_body_prior,
            arg_history_births,
            arg_history_control,
            arg_history_data,
            free_read,
            free_counter,
            arg_history_ids,
            arg_history_keys,
            arg_history_response_geometry,
            arg_history_response_heads,
            arg_history_rows,
            arg_history_seen,
            arg_history_state,
            arg_history_weights,
            arg_integration_integers,
            arg_integration_scalars,
            arg_integration_settings,
            arg_integration_status,
            cutlass.Int32(1),
            first,
            atomics,
            geometry_capacity,
            data_extent,
            pose_extent,
            key_capacity,
        )
