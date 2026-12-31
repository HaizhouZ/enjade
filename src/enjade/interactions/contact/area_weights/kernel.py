"""Weight live contacts by incident surface area."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.interactions.contact.area_weights.components import AreaGeometry
from enjade.interactions.contact.area_weights.spec import AreaSpec


@aot_kernel("contact_contact_area_contact_area")
class AreaKernel(CuteKernel[AreaSpec]):
    @classmethod
    def default_spec(cls) -> AreaSpec:
        return AreaSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact_area",
            tensors=(
                SymbolicTensorSpec(
                    "arg_area_weight",
                    "float32",
                    (SymDim("arg_area_weight0"), SymDim("arg_area_weight1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_contact_ends",
                    "int32",
                    (
                        SymDim("arg_assembly_data_contact_ends0"),
                        SymDim("arg_assembly_data_contact_ends1"),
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
                    "arg_history_rows",
                    "int32",
                    (SymDim("arg_history_rows0"), SymDim("arg_history_rows1")),
                    4,
                    "read",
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
                    "arg_integration_anchor",
                    "float32",
                    (
                        SymDim("arg_integration_anchor0"),
                        SymDim("arg_integration_anchor1"),
                        SymDim("arg_integration_anchor2"),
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
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "read",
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, area_jobs: int, worlds: int = 1) -> LaunchConfig:
        assert area_jobs > 0 and worlds > 0
        return LaunchConfig(grid=(area_jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_area_weight: CuteTensorLike,
        arg_assembly_data_contact_ends: CuteTensorLike,
        arg_assembly_data_contact_sources: Addressable,
        arg_history_ids: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_rows: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_integration_anchor: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_integration_trial: CuteTensorLike,
        area_jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_area_weight_view: GMemWrite[F32] = GMemWrite(
            arg_area_weight, alignment_bytes=4
        )
        arg_assembly_data_contact_ends_view: GMemRead[I32] = GMemRead(
            arg_assembly_data_contact_ends, alignment_bytes=4
        )
        arg_assembly_data_contact_sources_view: GMemRead[I32] = GMemRead(
            arg_assembly_data_contact_sources, alignment_bytes=4
        )
        arg_history_ids_view: GMemRead[I32] = GMemRead(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemRead[I32] = GMemRead(
            arg_history_corner_masks, alignment_bytes=4
        )
        arg_history_rows_view: GMemRead[I32] = GMemRead(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_state_view: GMemRead[F32] = GMemRead(
            arg_history_state, alignment_bytes=4
        )
        arg_history_weights_view: GMemRead[F32] = GMemRead(
            arg_history_weights, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_anchor_view: GMemRead[F32] = GMemRead(
            arg_integration_anchor, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        self.kernel(
            arg_area_weight_view,
            arg_assembly_data_contact_ends_view,
            arg_assembly_data_contact_sources_view,
            arg_history_ids_view,
            arg_history_corner_masks_view,
            arg_history_rows_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_integration_anchor_view,
            arg_integration_integers_view,
            arg_integration_scalars_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            area_jobs,
            cute.size(arg_history_rows, mode=[1]),
            cute.size(arg_integration_trial, mode=[1]),
        ).launch(
            grid=(area_jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_area_weight: GMemWrite[F32],
        arg_assembly_data_contact_ends: GMemRead[I32],
        arg_assembly_data_contact_sources: GMemRead[I32],
        arg_history_ids: GMemRead[I32],
        arg_history_corner_masks: GMemRead[I32],
        arg_history_rows: GMemRead[I32],
        arg_history_state: GMemRead[F32],
        arg_history_weights: GMemRead[F32],
        arg_inputs: GMemRead[F32],
        arg_integration_anchor: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_status: GMemRead[I32],
        arg_integration_trial: GMemRead[F32],
        area_jobs: Int32,
        arg_history_rows_extent1: Int32,
        arg_integration_trial_extent1: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        geometry = AreaGeometry(
            self.spec,
            arg_history_ids,
            arg_history_weights,
            arg_history_state,
            arg_integration_integers,
        )
        capacity = arg_history_rows_extent1
        soft = (
            arg_integration_integers.load((0, Field.soft_vertex_count))
            if arg_integration_integers.load((0, Field.body_count)) > 0
            else arg_integration_trial_extent1
        )
        count = min(arg_integration_status.load((w, 1)), capacity)
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0], count, area_jobs * 128
        ):
            slot = arg_history_rows.load((w, row))
            pos, neg = (cutlass.Int32(0), cutlass.Int32(0))
            for c in cutlass.range_constexpr(4):
                v = arg_history_ids.load((w, c, slot))
                if v >= 0 and v < soft:
                    if arg_history_weights.load((w, c, slot)) > 0:
                        pos = 1
                    if arg_history_weights.load((w, c, slot)) < 0:
                        neg = 1
            total = cutlass.Float32(0)
            if pos + neg == 0:
                total = 1.0
            else:
                for c in cutlass.range(4):
                    v, weight = (
                        arg_history_ids.load((w, c, slot)),
                        arg_history_weights.load((w, c, slot)),
                    )
                    if v >= 0 and v < soft and (abs(weight) > 0):
                        start = arg_integration_integers.load(
                            (
                                w,
                                arg_integration_integers.load((0, Field.tri_offsets))
                                + v,
                            )
                        )
                        face = (
                            arg_integration_integers.load(
                                (
                                    w,
                                    arg_integration_integers.load((0, Field.tri_inc))
                                    + start,
                                )
                            )
                            // 3
                        )
                        base = (
                            arg_integration_integers.load((0, Field.tri_indices))
                            + 3 * face
                        )
                        a, b, d = (
                            arg_integration_integers.load((w, base)),
                            arg_integration_integers.load((w, base + 1)),
                            arg_integration_integers.load((w, base + 2)),
                        )
                        ab, ad, normal = local_arrays(3)
                        for k in cutlass.range_constexpr(3):
                            ab[k] = arg_integration_anchor.load(
                                (w, b, k)
                            ) - arg_integration_anchor.load((w, a, k))
                            ad[k] = arg_integration_anchor.load(
                                (w, d, k)
                            ) - arg_integration_anchor.load((w, a, k))
                        cross(ab, ad, normal)
                        side = geometry.side(normal, w, slot, weight)
                        group = geometry.opponent(w, slot, c)
                        denominator = cutlass.Float32(0)
                        begin = arg_integration_integers.load(
                            (
                                w,
                                arg_integration_integers.load(
                                    (0, Field.contact_offsets)
                                )
                                + v,
                            )
                        )
                        for p in cutlass.range(
                            begin, arg_assembly_data_contact_ends.load((w, v))
                        ):
                            other, oc = (
                                arg_assembly_data_contact_sources.load(
                                    (0, w * 8 * arg_history_rows_extent1 + p)
                                )
                                // 4,
                                arg_assembly_data_contact_sources.load(
                                    (0, w * 8 * arg_history_rows_extent1 + p)
                                )
                                % 4,
                            )
                            ow = arg_history_weights.load((w, oc, other))
                            if ow != 0 and geometry.side(normal, w, other, ow) == side:
                                group_active = geometry.opponent(w, other, oc) == group
                                if group_active:
                                    denominator += abs(ow)
                        area = arg_integration_scalars.load(
                            (
                                w,
                                arg_integration_integers.load((0, Field.contact_area))
                                + v,
                            )
                        )
                        total += (
                            area
                            * abs(weight)
                            / max(denominator, 1e-30)
                            * (0.5 if pos != 0 and neg != 0 else 1.0)
                        )
            arg_area_weight.store(total, (w, slot))
