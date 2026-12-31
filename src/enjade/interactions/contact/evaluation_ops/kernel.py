"""Evaluate mesh and plane contact responses and compliance."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import mesh_witness, plane_witness
from enjade.core.geometry.response.common import mesh_soft_contact_width
from enjade.interactions.contact.evaluation_ops.common import (
    axis_compliance,
    contact_stencil,
    evaluate_response_values,
    mesh_axes,
    publish_contact_inputs,
    tangent_compliance,
)
from enjade.interactions.contact.evaluation_ops.components import DiagnosticFlags
from enjade.interactions.contact.evaluation_ops.spec import EvaluationSpec


@aot_kernel("contact_contact_area_evaluate_planes")
@variants(
    EvaluationSpec(0, False),
    EvaluationSpec(6, False),
    EvaluationSpec(6, True),
    EvaluationSpec(12, False),
    EvaluationSpec(12, True),
)
class PlanesKernel(CuteKernel[EvaluationSpec]):
    @classmethod
    def default_spec(cls) -> EvaluationSpec:
        return EvaluationSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="evaluate_planes",
            tensors=(
                SymbolicTensorSpec(
                    "arg_assembly_data_bulk_diagonal",
                    "float32",
                    (
                        SymDim("arg_assembly_data_bulk_diagonal0"),
                        SymDim("arg_assembly_data_bulk_diagonal1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_diagnostic",
                    "int32",
                    (
                        SymDim("arg_assembly_data_diagnostic0"),
                        SymDim("arg_assembly_data_diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_basis",
                    "float32",
                    (
                        SymDim("arg_body_basis0"),
                        SymDim("arg_body_basis1"),
                        SymDim("arg_body_basis2"),
                        SymDim("arg_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_points",
                    "float32",
                    (
                        SymDim("arg_body_points0"),
                        SymDim("arg_body_points1"),
                        SymDim("arg_body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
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
                    "arg_plane_data_active",
                    "int32",
                    (
                        SymDim("arg_plane_data_active0"),
                        SymDim("arg_plane_data_active1"),
                        SymDim("arg_plane_data_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_data_compliance0"),
                        SymDim("arg_plane_data_compliance1"),
                        SymDim("arg_plane_data_compliance2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_state",
                    "float32",
                    (
                        SymDim("arg_plane_data_state0"),
                        SymDim("arg_plane_data_state1"),
                        SymDim("arg_plane_data_state2"),
                        SymDim("arg_plane_data_state3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_table",
                    "float32",
                    (
                        SymDim("arg_plane_data_table0"),
                        SymDim("arg_plane_data_table1"),
                        SymDim("arg_plane_data_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_data_tangent_compliance0"),
                        SymDim("arg_plane_data_tangent_compliance1"),
                        SymDim("arg_plane_data_tangent_compliance2"),
                        SymDim("arg_plane_data_tangent_compliance3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_vertices",
                    "int32",
                    (SymDim("arg_plane_vertices0"),),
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
        arg_assembly_data_bulk_diagonal: CuteTensorLike,
        arg_assembly_data_diagnostic: Addressable,
        arg_body_basis: CuteTensorLike | None,
        arg_body_points: CuteTensorLike | None,
        arg_body_trial: CuteTensorLike | None,
        arg_integration_integers: CuteTensorLike,
        arg_integration_trial: CuteTensorLike,
        arg_plane_data_active: CuteTensorLike,
        arg_plane_data_compliance: CuteTensorLike,
        arg_plane_data_state: CuteTensorLike,
        arg_plane_data_table: CuteTensorLike,
        arg_plane_data_tangent_compliance: CuteTensorLike,
        arg_plane_vertices: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        arg_assembly_data_bulk_diagonal_view: GMemRead[F32] = GMemRead(
            arg_assembly_data_bulk_diagonal, alignment_bytes=4
        )
        arg_assembly_data_diagnostic_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_diagnostic, alignment_bytes=4
        )
        arg_body_basis_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_basis is None
            else (GMemRead(arg_body_basis, alignment_bytes=4),)
        )
        arg_body_points_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_points is None
            else (GMemRead(arg_body_points, alignment_bytes=4),)
        )
        arg_body_trial_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_trial is None
            else (GMemRead(arg_body_trial, alignment_bytes=4),)
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_plane_data_active_view: GMemRead[I32] = GMemRead(
            arg_plane_data_active, alignment_bytes=4
        )
        arg_plane_data_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_plane_data_compliance, alignment_bytes=4
        )
        arg_plane_data_state_view: GMemRead[F32] = GMemRead(
            arg_plane_data_state, alignment_bytes=4
        )
        arg_plane_data_table_view: GMemRead[F32] = GMemRead(
            arg_plane_data_table, alignment_bytes=4
        )
        arg_plane_data_tangent_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_plane_data_tangent_compliance, alignment_bytes=4
        )
        arg_plane_vertices_view: GMemRead[I32] = GMemRead(
            arg_plane_vertices, alignment_bytes=4
        )
        worlds = cute.size(arg_integration_trial, mode=[0])
        n = cute.size(arg_integration_trial, mode=[1])
        count = cute.size(arg_plane_vertices, mode=[0])
        diagnostic = DiagnosticFlags(
            self.spec,
            arg_assembly_data_diagnostic.iterator,
            cutlass.Int64(arg_assembly_data_diagnostic.stride[0]),
        )
        self.kernel(
            arg_assembly_data_bulk_diagonal_view,
            arg_assembly_data_diagnostic_view,
            arg_body_basis_views,
            arg_body_points_views,
            arg_body_trial_views,
            arg_integration_integers_view,
            arg_integration_trial_view,
            arg_plane_data_active_view,
            arg_plane_data_compliance_view,
            arg_plane_data_state_view,
            arg_plane_data_table_view,
            arg_plane_data_tangent_compliance_view,
            arg_plane_vertices_view,
            cute.size(arg_plane_vertices, mode=[0]),
            cute.size(arg_integration_trial, mode=[1]),
            cute.size(arg_plane_data_table, mode=[1]),
            cutlass.Int32(cute.size(arg_body_trial, mode=[2]))
            if arg_body_trial is not None
            else cutlass.Int32(0),
            diagnostic,
        ).launch(
            grid=(cute.ceil_div(count if count else n, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_assembly_data_bulk_diagonal: GMemRead[F32],
        arg_assembly_data_diagnostic: GMemWrite[I32],
        arg_body_basis_views: tuple[GMemRead[F32], ...],
        arg_body_points_views: tuple[GMemRead[F32], ...],
        arg_body_trial_views: tuple[GMemRead[F32], ...],
        arg_integration_integers: GMemRead[I32],
        arg_integration_trial: GMemRead[F32],
        arg_plane_data_active: GMemRead[I32],
        arg_plane_data_compliance: GMemWrite[F32],
        arg_plane_data_state: GMemRead[F32],
        arg_plane_data_table: GMemRead[F32],
        arg_plane_data_tangent_compliance: GMemWrite[F32],
        arg_plane_vertices: GMemRead[I32],
        arg_plane_vertices_extent0: Int32,
        arg_integration_trial_extent1: Int32,
        arg_plane_data_table_extent1: Int32,
        arg_body_trial_extent2: Int32,
        diagnostic: DiagnosticFlags,
    ) -> None:
        arg_body_basis = (
            arg_body_basis_views[0]
            if cutlass.const_expr(len(arg_body_basis_views) > 0)
            else None
        )
        arg_body_points = (
            arg_body_points_views[0]
            if cutlass.const_expr(len(arg_body_points_views) > 0)
            else None
        )
        arg_body_trial = (
            arg_body_trial_views[0]
            if cutlass.const_expr(len(arg_body_trial_views) > 0)
            else None
        )
        arg_mpm_mapped = None
        arg_mpm_weights = None
        arg_mpm_layout = None
        grid_count = cutlass.Int32(0)
        surface_count = cutlass.Int32(0)
        if cutlass.const_expr(self.spec.dofs != 0):
            assert arg_body_trial is not None
        if cutlass.const_expr(self.spec.dofs == 12):
            assert arg_body_points is not None and arg_body_basis is not None
        block = cute.arch.block_idx()[0]
        world = cute.arch.block_idx()[1]
        v = block * 128 + cute.arch.thread_idx()[0]
        count = arg_plane_vertices_extent0
        if v < (count if count else arg_integration_trial_extent1):
            if count:
                v = arg_plane_vertices.load(v)
            soft = (
                cutlass.Int32(
                    arg_integration_integers.load((world, Field.soft_vertex_count))
                )
                if self.spec.dofs
                else arg_integration_trial_extent1
            )
            for p in cutlass.range(arg_plane_data_table_extent1):
                arg_plane_data_compliance.store(0.0, (p, v, world))
                for j in cutlass.range_constexpr(2):
                    arg_plane_data_tangent_compliance.store(0.0, (p, v, j, world))
                if arg_plane_data_active.load((p, v, world)) != 0:
                    ids, weights, points, material = contact_stencil()
                    (normal,) = local_arrays(1)
                    point, local = (
                        leading_slice(points, 0),
                        leading_slice(material, 0),
                    )
                    for c in cutlass.range_constexpr(4):
                        ids[c] = v if c == 0 else -1
                        weights[c] = cutlass.Float32(c == 0)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = arg_plane_data_table.load((world, p, k))
                    plane_witness(
                        world,
                        v,
                        soft,
                        self.spec.dofs,
                        self.spec.analytic,
                        arg_integration_trial,
                        arg_body_points,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_plane_data_state,
                        p,
                        point,
                        local,
                        pose_extent=arg_body_trial_extent2,
                    )
                    compliance = axis_compliance(
                        world,
                        ids,
                        weights,
                        normal,
                        points,
                        material,
                        self.spec.dofs,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_integration_trial,
                        arg_mpm_mapped,
                        arg_mpm_weights,
                        arg_mpm_layout,
                        grid_count,
                        surface_count,
                        arg_integration_trial_extent1,
                    )
                    if cute.math.isfinite(compliance) and compliance >= 0:
                        arg_plane_data_compliance.store(compliance, (p, v, world))
                        (tangent,) = local_arrays(1, (2,))
                        tangent_compliance(
                            world,
                            ids,
                            weights,
                            normal,
                            points,
                            material,
                            self.spec.dofs,
                            arg_assembly_data_bulk_diagonal,
                            arg_body_basis,
                            arg_body_trial,
                            arg_integration_integers,
                            arg_integration_trial,
                            arg_mpm_mapped,
                            arg_mpm_weights,
                            arg_mpm_layout,
                            grid_count,
                            surface_count,
                            arg_integration_trial_extent1,
                            cutlass.Float32(1),
                            diagnostic,
                            tangent,
                        )
                        for j in cutlass.range_constexpr(2):
                            arg_plane_data_tangent_compliance.store(
                                tangent[j], (p, v, j, world)
                            )
                    else:
                        diagnostic.invalid(world)


@aot_kernel("contact_contact_area_evaluate_mesh")
@variants(
    EvaluationSpec(0, False),
    EvaluationSpec(6, False),
    EvaluationSpec(6, True),
    EvaluationSpec(12, False),
    EvaluationSpec(12, True),
)
class MeshKernel(CuteKernel[EvaluationSpec]):
    @classmethod
    def default_spec(cls) -> EvaluationSpec:
        return EvaluationSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="evaluate_mesh",
            tensors=(
                SymbolicTensorSpec(
                    "arg_area_weight",
                    "float32",
                    (SymDim("arg_area_weight0"), SymDim("arg_area_weight1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_bulk_diagonal",
                    "float32",
                    (
                        SymDim("arg_assembly_data_bulk_diagonal0"),
                        SymDim("arg_assembly_data_bulk_diagonal1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_diagnostic",
                    "int32",
                    (
                        SymDim("arg_assembly_data_diagnostic0"),
                        SymDim("arg_assembly_data_diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_basis",
                    "float32",
                    (
                        SymDim("arg_body_basis0"),
                        SymDim("arg_body_basis1"),
                        SymDim("arg_body_basis2"),
                        SymDim("arg_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_points",
                    "float32",
                    (
                        SymDim("arg_body_points0"),
                        SymDim("arg_body_points1"),
                        SymDim("arg_body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "arg_compliance",
                    "float32",
                    (SymDim("arg_compliance0"), SymDim("arg_compliance1")),
                    4,
                    "write",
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
                    "arg_history_corner_masks",
                    "int32",
                    (
                        SymDim("arg_history_corner_masks0"),
                        SymDim("arg_history_corner_masks1"),
                    ),
                    4,
                    "write",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_predictor",
                    "float32",
                    (
                        SymDim("arg_predictor0"),
                        SymDim("arg_predictor1"),
                        SymDim("arg_predictor2"),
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
                SymbolicTensorSpec(
                    "arg_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_tangent_compliance0"),
                        SymDim("arg_tangent_compliance1"),
                        SymDim("arg_tangent_compliance2"),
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
        arg_area_weight: CuteTensorLike,
        arg_assembly_data_bulk_diagonal: CuteTensorLike,
        arg_assembly_data_diagnostic: Addressable,
        arg_body_basis: CuteTensorLike | None,
        arg_body_points: CuteTensorLike | None,
        arg_body_trial: CuteTensorLike | None,
        arg_compliance: CuteTensorLike,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_rows: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_predictor: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_integration_trial: CuteTensorLike,
        arg_tangent_compliance: CuteTensorLike,
        jobs_limit: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_area_weight_view: GMemRead[F32] = GMemRead(
            arg_area_weight, alignment_bytes=4
        )
        arg_assembly_data_bulk_diagonal_view: GMemRead[F32] = GMemRead(
            arg_assembly_data_bulk_diagonal, alignment_bytes=4
        )
        arg_assembly_data_diagnostic_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_diagnostic, alignment_bytes=4
        )
        arg_body_basis_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_basis is None
            else (GMemRead(arg_body_basis, alignment_bytes=4),)
        )
        arg_body_points_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_points is None
            else (GMemRead(arg_body_points, alignment_bytes=4),)
        )
        arg_body_trial_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_trial is None
            else (GMemRead(arg_body_trial, alignment_bytes=4),)
        )
        arg_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_compliance, alignment_bytes=4
        )
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemRead[I32] = GMemRead(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemWrite[I32] = GMemWrite(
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
        arg_inputs_view: GMemWrite[F32] = GMemWrite(arg_inputs, alignment_bytes=4)
        arg_predictor_view: GMemRead[F32] = GMemRead(arg_predictor, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_tangent_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_tangent_compliance, alignment_bytes=4
        )
        diagnostic = DiagnosticFlags(
            self.spec,
            arg_assembly_data_diagnostic.iterator,
            cutlass.Int64(arg_assembly_data_diagnostic.stride[0]),
        )
        self.kernel(
            arg_area_weight_view,
            arg_assembly_data_bulk_diagonal_view,
            arg_assembly_data_diagnostic_view,
            arg_body_basis_views,
            arg_body_points_views,
            arg_body_trial_views,
            arg_compliance_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_corner_masks_view,
            arg_history_rows_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_predictor_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_tangent_compliance_view,
            jobs_limit,
            cute.size(arg_integration_trial, mode=[1]),
            cute.size(arg_history_rows, mode=[1]),
            cute.size(arg_predictor, mode=[1]),
            cutlass.Int32(cute.size(arg_body_trial, mode=[2]))
            if arg_body_trial is not None
            else cutlass.Int32(0),
            diagnostic,
        ).launch(
            grid=(
                min(
                    cute.ceil_div(cute.size(arg_history_rows, mode=[1]), 128),
                    jobs_limit,
                ),
                cute.size(arg_history_rows, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_area_weight: GMemRead[F32],
        arg_assembly_data_bulk_diagonal: GMemRead[F32],
        arg_assembly_data_diagnostic: GMemWrite[I32],
        arg_body_basis_views: tuple[GMemRead[F32], ...],
        arg_body_points_views: tuple[GMemRead[F32], ...],
        arg_body_trial_views: tuple[GMemRead[F32], ...],
        arg_compliance: GMemWrite[F32],
        arg_history_data: GMemRead[F32],
        arg_history_ids: GMemRead[I32],
        arg_history_corner_masks: GMemWrite[I32],
        arg_history_rows: GMemRead[I32],
        arg_history_state: GMemRead[F32],
        arg_history_weights: GMemRead[F32],
        arg_inputs: GMemWrite[F32],
        arg_predictor: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_status: GMemRead[I32],
        arg_integration_trial: GMemRead[F32],
        arg_tangent_compliance: GMemWrite[F32],
        jobs_limit: Int32,
        arg_integration_trial_extent1: Int32,
        arg_history_rows_extent1: Int32,
        arg_predictor_extent1: Int32,
        arg_body_trial_extent2: Int32,
        diagnostic: DiagnosticFlags,
    ) -> None:
        arg_body_basis = (
            arg_body_basis_views[0]
            if cutlass.const_expr(len(arg_body_basis_views) > 0)
            else None
        )
        arg_body_points = (
            arg_body_points_views[0]
            if cutlass.const_expr(len(arg_body_points_views) > 0)
            else None
        )
        arg_body_trial = (
            arg_body_trial_views[0]
            if cutlass.const_expr(len(arg_body_trial_views) > 0)
            else None
        )
        arg_mpm_mapped = None
        arg_mpm_weights = None
        arg_mpm_layout = None
        grid_count = cutlass.Int32(0)
        surface_count = cutlass.Int32(0)
        if cutlass.const_expr(self.spec.dofs != 0):
            assert arg_body_trial is not None
        if cutlass.const_expr(self.spec.dofs == 12):
            assert arg_body_points is not None and arg_body_basis is not None
        block, world = cute.arch.block_idx()[:2]
        soft = (
            cutlass.Int32(
                arg_integration_integers.load((world, Field.soft_vertex_count))
            )
            if self.spec.dofs
            else arg_integration_trial_extent1
        )
        count = min(arg_integration_status.load((world, 1)), arg_history_rows_extent1)
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            count,
            cute.arch.grid_dim()[0] * 128,
        ):
            slot = cutlass.Int32(arg_history_rows.load((world, row)))
            if slot >= 0:
                ids, weights, points, material = contact_stencil()
                (data,) = local_arrays(1, (16,), cutlass.Float32)
                (state,) = local_arrays(1, (4,), cutlass.Float32)
                x, normal = local_arrays(2)
                (response,) = local_arrays(1, (9,), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    x[k] = 0.0
                    normal[k] = cutlass.Float32(
                        arg_history_state.load((world, slot, 4 + k))
                    )
                for c in cutlass.range_constexpr(4):
                    ids[c] = cutlass.Int32(arg_history_ids.load((world, c, slot)))
                    weights[c] = cutlass.Float32(
                        arg_history_weights.load((world, c, slot))
                    )
                    point, local = (
                        leading_slice(points, c),
                        leading_slice(material, c),
                    )
                    if ids[c] >= 0:
                        mesh_witness(
                            world,
                            ids[c],
                            soft,
                            self.spec.dofs,
                            self.spec.analytic,
                            arg_integration_trial,
                            arg_body_points,
                            arg_body_trial,
                            arg_history_data,
                            slot,
                            c,
                            point,
                            local,
                            pose_extent=arg_body_trial_extent2,
                        )
                        for k in cutlass.range_constexpr(3):
                            x[k] += weights[c] * point[k]
                for k in cutlass.range_constexpr(16):
                    data[k] = cutlass.Float32(arg_history_data.load((world, k, slot)))
                for k in cutlass.range_constexpr(3):
                    data[3 + k] = normal[k]
                for k in cutlass.range_constexpr(4):
                    state[k] = cutlass.Float32(arg_history_state.load((world, slot, k)))
                area = cutlass.Float32(1.0)
                if (
                    cutlass.Int32(
                        arg_integration_integers.load(
                            (world, Field.contact_area_enabled)
                        )
                    )
                    != 0
                ):
                    area = cutlass.Float32(arg_area_weight.load((world, slot)))
                (axes,) = local_arrays(1, (3,))
                if cutlass.const_expr(self.spec.dofs == 12):
                    assert arg_body_basis is not None
                    mesh_axes(
                        world,
                        ids,
                        weights,
                        normal,
                        material,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_integration_integers,
                        soft,
                        axes,
                    )
                    compliance = axes[0]
                else:
                    compliance = axis_compliance(
                        world,
                        ids,
                        weights,
                        normal,
                        points,
                        material,
                        self.spec.dofs,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_integration_trial,
                        arg_mpm_mapped,
                        arg_mpm_weights,
                        arg_mpm_layout,
                        grid_count,
                        surface_count,
                        arg_integration_trial_extent1,
                    )
                arg_compliance.store(area * compliance, (world, slot))
                response.fill(0.0)
                if compliance > 0 and area > 0 and cute.math.isfinite(compliance):
                    (st,) = local_arrays(1, (2,))
                    if cutlass.const_expr(self.spec.dofs == 12):
                        for j in cutlass.range_constexpr(2):
                            st[j] = area * axes[j + 1]
                            if not cute.math.isfinite(st[j]) or st[j] < 0:
                                diagnostic.invalid(world)
                    else:
                        tangent_compliance(
                            world,
                            ids,
                            weights,
                            normal,
                            points,
                            material,
                            self.spec.dofs,
                            arg_assembly_data_bulk_diagonal,
                            arg_body_basis,
                            arg_body_trial,
                            arg_integration_integers,
                            arg_integration_trial,
                            arg_mpm_mapped,
                            arg_mpm_weights,
                            arg_mpm_layout,
                            grid_count,
                            surface_count,
                            arg_integration_trial_extent1,
                            area,
                            diagnostic,
                            st,
                        )
                    for j in cutlass.range_constexpr(2):
                        arg_tangent_compliance.store(st[j], (world, slot, j))
                    (raw,) = local_arrays(1, (4,))
                    raw.fill(0.0)
                    if arg_predictor_extent1 == 8:
                        arg_predictor_active = arg_predictor.load((world, 7, slot)) > 0
                        if arg_predictor_active:
                            raw[3] = 1.0
                            for k in cutlass.range_constexpr(4):
                                old = cutlass.Float32(
                                    arg_predictor.load((world, 3 + k, slot))
                                ).bitcast(cutlass.Int32)
                                if ids[k] != old or ids[k] >= soft:
                                    raw[3] = 0.0
                            for k in cutlass.range_constexpr(3):
                                raw[k] = arg_predictor.load((world, k, slot))
                    evaluate_response_values(
                        x,
                        data,
                        state,
                        cutlass.Float32(arg_history_state.load((world, slot, 7))),
                        response,
                        cutlass.Int32(
                            arg_integration_integers.load(
                                (world, Field.contact_normal_form)
                            )
                        ),
                        area * compliance,
                        st,
                        mesh_soft_contact_width(
                            arg_integration_integers, world, ids, weights
                        ),
                        raw,
                    )
                    response.store(response.load() * area)
                elif not cute.math.isfinite(compliance) or compliance < 0:
                    diagnostic.invalid(world)
                publish_contact_inputs(
                    response,
                    world,
                    slot,
                    soft,
                    arg_history_ids,
                    arg_history_corner_masks,
                    arg_history_weights,
                    arg_inputs,
                )


@aot_kernel("contact_mpm_response_evaluate_planes")
@variants(
    EvaluationSpec(0, False),
    EvaluationSpec(6, False),
    EvaluationSpec(6, True),
    EvaluationSpec(12, False),
    EvaluationSpec(12, True),
)
class MpmPlanesKernel(CuteKernel[EvaluationSpec]):
    @classmethod
    def default_spec(cls) -> EvaluationSpec:
        return EvaluationSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="evaluate_mpm_planes",
            tensors=(
                SymbolicTensorSpec(
                    "arg_mpm_mapped",
                    "int32",
                    (SymDim("arg_mpm_mapped0"), SymDim("arg_mpm_mapped1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_weights",
                    "float32",
                    (SymDim("arg_mpm_weights0"), SymDim("arg_mpm_weights1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_grid_ids",
                    "int32",
                    (SymDim("arg_mpm_grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_layout",
                    "int32",
                    (SymDim("arg_mpm_layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_bulk_diagonal",
                    "float32",
                    (
                        SymDim("arg_assembly_data_bulk_diagonal0"),
                        SymDim("arg_assembly_data_bulk_diagonal1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_diagnostic",
                    "int32",
                    (
                        SymDim("arg_assembly_data_diagnostic0"),
                        SymDim("arg_assembly_data_diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_basis",
                    "float32",
                    (
                        SymDim("arg_body_basis0"),
                        SymDim("arg_body_basis1"),
                        SymDim("arg_body_basis2"),
                        SymDim("arg_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_points",
                    "float32",
                    (
                        SymDim("arg_body_points0"),
                        SymDim("arg_body_points1"),
                        SymDim("arg_body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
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
                    "arg_plane_data_active",
                    "int32",
                    (
                        SymDim("arg_plane_data_active0"),
                        SymDim("arg_plane_data_active1"),
                        SymDim("arg_plane_data_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_data_compliance0"),
                        SymDim("arg_plane_data_compliance1"),
                        SymDim("arg_plane_data_compliance2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_state",
                    "float32",
                    (
                        SymDim("arg_plane_data_state0"),
                        SymDim("arg_plane_data_state1"),
                        SymDim("arg_plane_data_state2"),
                        SymDim("arg_plane_data_state3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_table",
                    "float32",
                    (
                        SymDim("arg_plane_data_table0"),
                        SymDim("arg_plane_data_table1"),
                        SymDim("arg_plane_data_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_data_tangent_compliance0"),
                        SymDim("arg_plane_data_tangent_compliance1"),
                        SymDim("arg_plane_data_tangent_compliance2"),
                        SymDim("arg_plane_data_tangent_compliance3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_vertices",
                    "int32",
                    (SymDim("arg_plane_vertices0"),),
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
        arg_mpm_mapped: CuteTensorLike,
        arg_mpm_weights: CuteTensorLike,
        arg_mpm_grid_ids: CuteTensorLike,
        arg_mpm_layout: CuteTensorLike,
        arg_assembly_data_bulk_diagonal: CuteTensorLike,
        arg_assembly_data_diagnostic: Addressable,
        arg_body_basis: CuteTensorLike | None,
        arg_body_points: CuteTensorLike | None,
        arg_body_trial: CuteTensorLike | None,
        arg_integration_integers: CuteTensorLike,
        arg_integration_trial: CuteTensorLike,
        arg_plane_data_active: CuteTensorLike,
        arg_plane_data_compliance: CuteTensorLike,
        arg_plane_data_state: CuteTensorLike,
        arg_plane_data_table: CuteTensorLike,
        arg_plane_data_tangent_compliance: CuteTensorLike,
        arg_plane_vertices: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        arg_mpm_mapped_view: GMemRead[I32] = GMemRead(arg_mpm_mapped, alignment_bytes=4)
        arg_mpm_weights_view: GMemRead[F32] = GMemRead(
            arg_mpm_weights, alignment_bytes=4
        )
        arg_mpm_grid_ids_view: GMemRead[I32] = GMemRead(
            arg_mpm_grid_ids, alignment_bytes=4
        )
        arg_mpm_layout_view: GMemRead[I32] = GMemRead(arg_mpm_layout, alignment_bytes=4)
        arg_assembly_data_bulk_diagonal_view: GMemRead[F32] = GMemRead(
            arg_assembly_data_bulk_diagonal, alignment_bytes=4
        )
        arg_assembly_data_diagnostic_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_diagnostic, alignment_bytes=4
        )
        arg_body_basis_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_basis is None
            else (GMemRead(arg_body_basis, alignment_bytes=4),)
        )
        arg_body_points_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_points is None
            else (GMemRead(arg_body_points, alignment_bytes=4),)
        )
        arg_body_trial_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_trial is None
            else (GMemRead(arg_body_trial, alignment_bytes=4),)
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_plane_data_active_view: GMemRead[I32] = GMemRead(
            arg_plane_data_active, alignment_bytes=4
        )
        arg_plane_data_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_plane_data_compliance, alignment_bytes=4
        )
        arg_plane_data_state_view: GMemRead[F32] = GMemRead(
            arg_plane_data_state, alignment_bytes=4
        )
        arg_plane_data_table_view: GMemRead[F32] = GMemRead(
            arg_plane_data_table, alignment_bytes=4
        )
        arg_plane_data_tangent_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_plane_data_tangent_compliance, alignment_bytes=4
        )
        arg_plane_vertices_view: GMemRead[I32] = GMemRead(
            arg_plane_vertices, alignment_bytes=4
        )
        worlds = cute.size(arg_integration_trial, mode=[0])
        n = cute.size(arg_integration_trial, mode=[1])
        count = cute.size(arg_plane_vertices, mode=[0])
        diagnostic = DiagnosticFlags(
            self.spec,
            arg_assembly_data_diagnostic.iterator,
            cutlass.Int64(arg_assembly_data_diagnostic.stride[0]),
        )
        self.kernel(
            arg_mpm_mapped_view,
            arg_mpm_weights_view,
            arg_mpm_grid_ids_view,
            arg_mpm_layout_view,
            arg_assembly_data_bulk_diagonal_view,
            arg_assembly_data_diagnostic_view,
            arg_body_basis_views,
            arg_body_points_views,
            arg_body_trial_views,
            arg_integration_integers_view,
            arg_integration_trial_view,
            arg_plane_data_active_view,
            arg_plane_data_compliance_view,
            arg_plane_data_state_view,
            arg_plane_data_table_view,
            arg_plane_data_tangent_compliance_view,
            arg_plane_vertices_view,
            cute.size(arg_plane_vertices, mode=[0]),
            cute.size(arg_integration_trial, mode=[1]),
            cute.size(arg_plane_data_table, mode=[1]),
            cutlass.Int32(cute.size(arg_body_trial, mode=[2]))
            if arg_body_trial is not None
            else cutlass.Int32(0),
            cute.size(arg_mpm_grid_ids, mode=[0]),
            cute.size(arg_mpm_mapped, mode=[0]),
            diagnostic,
        ).launch(
            grid=(cute.ceil_div(count if count else n, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_mpm_mapped: GMemRead[I32],
        arg_mpm_weights: GMemRead[F32],
        arg_mpm_grid_ids: GMemRead[I32],
        arg_mpm_layout: GMemRead[I32],
        arg_assembly_data_bulk_diagonal: GMemRead[F32],
        arg_assembly_data_diagnostic: GMemWrite[I32],
        arg_body_basis_views: tuple[GMemRead[F32], ...],
        arg_body_points_views: tuple[GMemRead[F32], ...],
        arg_body_trial_views: tuple[GMemRead[F32], ...],
        arg_integration_integers: GMemRead[I32],
        arg_integration_trial: GMemRead[F32],
        arg_plane_data_active: GMemRead[I32],
        arg_plane_data_compliance: GMemWrite[F32],
        arg_plane_data_state: GMemRead[F32],
        arg_plane_data_table: GMemRead[F32],
        arg_plane_data_tangent_compliance: GMemWrite[F32],
        arg_plane_vertices: GMemRead[I32],
        arg_plane_vertices_extent0: Int32,
        arg_integration_trial_extent1: Int32,
        arg_plane_data_table_extent1: Int32,
        arg_body_trial_extent2: Int32,
        grid_count: Int32,
        surface_count: Int32,
        diagnostic: DiagnosticFlags,
    ) -> None:
        arg_body_basis = (
            arg_body_basis_views[0]
            if cutlass.const_expr(len(arg_body_basis_views) > 0)
            else None
        )
        arg_body_points = (
            arg_body_points_views[0]
            if cutlass.const_expr(len(arg_body_points_views) > 0)
            else None
        )
        arg_body_trial = (
            arg_body_trial_views[0]
            if cutlass.const_expr(len(arg_body_trial_views) > 0)
            else None
        )
        if cutlass.const_expr(self.spec.dofs != 0):
            assert arg_body_trial is not None
        if cutlass.const_expr(self.spec.dofs == 12):
            assert arg_body_points is not None and arg_body_basis is not None
        block = cute.arch.block_idx()[0]
        world = cute.arch.block_idx()[1]
        v = block * 128 + cute.arch.thread_idx()[0]
        count = arg_plane_vertices_extent0
        if v < (count if count else arg_integration_trial_extent1):
            if count:
                v = arg_plane_vertices.load(v)
            soft = (
                cutlass.Int32(
                    arg_integration_integers.load((world, Field.soft_vertex_count))
                )
                if self.spec.dofs
                else arg_integration_trial_extent1
            )
            for p in cutlass.range(arg_plane_data_table_extent1):
                arg_plane_data_compliance.store(0.0, (p, v, world))
                for j in cutlass.range_constexpr(2):
                    arg_plane_data_tangent_compliance.store(0.0, (p, v, j, world))
                if arg_plane_data_active.load((p, v, world)) != 0:
                    ids, weights, points, material = contact_stencil()
                    (normal,) = local_arrays(1)
                    point, local = (
                        leading_slice(points, 0),
                        leading_slice(material, 0),
                    )
                    for c in cutlass.range_constexpr(4):
                        ids[c] = v if c == 0 else -1
                        weights[c] = cutlass.Float32(c == 0)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = arg_plane_data_table.load((world, p, k))
                    plane_witness(
                        world,
                        v,
                        soft,
                        self.spec.dofs,
                        self.spec.analytic,
                        arg_integration_trial,
                        arg_body_points,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_plane_data_state,
                        p,
                        point,
                        local,
                        pose_extent=arg_body_trial_extent2,
                    )
                    compliance = axis_compliance(
                        world,
                        ids,
                        weights,
                        normal,
                        points,
                        material,
                        self.spec.dofs,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_integration_trial,
                        arg_mpm_mapped,
                        arg_mpm_weights,
                        arg_mpm_layout,
                        grid_count,
                        surface_count,
                        arg_integration_trial_extent1,
                    )
                    if cute.math.isfinite(compliance) and compliance >= 0:
                        arg_plane_data_compliance.store(compliance, (p, v, world))
                        (tangent,) = local_arrays(1, (2,))
                        tangent_compliance(
                            world,
                            ids,
                            weights,
                            normal,
                            points,
                            material,
                            self.spec.dofs,
                            arg_assembly_data_bulk_diagonal,
                            arg_body_basis,
                            arg_body_trial,
                            arg_integration_integers,
                            arg_integration_trial,
                            arg_mpm_mapped,
                            arg_mpm_weights,
                            arg_mpm_layout,
                            grid_count,
                            surface_count,
                            arg_integration_trial_extent1,
                            cutlass.Float32(1),
                            diagnostic,
                            tangent,
                        )
                        for j in cutlass.range_constexpr(2):
                            arg_plane_data_tangent_compliance.store(
                                tangent[j], (p, v, j, world)
                            )
                    else:
                        diagnostic.invalid(world)


@aot_kernel("contact_mpm_response_evaluate_mesh")
@variants(
    EvaluationSpec(0, False),
    EvaluationSpec(6, False),
    EvaluationSpec(6, True),
    EvaluationSpec(12, False),
    EvaluationSpec(12, True),
)
class MpmMeshKernel(CuteKernel[EvaluationSpec]):
    @classmethod
    def default_spec(cls) -> EvaluationSpec:
        return EvaluationSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="evaluate_mpm_mesh",
            tensors=(
                SymbolicTensorSpec(
                    "arg_area_weight",
                    "float32",
                    (SymDim("arg_area_weight0"), SymDim("arg_area_weight1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_mapped",
                    "int32",
                    (SymDim("arg_mpm_mapped0"), SymDim("arg_mpm_mapped1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_weights",
                    "float32",
                    (SymDim("arg_mpm_weights0"), SymDim("arg_mpm_weights1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_grid_ids",
                    "int32",
                    (SymDim("arg_mpm_grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_mpm_layout",
                    "int32",
                    (SymDim("arg_mpm_layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_bulk_diagonal",
                    "float32",
                    (
                        SymDim("arg_assembly_data_bulk_diagonal0"),
                        SymDim("arg_assembly_data_bulk_diagonal1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_diagnostic",
                    "int32",
                    (
                        SymDim("arg_assembly_data_diagnostic0"),
                        SymDim("arg_assembly_data_diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_basis",
                    "float32",
                    (
                        SymDim("arg_body_basis0"),
                        SymDim("arg_body_basis1"),
                        SymDim("arg_body_basis2"),
                        SymDim("arg_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_points",
                    "float32",
                    (
                        SymDim("arg_body_points0"),
                        SymDim("arg_body_points1"),
                        SymDim("arg_body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "arg_compliance",
                    "float32",
                    (SymDim("arg_compliance0"), SymDim("arg_compliance1")),
                    4,
                    "write",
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
                    "arg_history_corner_masks",
                    "int32",
                    (
                        SymDim("arg_history_corner_masks0"),
                        SymDim("arg_history_corner_masks1"),
                    ),
                    4,
                    "write",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_predictor",
                    "float32",
                    (
                        SymDim("arg_predictor0"),
                        SymDim("arg_predictor1"),
                        SymDim("arg_predictor2"),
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
                SymbolicTensorSpec(
                    "arg_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_tangent_compliance0"),
                        SymDim("arg_tangent_compliance1"),
                        SymDim("arg_tangent_compliance2"),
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
        arg_area_weight: CuteTensorLike,
        arg_mpm_mapped: CuteTensorLike,
        arg_mpm_weights: CuteTensorLike,
        arg_mpm_grid_ids: CuteTensorLike,
        arg_mpm_layout: CuteTensorLike,
        arg_assembly_data_bulk_diagonal: CuteTensorLike,
        arg_assembly_data_diagnostic: Addressable,
        arg_body_basis: CuteTensorLike | None,
        arg_body_points: CuteTensorLike | None,
        arg_body_trial: CuteTensorLike | None,
        arg_compliance: CuteTensorLike,
        arg_history_data: CuteTensorLike,
        arg_history_ids: CuteTensorLike,
        arg_history_corner_masks: CuteTensorLike,
        arg_history_rows: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_history_weights: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_predictor: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_integration_trial: CuteTensorLike,
        arg_tangent_compliance: CuteTensorLike,
        jobs_limit: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_area_weight_view: GMemRead[F32] = GMemRead(
            arg_area_weight, alignment_bytes=4
        )
        arg_mpm_mapped_view: GMemRead[I32] = GMemRead(arg_mpm_mapped, alignment_bytes=4)
        arg_mpm_weights_view: GMemRead[F32] = GMemRead(
            arg_mpm_weights, alignment_bytes=4
        )
        arg_mpm_grid_ids_view: GMemRead[I32] = GMemRead(
            arg_mpm_grid_ids, alignment_bytes=4
        )
        arg_mpm_layout_view: GMemRead[I32] = GMemRead(arg_mpm_layout, alignment_bytes=4)
        arg_assembly_data_bulk_diagonal_view: GMemRead[F32] = GMemRead(
            arg_assembly_data_bulk_diagonal, alignment_bytes=4
        )
        arg_assembly_data_diagnostic_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_diagnostic, alignment_bytes=4
        )
        arg_body_basis_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_basis is None
            else (GMemRead(arg_body_basis, alignment_bytes=4),)
        )
        arg_body_points_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_points is None
            else (GMemRead(arg_body_points, alignment_bytes=4),)
        )
        arg_body_trial_views: tuple[GMemRead[F32], ...] = (
            ()
            if arg_body_trial is None
            else (GMemRead(arg_body_trial, alignment_bytes=4),)
        )
        arg_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_compliance, alignment_bytes=4
        )
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_ids_view: GMemRead[I32] = GMemRead(
            arg_history_ids, alignment_bytes=4
        )
        arg_history_corner_masks_view: GMemWrite[I32] = GMemWrite(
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
        arg_inputs_view: GMemWrite[F32] = GMemWrite(arg_inputs, alignment_bytes=4)
        arg_predictor_view: GMemRead[F32] = GMemRead(arg_predictor, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_tangent_compliance_view: GMemWrite[F32] = GMemWrite(
            arg_tangent_compliance, alignment_bytes=4
        )
        diagnostic = DiagnosticFlags(
            self.spec,
            arg_assembly_data_diagnostic.iterator,
            cutlass.Int64(arg_assembly_data_diagnostic.stride[0]),
        )
        self.kernel(
            arg_area_weight_view,
            arg_mpm_mapped_view,
            arg_mpm_weights_view,
            arg_mpm_grid_ids_view,
            arg_mpm_layout_view,
            arg_assembly_data_bulk_diagonal_view,
            arg_assembly_data_diagnostic_view,
            arg_body_basis_views,
            arg_body_points_views,
            arg_body_trial_views,
            arg_compliance_view,
            arg_history_data_view,
            arg_history_ids_view,
            arg_history_corner_masks_view,
            arg_history_rows_view,
            arg_history_state_view,
            arg_history_weights_view,
            arg_inputs_view,
            arg_predictor_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            arg_tangent_compliance_view,
            jobs_limit,
            cute.size(arg_integration_trial, mode=[1]),
            cute.size(arg_history_rows, mode=[1]),
            cute.size(arg_predictor, mode=[1]),
            cutlass.Int32(cute.size(arg_body_trial, mode=[2]))
            if arg_body_trial is not None
            else cutlass.Int32(0),
            cute.size(arg_mpm_grid_ids, mode=[0]),
            cute.size(arg_mpm_mapped, mode=[0]),
            diagnostic,
        ).launch(
            grid=(
                min(
                    cute.ceil_div(cute.size(arg_history_rows, mode=[1]), 128),
                    jobs_limit,
                ),
                cute.size(arg_history_rows, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_area_weight: GMemRead[F32],
        arg_mpm_mapped: GMemRead[I32],
        arg_mpm_weights: GMemRead[F32],
        arg_mpm_grid_ids: GMemRead[I32],
        arg_mpm_layout: GMemRead[I32],
        arg_assembly_data_bulk_diagonal: GMemRead[F32],
        arg_assembly_data_diagnostic: GMemWrite[I32],
        arg_body_basis_views: tuple[GMemRead[F32], ...],
        arg_body_points_views: tuple[GMemRead[F32], ...],
        arg_body_trial_views: tuple[GMemRead[F32], ...],
        arg_compliance: GMemWrite[F32],
        arg_history_data: GMemRead[F32],
        arg_history_ids: GMemRead[I32],
        arg_history_corner_masks: GMemWrite[I32],
        arg_history_rows: GMemRead[I32],
        arg_history_state: GMemRead[F32],
        arg_history_weights: GMemRead[F32],
        arg_inputs: GMemWrite[F32],
        arg_predictor: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_status: GMemRead[I32],
        arg_integration_trial: GMemRead[F32],
        arg_tangent_compliance: GMemWrite[F32],
        jobs_limit: Int32,
        arg_integration_trial_extent1: Int32,
        arg_history_rows_extent1: Int32,
        arg_predictor_extent1: Int32,
        arg_body_trial_extent2: Int32,
        grid_count: Int32,
        surface_count: Int32,
        diagnostic: DiagnosticFlags,
    ) -> None:
        arg_body_basis = (
            arg_body_basis_views[0]
            if cutlass.const_expr(len(arg_body_basis_views) > 0)
            else None
        )
        arg_body_points = (
            arg_body_points_views[0]
            if cutlass.const_expr(len(arg_body_points_views) > 0)
            else None
        )
        arg_body_trial = (
            arg_body_trial_views[0]
            if cutlass.const_expr(len(arg_body_trial_views) > 0)
            else None
        )
        if cutlass.const_expr(self.spec.dofs != 0):
            assert arg_body_trial is not None
        if cutlass.const_expr(self.spec.dofs == 12):
            assert arg_body_points is not None and arg_body_basis is not None
        block, world = cute.arch.block_idx()[:2]
        soft = (
            cutlass.Int32(
                arg_integration_integers.load((world, Field.soft_vertex_count))
            )
            if self.spec.dofs
            else arg_integration_trial_extent1
        )
        count = min(arg_integration_status.load((world, 1)), arg_history_rows_extent1)
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            count,
            cute.arch.grid_dim()[0] * 128,
        ):
            slot = cutlass.Int32(arg_history_rows.load((world, row)))
            if slot >= 0:
                ids, weights, points, material = contact_stencil()
                (data,) = local_arrays(1, (16,), cutlass.Float32)
                (state,) = local_arrays(1, (4,), cutlass.Float32)
                x, normal = local_arrays(2)
                (response,) = local_arrays(1, (9,), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    x[k] = 0.0
                    normal[k] = cutlass.Float32(
                        arg_history_state.load((world, slot, 4 + k))
                    )
                for c in cutlass.range_constexpr(4):
                    ids[c] = cutlass.Int32(arg_history_ids.load((world, c, slot)))
                    weights[c] = cutlass.Float32(
                        arg_history_weights.load((world, c, slot))
                    )
                    point, local = (
                        leading_slice(points, c),
                        leading_slice(material, c),
                    )
                    if ids[c] >= 0:
                        mesh_witness(
                            world,
                            ids[c],
                            soft,
                            self.spec.dofs,
                            self.spec.analytic,
                            arg_integration_trial,
                            arg_body_points,
                            arg_body_trial,
                            arg_history_data,
                            slot,
                            c,
                            point,
                            local,
                            pose_extent=arg_body_trial_extent2,
                        )
                        for k in cutlass.range_constexpr(3):
                            x[k] += weights[c] * point[k]
                for k in cutlass.range_constexpr(16):
                    data[k] = cutlass.Float32(arg_history_data.load((world, k, slot)))
                for k in cutlass.range_constexpr(3):
                    data[3 + k] = normal[k]
                for k in cutlass.range_constexpr(4):
                    state[k] = cutlass.Float32(arg_history_state.load((world, slot, k)))
                area = cutlass.Float32(1.0)
                if (
                    cutlass.Int32(
                        arg_integration_integers.load(
                            (world, Field.contact_area_enabled)
                        )
                    )
                    != 0
                ):
                    area = cutlass.Float32(arg_area_weight.load((world, slot)))
                (axes,) = local_arrays(1, (3,))
                if cutlass.const_expr(False):
                    assert arg_body_basis is not None
                    mesh_axes(
                        world,
                        ids,
                        weights,
                        normal,
                        material,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_integration_integers,
                        soft,
                        axes,
                    )
                    compliance = axes[0]
                else:
                    compliance = axis_compliance(
                        world,
                        ids,
                        weights,
                        normal,
                        points,
                        material,
                        self.spec.dofs,
                        arg_assembly_data_bulk_diagonal,
                        arg_body_basis,
                        arg_body_trial,
                        arg_integration_integers,
                        arg_integration_trial,
                        arg_mpm_mapped,
                        arg_mpm_weights,
                        arg_mpm_layout,
                        grid_count,
                        surface_count,
                        arg_integration_trial_extent1,
                    )
                arg_compliance.store(area * compliance, (world, slot))
                response.fill(0.0)
                if compliance > 0 and area > 0 and cute.math.isfinite(compliance):
                    (st,) = local_arrays(1, (2,))
                    if cutlass.const_expr(False):
                        for j in cutlass.range_constexpr(2):
                            st[j] = area * axes[j + 1]
                            if not cute.math.isfinite(st[j]) or st[j] < 0:
                                diagnostic.invalid(world)
                    else:
                        tangent_compliance(
                            world,
                            ids,
                            weights,
                            normal,
                            points,
                            material,
                            self.spec.dofs,
                            arg_assembly_data_bulk_diagonal,
                            arg_body_basis,
                            arg_body_trial,
                            arg_integration_integers,
                            arg_integration_trial,
                            arg_mpm_mapped,
                            arg_mpm_weights,
                            arg_mpm_layout,
                            grid_count,
                            surface_count,
                            arg_integration_trial_extent1,
                            area,
                            diagnostic,
                            st,
                        )
                    for j in cutlass.range_constexpr(2):
                        arg_tangent_compliance.store(st[j], (world, slot, j))
                    (raw,) = local_arrays(1, (4,))
                    raw.fill(0.0)
                    if arg_predictor_extent1 == 8:
                        arg_predictor_active = arg_predictor.load((world, 7, slot)) > 0
                        if arg_predictor_active:
                            raw[3] = 1.0
                            for k in cutlass.range_constexpr(4):
                                old = cutlass.Float32(
                                    arg_predictor.load((world, 3 + k, slot))
                                ).bitcast(cutlass.Int32)
                                if ids[k] != old or ids[k] >= soft:
                                    raw[3] = 0.0
                            for k in cutlass.range_constexpr(3):
                                raw[k] = arg_predictor.load((world, k, slot))
                    evaluate_response_values(
                        x,
                        data,
                        state,
                        cutlass.Float32(arg_history_state.load((world, slot, 7))),
                        response,
                        cutlass.Int32(
                            arg_integration_integers.load(
                                (world, Field.contact_normal_form)
                            )
                        ),
                        area * compliance,
                        st,
                        mesh_soft_contact_width(
                            arg_integration_integers, world, ids, weights
                        ),
                        raw,
                    )
                    response.store(response.load() * area)
                elif not cute.math.isfinite(compliance) or compliance < 0:
                    diagnostic.invalid(world)
                publish_contact_inputs(
                    response,
                    world,
                    slot,
                    soft,
                    arg_history_ids,
                    arg_history_corner_masks,
                    arg_history_weights,
                    arg_inputs,
                )
