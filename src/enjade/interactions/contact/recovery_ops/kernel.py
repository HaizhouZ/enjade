"""Recover physical mesh and plane contact forces."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.math.common import dot, sym_index
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import mesh_witness, plane_witness
from enjade.core.geometry.response.common import (
    plane_boundary,
    plane_predictor,
    plane_width,
    project_recovered_force,
    projected_force,
)
from enjade.interactions.contact.recovery_ops.common import point_step
from enjade.interactions.contact.recovery_ops.components import PlaneStateRead
from enjade.interactions.contact.recovery_ops.spec import MeshSpec, PlanesSpec


@aot_kernel("contact_recovery_mesh")
@variants(
    MeshSpec(0, False),
    MeshSpec(6, False),
    MeshSpec(6, True),
    MeshSpec(12, False),
    MeshSpec(12, True),
)
class MeshKernel(CuteKernel[MeshSpec]):
    @classmethod
    def default_spec(cls) -> MeshSpec:
        return MeshSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="mesh",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (SymDim("trial0"), SymDim("trial1"), SymDim("trial2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_rows",
                    "int32",
                    (SymDim("history_rows0"), SymDim("history_rows1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_state",
                    "float32",
                    (
                        SymDim("history_state0"),
                        SymDim("history_state1"),
                        SymDim("history_state2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inputs",
                    "float32",
                    (SymDim("inputs0"), SymDim("inputs1"), SymDim("inputs2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "predictor",
                    "float32",
                    (SymDim("predictor0"), SymDim("predictor1"), SymDim("predictor2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "area_weight",
                    "float32",
                    (SymDim("area_weight0"), SymDim("area_weight1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_mode",
                    "int32",
                    (SymDim("body_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_trial",
                    "float32",
                    (
                        SymDim("body_trial0"),
                        SymDim("body_trial1"),
                        SymDim("body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_points",
                    "float32",
                    (
                        SymDim("body_points0"),
                        SymDim("body_points1"),
                        SymDim("body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis0"),
                        SymDim("body_basis1"),
                        SymDim("body_basis2"),
                        SymDim("body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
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
        integers: CuteTensorLike,
        trial: CuteTensorLike,
        displacement: CuteTensorLike,
        status: CuteTensorLike,
        history_rows: CuteTensorLike,
        history_state: CuteTensorLike,
        history_data: CuteTensorLike,
        inputs: CuteTensorLike,
        predictor: CuteTensorLike,
        area_weight: CuteTensorLike,
        body_mode: CuteTensorLike | None,
        body_trial: CuteTensorLike | None,
        body_points: CuteTensorLike | None,
        body_basis: CuteTensorLike | None,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        history_rows_view: GMemRead[I32] = GMemRead(history_rows, alignment_bytes=4)
        history_state_view: GMemRead[F32] = GMemRead(history_state, alignment_bytes=4)
        history_data_view: GMemRead[F32] = GMemRead(history_data, alignment_bytes=4)
        inputs_view: GMemReadWrite[F32] = GMemReadWrite(inputs, alignment_bytes=4)
        predictor_view: GMemWrite[F32] = GMemWrite(predictor, alignment_bytes=4)
        area_weight_view: GMemRead[F32] = GMemRead(area_weight, alignment_bytes=4)
        body_mode_views: tuple[GMemRead[I32], ...] = (
            () if body_mode is None else (GMemRead(body_mode, alignment_bytes=4),)
        )
        body_trial_views: tuple[GMemRead[F32], ...] = (
            () if body_trial is None else (GMemRead(body_trial, alignment_bytes=4),)
        )
        body_points_views: tuple[GMemRead[F32], ...] = (
            () if body_points is None else (GMemRead(body_points, alignment_bytes=4),)
        )
        body_basis_views: tuple[GMemRead[F32], ...] = (
            () if body_basis is None else (GMemRead(body_basis, alignment_bytes=4),)
        )
        if cute.size(status, mode=[0]) > 0 and cute.size(history_rows, mode=[1]) > 0:
            self.kernel(
                integers_view,
                trial_view,
                displacement_view,
                status_view,
                history_rows_view,
                history_state_view,
                history_data_view,
                inputs_view,
                predictor_view,
                area_weight_view,
                body_mode_views,
                body_trial_views,
                body_points_views,
                body_basis_views,
                jobs,
                cute.size(trial, mode=[1]),
                cute.size(history_rows, mode=[1]),
                cute.size(predictor, mode=[1]),
                cutlass.Int32(cute.size(body_trial, mode=[2]))
                if body_trial is not None
                else cutlass.Int32(0),
            ).launch(
                grid=(jobs, cute.size(status, mode=[0]), 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        displacement: GMemRead[F32],
        status: GMemRead[I32],
        history_rows: GMemRead[I32],
        history_state: GMemRead[F32],
        history_data: GMemRead[F32],
        inputs: GMemReadWrite[F32],
        predictor: GMemWrite[F32],
        area_weight: GMemRead[F32],
        body_mode_views: tuple[GMemRead[I32], ...],
        body_trial_views: tuple[GMemRead[F32], ...],
        body_points_views: tuple[GMemRead[F32], ...],
        body_basis_views: tuple[GMemRead[F32], ...],
        jobs: Int32,
        trial_extent1: Int32,
        history_rows_extent1: Int32,
        predictor_extent1: Int32,
        body_trial_extent2: Int32,
    ) -> None:
        body_mode = (
            body_mode_views[0] if cutlass.const_expr(len(body_mode_views) > 0) else None
        )
        body_trial = (
            body_trial_views[0]
            if cutlass.const_expr(len(body_trial_views) > 0)
            else None
        )
        body_points = (
            body_points_views[0]
            if cutlass.const_expr(len(body_points_views) > 0)
            else None
        )
        body_basis = (
            body_basis_views[0]
            if cutlass.const_expr(len(body_basis_views) > 0)
            else None
        )
        block, w = cute.arch.block_idx()[:2]
        soft = (
            integers.load((w, Field.soft_vertex_count))
            if cutlass.const_expr(self.spec.dofs != 0)
            else trial_extent1
        )
        count = min(status.load((w, 1)), history_rows_extent1)
        for row in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0], count, jobs * 128
        ):
            slot = cutlass.Int32(history_rows.load((w, row)))
            if slot >= 0:
                delta, force, normal, point, material, step = local_arrays(6)
                for k in cutlass.range_constexpr(3):
                    delta[k] = 0.0
                    normal[k] = history_state.load((w, slot, 4 + k))
                for corner in cutlass.range_constexpr(4):
                    v = cutlass.Float32(inputs.load((w, slot, corner))).bitcast(
                        cutlass.Int32
                    )
                    if v >= 0:
                        mesh_witness(
                            w,
                            v,
                            soft,
                            self.spec.dofs,
                            self.spec.analytic,
                            trial,
                            body_points,
                            body_trial,
                            history_data,
                            slot,
                            corner,
                            point,
                            material,
                            pose_extent=body_trial_extent2,
                        )
                        point_step(
                            w,
                            v,
                            point,
                            material,
                            self.spec.dofs,
                            step,
                            integers,
                            soft,
                            displacement,
                            body_mode,
                            body_trial,
                            body_basis,
                        )
                        weight = inputs.load((w, slot, 4 + corner))
                        delta.store(delta.load() + step.load() * weight)
                for k in cutlass.range_constexpr(3):
                    force[k] = inputs.load((w, slot, 8 + k))
                    for j in cutlass.range_constexpr(3):
                        force[k] -= (
                            inputs.load((w, slot, 11 + sym_index(k, j, 3))) * delta[j]
                        )
                if predictor_extent1 == 8:
                    load = dot(normal, force)
                    for k in cutlass.range_constexpr(3):
                        predictor.store(force[k] - load * normal[k], (w, k, slot))
                    for k in cutlass.range_constexpr(4):
                        predictor.store(inputs.load((w, slot, k)), (w, 3 + k, slot))
                    predictor.store(1.0, (w, 7, slot))
                frozen = cutlass.Float32(-1.0)
                if integers.load((w, Field.freeze_friction_recovery)) != 0:
                    load = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(3):
                        load += normal[k] * history_state.load((w, slot, k))
                    frozen = max(load, 0.0) * history_state.load((w, slot, 7))
                    if integers.load((w, Field.contact_area_enabled)) != 0:
                        frozen *= area_weight.load((w, slot))
                project_recovered_force(
                    normal, history_data.load((w, 12, slot)), force, frozen
                )
                for k in cutlass.range_constexpr(3):
                    value = force[k]
                    if integers.load((w, Field.contact_area_enabled)) != 0:
                        value /= max(area_weight.load((w, slot)), 1e-30)
                    inputs.store(value, (w, slot, 17 + k))


@aot_kernel("contact_recovery_planes")
@variants(
    PlanesSpec(0, False, False),
    PlanesSpec(6, False, False),
    PlanesSpec(6, True, False),
    PlanesSpec(12, False, False),
    PlanesSpec(12, True, False),
    PlanesSpec(12, False, True),
)
class PlanesKernel(CuteKernel[PlanesSpec]):
    @classmethod
    def default_spec(cls) -> PlanesSpec:
        return PlanesSpec(0, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="planes",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (SymDim("trial0"), SymDim("trial1"), SymDim("trial2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_table",
                    "float32",
                    (
                        SymDim("plane_table0"),
                        SymDim("plane_table1"),
                        SymDim("plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_active",
                    "int32",
                    (
                        SymDim("plane_active0"),
                        SymDim("plane_active1"),
                        SymDim("plane_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_state",
                    "float32",
                    (
                        SymDim("plane_state0"),
                        SymDim("plane_state1"),
                        SymDim("plane_state2"),
                        SymDim("plane_state3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_compliance",
                    "float32",
                    (
                        SymDim("plane_compliance0"),
                        SymDim("plane_compliance1"),
                        SymDim("plane_compliance2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_tangent",
                    "float32",
                    (
                        SymDim("plane_tangent0"),
                        SymDim("plane_tangent1"),
                        SymDim("plane_tangent2"),
                        SymDim("plane_tangent3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_recovered",
                    "float32",
                    (
                        SymDim("plane_recovered0"),
                        SymDim("plane_recovered1"),
                        SymDim("plane_recovered2"),
                        SymDim("plane_recovered3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_vertices",
                    "int32",
                    (SymDim("plane_vertices0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_mode",
                    "int32",
                    (SymDim("body_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_trial",
                    "float32",
                    (
                        SymDim("body_trial0"),
                        SymDim("body_trial1"),
                        SymDim("body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_points",
                    "float32",
                    (
                        SymDim("body_points0"),
                        SymDim("body_points1"),
                        SymDim("body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs != 0,
                ),
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis0"),
                        SymDim("body_basis1"),
                        SymDim("body_basis2"),
                        SymDim("body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_prior",
                    "float32",
                    (
                        SymDim("body_prior0"),
                        SymDim("body_prior1"),
                        SymDim("body_prior2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.analytic,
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
        integers: CuteTensorLike,
        trial: CuteTensorLike,
        displacement: CuteTensorLike,
        scalars: CuteTensorLike,
        plane_table: CuteTensorLike,
        plane_active: CuteTensorLike,
        plane_state: CuteTensorLike,
        plane_compliance: CuteTensorLike,
        plane_tangent: CuteTensorLike,
        plane_recovered: CuteTensorLike,
        plane_vertices: CuteTensorLike,
        body_mode: CuteTensorLike | None,
        body_trial: CuteTensorLike | None,
        body_points: CuteTensorLike | None,
        body_basis: CuteTensorLike | None,
        body_prior: CuteTensorLike | None,
        stream: CuteStreamLike,
    ) -> None:
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        plane_active_view: GMemRead[I32] = GMemRead(plane_active, alignment_bytes=4)
        plane_state_view: GMemReadWrite[F32] = GMemReadWrite(
            plane_state, alignment_bytes=4
        )
        plane_compliance_view: GMemRead[F32] = GMemRead(
            plane_compliance, alignment_bytes=4
        )
        plane_tangent_view: GMemRead[F32] = GMemRead(plane_tangent, alignment_bytes=4)
        plane_recovered_view: GMemWrite[F32] = GMemWrite(
            plane_recovered, alignment_bytes=4
        )
        plane_vertices_view: GMemRead[I32] = GMemRead(plane_vertices, alignment_bytes=4)
        body_mode_views: tuple[GMemRead[I32], ...] = (
            () if body_mode is None else (GMemRead(body_mode, alignment_bytes=4),)
        )
        body_trial_views: tuple[GMemRead[F32], ...] = (
            () if body_trial is None else (GMemRead(body_trial, alignment_bytes=4),)
        )
        body_points_views: tuple[GMemRead[F32], ...] = (
            () if body_points is None else (GMemRead(body_points, alignment_bytes=4),)
        )
        body_basis_views: tuple[GMemRead[F32], ...] = (
            () if body_basis is None else (GMemRead(body_basis, alignment_bytes=4),)
        )
        body_prior_views: tuple[GMemRead[F32], ...] = (
            () if body_prior is None else (GMemRead(body_prior, alignment_bytes=4),)
        )
        worlds = cute.size(trial, mode=[0])
        n = cute.size(trial, mode=[1])
        count = cute.size(plane_vertices, mode=[0])
        if n > 0 and worlds > 0:
            self.kernel(
                integers_view,
                trial_view,
                displacement_view,
                scalars_view,
                plane_table_view,
                plane_active_view,
                plane_state_view,
                plane_compliance_view,
                plane_tangent_view,
                plane_recovered_view,
                plane_vertices_view,
                body_mode_views,
                body_trial_views,
                body_points_views,
                body_basis_views,
                body_prior_views,
                cute.size(plane_vertices, mode=[0]),
                cute.size(trial, mode=[1]),
                cute.size(plane_table, mode=[1]),
                cute.size(plane_state, mode=[2]),
                cutlass.Int32(cute.size(body_trial, mode=[2]))
                if body_trial is not None
                else cutlass.Int32(0),
                cutlass.Int32(cute.size(body_prior, mode=[2]))
                if body_prior is not None
                else cutlass.Int32(0),
            ).launch(
                grid=(cute.ceil_div(count if count else n, 128), worlds, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        displacement: GMemRead[F32],
        scalars: GMemRead[F32],
        plane_table: GMemRead[F32],
        plane_active: GMemRead[I32],
        plane_state: GMemReadWrite[F32],
        plane_compliance: GMemRead[F32],
        plane_tangent: GMemRead[F32],
        plane_recovered: GMemWrite[F32],
        plane_vertices: GMemRead[I32],
        body_mode_views: tuple[GMemRead[I32], ...],
        body_trial_views: tuple[GMemRead[F32], ...],
        body_points_views: tuple[GMemRead[F32], ...],
        body_basis_views: tuple[GMemRead[F32], ...],
        body_prior_views: tuple[GMemRead[F32], ...],
        plane_vertices_extent0: Int32,
        trial_extent1: Int32,
        plane_table_extent1: Int32,
        plane_state_extent2: Int32,
        body_trial_extent2: Int32,
        body_prior_extent2: Int32,
    ) -> None:
        body_mode = (
            body_mode_views[0] if cutlass.const_expr(len(body_mode_views) > 0) else None
        )
        body_trial = (
            body_trial_views[0]
            if cutlass.const_expr(len(body_trial_views) > 0)
            else None
        )
        body_points = (
            body_points_views[0]
            if cutlass.const_expr(len(body_points_views) > 0)
            else None
        )
        body_basis = (
            body_basis_views[0]
            if cutlass.const_expr(len(body_basis_views) > 0)
            else None
        )
        body_prior = (
            body_prior_views[0]
            if cutlass.const_expr(len(body_prior_views) > 0)
            else None
        )
        plane_state_access = PlaneStateRead(self.spec, plane_state)
        plane_state_read: GMemRead[F32] = GMemRead(
            plane_state_access, alignment_bytes=4
        )
        block, w = cute.arch.block_idx()[:2]
        v = block * 128 + cute.arch.thread_idx()[0]
        count = plane_vertices_extent0
        if v < (count if count else trial_extent1):
            if count:
                v = plane_vertices.load(v)
            soft = (
                integers.load((w, Field.soft_vertex_count))
                if cutlass.const_expr(self.spec.dofs != 0)
                else trial_extent1
            )
            for p in cutlass.range(plane_table_extent1):
                if plane_active.load((p, v, w)) != 0:
                    normal, point, previous, material, step, lam, slip, force = (
                        local_arrays(8)
                    )
                    for k in cutlass.range_constexpr(3):
                        normal[k] = plane_table.load((w, p, k))
                        previous[k] = scalars.load(
                            (w, integers.load((w, Field.old_q)) + 3 * v + k)
                        )
                        lam[k] = plane_state_access.load((p, v, k, w))
                    plane_witness(
                        w,
                        v,
                        soft,
                        self.spec.dofs,
                        self.spec.analytic,
                        trial,
                        body_points,
                        body_trial,
                        integers,
                        plane_state_read,
                        p,
                        point,
                        material,
                        body_prior,
                        previous,
                        pose_extent=body_trial_extent2,
                        prior_extent=body_prior_extent2,
                    )
                    point_step(
                        w,
                        v,
                        point,
                        material,
                        self.spec.dofs,
                        step,
                        integers,
                        soft,
                        displacement,
                        body_mode,
                        body_trial,
                        body_basis,
                    )
                    slip.store(point.load() - previous.load())
                    mu = cutlass.Float32(plane_table.load((w, p, 8)))
                    depth = (
                        plane_boundary(plane_table, w, p, v, soft, self.spec.cloth_fb)
                        + cutlass.Float32(
                            scalars.load(
                                (
                                    w,
                                    cutlass.Int32(
                                        integers.load((w, Field.collision_thickness))
                                    )
                                    + v,
                                )
                            )
                        )
                        - dot(normal, point)
                    )
                    area = cutlass.Float32(1.0)
                    if integers.load((w, Field.contact_area_enabled)) != 0:
                        area = scalars.load(
                            (w, integers.load((w, Field.contact_area)) + v)
                        )
                    (st,) = local_arrays(1, (2,), cutlass.Float32)
                    hessian = cute.make_rmem_tensor(
                        cute.make_layout((3, 3)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(2):
                        st[j] = area * cutlass.Float32(plane_tangent.load((p, v, j, w)))
                    fn, ns = projected_force(
                        normal,
                        slip,
                        lam,
                        depth,
                        mu,
                        force,
                        integers.load((w, Field.contact_normal_form)),
                        area * plane_compliance.load((p, v, w)),
                        st,
                        hessian,
                        plane_width(integers, w, v, self.spec.cloth_fb),
                        plane_predictor(plane_state_read, p, v, w, plane_state_extent2),
                    )
                    eta = (
                        plane_table.load((w, p, 9))
                        if fn > 0 and ns < 0
                        else cutlass.Float32(0)
                    )
                    nd = dot(normal, step)
                    for k in cutlass.range_constexpr(3):
                        force[k] -= eta * ns * normal[k] + eta * nd * normal[k]
                        for j in cutlass.range_constexpr(3):
                            force[k] -= hessian[k, j] * step[j]
                    if plane_state_extent2 == 12:
                        for k in cutlass.range_constexpr(3):
                            plane_state_access.store(force[k], (p, v, 8 + k, w))
                        plane_state_access.store(
                            cutlass.Float32(v < soft), (p, v, 11, w)
                        )
                    frozen = (
                        max(dot(normal, lam), 0.0)
                        if integers.load((w, Field.freeze_friction_recovery)) != 0
                        else cutlass.Float32(-1.0)
                    )
                    project_recovered_force(normal, mu, force, frozen)
                    for k in cutlass.range_constexpr(3):
                        plane_recovered.store(force[k], (p, v, k, w))
