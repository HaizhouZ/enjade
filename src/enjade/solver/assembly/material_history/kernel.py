"""Prepare prior material state and apply plastic return."""

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.solver.assembly.material_history.common import (
    checked_float,
    plastic_metric,
    prior_bending_accepted,
    prior_bending_old,
    prior_membrane_metric,
)
from enjade.solver.assembly.material_history.components import HistoryError
from enjade.solver.assembly.material_history.spec import MaterialHistorySpec


@aot_kernel("assembly_local_prior")
class PriorKernel(CuteKernel[MaterialHistorySpec]):
    @classmethod
    def default_spec(cls) -> MaterialHistorySpec:
        return MaterialHistorySpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_local_prior",
            tensors=(
                SymbolicTensorSpec(
                    "I_data",
                    "int32",
                    (SymDim("I_data0"), SymDim("I_data1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "F_data",
                    "float32",
                    (SymDim("F_data0"), SymDim("F_data1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior0",
                    "float32",
                    (SymDim("prior00"), SymDim("prior01"), SymDim("prior02")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior1",
                    "float32",
                    (SymDim("prior10"), SymDim("prior11"), SymDim("prior12")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_angles",
                    "float32",
                    (SymDim("edge_angles0"), SymDim("edge_angles1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales",
                    "float32",
                    (SymDim("scales0"),),
                    4,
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

    def launch_config(self, n: int, worlds: int) -> LaunchConfig:
        assert n > 0 and worlds > 0
        return LaunchConfig(grid=((n + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        I_data: CuteTensorLike,
        F_data: CuteTensorLike,
        prior0: CuteTensorLike,
        prior1: CuteTensorLike,
        edge_angles: CuteTensorLike,
        scales: CuteTensorLike,
        error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(prior0, mode=[0]), cute.size(prior1, mode=[0]))
        if n > 0 and cute.size(I_data, mode=[0]) > 0:
            I_data_view: GMemRead[I32] = GMemRead(I_data, alignment_bytes=4)
            F_data_view: GMemReadWrite[F32] = GMemReadWrite(F_data, alignment_bytes=4)
            prior0_view: GMemWrite[F32] = GMemWrite(prior0, alignment_bytes=4)
            prior1_view: GMemWrite[F32] = GMemWrite(prior1, alignment_bytes=4)
            edge_angles_view: GMemRead[F32] = GMemRead(edge_angles, alignment_bytes=4)
            scales_view: GMemRead[F32] = GMemRead(scales, alignment_bytes=4)
            error_view: GMemWrite[I32] = GMemWrite(
                HistoryError(self.spec, error.iterator), alignment_bytes=4
            )
            self.kernel(
                I_data_view,
                F_data_view,
                prior0_view,
                prior1_view,
                edge_angles_view,
                scales_view,
                error_view,
                cutlass.Int32(cute.size(prior0, mode=[0])),
                cutlass.Int32(cute.size(prior1, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), cute.size(I_data, mode=[0]), 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        I_data: GMemRead[I32],
        F_data: GMemReadWrite[F32],
        prior0: GMemWrite[F32],
        prior1: GMemWrite[F32],
        edge_angles: GMemRead[F32],
        scales: GMemRead[F32],
        error: GMemWrite[I32],
        prior0_extent0: Int32,
        prior1_extent0: Int32,
    ) -> None:
        assert I_data is not None
        assert F_data is not None
        triangles = prior0_extent0
        edges = prior1_extent0
        total = max(triangles, edges)
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        for vv in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            v = bx * 128 + vv
            if v < total:
                if v < triangles:
                    metric = cute.make_rmem_tensor(
                        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                    )
                    prior_membrane_metric(I_data, F_data, v, w, metric)
                    for j in cutlass.range_constexpr(3):
                        F_data.store(
                            metric[j],
                            (w, I_data.load((0, Field.prior_tri_metric)) + 3 * v + j),
                        )
                        prior0.store(
                            checked_float(error, metric[j] - cutlass.Float32(j != 1)),
                            (v, w, j),
                        )
                    prior0.store(cutlass.Float32(0), (v, w, 3))
                if v < edges:
                    theta = cute.make_rmem_tensor(
                        cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
                    )
                    valid = cute.make_rmem_tensor(
                        cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
                    )
                    theta[0] = 0.0
                    valid[0] = 0
                    if (
                        I_data.load((w, I_data.load((w, Field.edge_indices)) + v * 4))
                        >= 0
                        and I_data.load(
                            (w, I_data.load((w, Field.edge_indices)) + v * 4 + 1)
                        )
                        >= 0
                    ):
                        prior_bending_old(I_data, F_data, v, w, theta, valid)
                    F_data.store(
                        theta[0], (w, I_data.load((0, Field.prior_edge_angle)) + v * 2)
                    )
                    F_data.store(
                        cutlass.Float32(valid[0]),
                        (w, I_data.load((0, Field.prior_edge_angle)) + v * 2 + 1),
                    )
                    prior1.store(
                        checked_float(
                            error,
                            theta[0]
                            - cutlass.Float32(edge_angles.load((v, w)))
                            * cutlass.Float32(scales.load(3)),
                        ),
                        (v, w, 0),
                    )
                    prior1.store(
                        cutlass.Uint32(valid[0]).bitcast(cutlass.Float32), (v, w, 1)
                    )


@aot_kernel("assembly_local_plastic")
class PlasticKernel(CuteKernel[MaterialHistorySpec]):
    @classmethod
    def default_spec(cls) -> MaterialHistorySpec:
        return MaterialHistorySpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_local_plastic",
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
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (SymDim("positions0"), SymDim("positions1"), SymDim("positions2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "angles",
                    "float32",
                    (SymDim("angles0"), SymDim("angles1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales",
                    "float32",
                    (SymDim("scales0"),),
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
                    "alpha",
                    "float32",
                    (SymDim("alpha0"),),
                    4,
                    "readwrite",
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
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        positions: CuteTensorLike,
        elements: CuteTensorLike,
        angles: CuteTensorLike,
        scales: CuteTensorLike,
        status: CuteTensorLike,
        alpha: CuteTensorLike,
        yield_stress: Float32,
        hardening: Float32,
        strain: Float32,
        angle: Float32,
        along: Float32,
        across: Float32,
        decay: Float32,
        rate: Float32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(elements, mode=[0])
        if n > 0:
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemReadWrite[F32] = GMemReadWrite(scalars, alignment_bytes=4)
            positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
            elements_view: GMemReadWrite[U32] = GMemReadWrite(
                elements, alignment_bytes=4
            )
            angles_view: GMemWrite[F32] = GMemWrite(angles, alignment_bytes=4)
            scales_view: GMemRead[F32] = GMemRead(scales, alignment_bytes=4)
            status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
            alpha_view: GMemReadWrite[F32] = GMemReadWrite(alpha, alignment_bytes=4)
            self.kernel(
                integers_view,
                scalars_view,
                positions_view,
                elements_view,
                angles_view,
                scales_view,
                status_view,
                alpha_view,
                yield_stress,
                hardening,
                strain,
                angle,
                along,
                across,
                decay,
                rate,
                cutlass.Int32(cute.size(elements, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemReadWrite[F32],
        positions: GMemRead[F32],
        elements: GMemReadWrite[U32],
        angles: GMemWrite[F32],
        scales: GMemRead[F32],
        status: GMemRead[I32],
        alpha: GMemReadWrite[F32],
        yield_stress: Float32,
        hardening: Float32,
        strain: Float32,
        angle: Float32,
        along: Float32,
        across: Float32,
        decay: Float32,
        rate: Float32,
        elements_extent0: Int32,
    ) -> None:
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < elements_extent0 and status.load((0, 2)) == 0:
            kind = cutlass.Int32(elements.load((row, 4)))
            original = cutlass.Int32(elements.load((row, 5)))
            dt = cutlass.Float32(
                scalars.load((0, cutlass.Int32(integers.load((0, Field.dt)))))
            )
            fraction = 1.0 - cute.math.exp(-rate * dt)
            if kind == 1:
                if angle >= 0:
                    theta = cute.make_rmem_tensor(
                        cute.make_layout((1,)), cutlass.Float32
                    )
                    valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                    prior_bending_accepted(
                        integers,
                        scalars,
                        original,
                        cutlass.Int32(0),
                        theta,
                        valid,
                        positions,
                    )
                    rest = elements.load((row, 8)).bitcast(cutlass.Float32)
                    delta = theta[0] - rest
                    if delta > 3.141592653589793:
                        delta -= 6.283185307179586
                    elif delta < -3.141592653589793:
                        delta += 6.283185307179586
                    if valid[0] != 0 and abs(delta) > angle:
                        flow = fraction * (delta - max(-angle, min(angle, delta)))
                        if decay > 0:
                            stiffness = elements.load((row, 11)).bitcast(
                                cutlass.Float32
                            )
                            stiffness *= cute.math.exp(-decay * abs(flow))
                            elements.store(stiffness.bitcast(cutlass.Uint32), (row, 11))
                            scalars.store(
                                stiffness,
                                (
                                    0,
                                    cutlass.Int32(
                                        integers.load(
                                            (0, Field.edge_bending_properties)
                                        )
                                    )
                                    + 2 * original,
                                ),
                            )
                        value = rest + flow
                        value = cute.math.atan2(
                            cute.math.sin(value), cute.math.cos(value)
                        )
                        elements.store(value.bitcast(cutlass.Uint32), (row, 8))
                        scalars.store(
                            value,
                            (
                                0,
                                cutlass.Int32(integers.load((0, Field.edge_rest_angle)))
                                + original,
                            ),
                        )
                        angles.store(value / scales.load(3), (original, 0))
            elif strain >= 0 or along >= 0 or (kind == 2 and yield_stress > 0):
                if kind == 0:
                    plastic_metric(
                        2,
                        integers,
                        scalars,
                        positions,
                        elements,
                        row,
                        original,
                        strain,
                        fraction,
                        alpha,
                        yield_stress,
                        hardening,
                        along,
                        across,
                    )
                else:
                    plastic_metric(
                        3,
                        integers,
                        scalars,
                        positions,
                        elements,
                        row,
                        original,
                        strain,
                        fraction,
                        alpha,
                        yield_stress,
                        hardening,
                        along,
                        across,
                    )
