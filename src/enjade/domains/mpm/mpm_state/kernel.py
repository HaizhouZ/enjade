"""Particle embedding and grid state kernels."""

from __future__ import annotations

from cutlass.cute import Boolean, Float32, Float64, Int32, Uint64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import determinant as determinant3
from enjade.backend.math.common import nextafter
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.blocks.common import (
    add_inertia,
    find_column,
    plane_axis_response,
    vertex_force,
)
from enjade.core.operators.blocks.components import MaterialFactors
from enjade.core.operators.blocks.spec import FactorSpec
from enjade.domains.mpm.mpm_state.common import geometry_row, moduli
from enjade.domains.mpm.mpm_state.components import (
    MatrixAdd,
    ParticleStatus,
    VectorAdd,
    WorldStatus,
)
from enjade.domains.mpm.mpm_state.spec import BulkSpec, StateSpec


@aot_kernel("model_mpm_solver_embedding")
class EmbeddingKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="embedding",
            tensors=(
                SymbolicTensorSpec(
                    "samples",
                    "float32",
                    (
                        SymDim("samples0"),
                        SymDim("samples1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids0"),
                        SymDim("ids1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (
                        SymDim("weights0"),
                        SymDim("weights1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        samples: CuteTensorLike,
        ids: CuteTensorLike,
        weights: CuteTensorLike,
        mpm_nodes: Int32,
        mpm_spacing: Float32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        if cute.size(samples, mode=[0]) > 0:
            samples_view: GMemRead[F32] = GMemRead(samples, alignment_bytes=4)
            ids_view: GMemWrite[I32] = GMemWrite(ids, alignment_bytes=4)
            weights_view: GMemWrite[F32] = GMemWrite(weights, alignment_bytes=4)
            status_view: GMemWrite[I32] = GMemWrite(
                AtomicFlags(self.spec, status.iterator), alignment_bytes=4
            )
            self.kernel(
                samples_view,
                ids_view,
                weights_view,
                mpm_nodes,
                mpm_spacing,
                workers,
                status_view,
                cute.size(samples, mode=[0]),
            ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        samples: GMemRead[F32],
        ids: GMemWrite[I32],
        weights: GMemWrite[F32],
        mpm_nodes: Int32,
        mpm_spacing: Float32,
        workers: Int32,
        status: GMemWrite[I32],
        samples_extent0: Int32,
    ) -> None:
        first = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for sample in cutlass.range(
            first, samples_extent0, cute.arch.grid_dim()[0] * 128
        ):
            base = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            frac = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            valid = cutlass.Boolean(True)
            for k in cutlass.range_constexpr(3):
                base[k] = cutlass.Int32(
                    cute.math.floor(samples.load((sample, k)) / mpm_spacing)
                )
                frac[k] = samples.load((sample, k)) / mpm_spacing - base[k]
                valid = valid & (base[k] >= 0) & (base[k] + 1 < mpm_nodes)
            if not valid:
                status.store(cutlass.Int32(32), 0)
            strides = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            strides[0], strides[1], strides[2] = (mpm_nodes * mpm_nodes, mpm_nodes, 1)
            for i in cutlass.range_constexpr(3):
                a = i % 2
                b = a + 1
                if frac[a] < frac[b]:
                    frac[a], frac[b] = (frac[b], frac[a])
                    strides[a], strides[b] = (strides[b], strides[a])
            node = (base[0] * mpm_nodes + base[1]) * mpm_nodes + base[2]
            previous = cutlass.Float32(1)
            for corner in cutlass.range_constexpr(4):
                current = cutlass.Float32(0)
                if cutlass.const_expr(corner < 3):
                    current = frac[corner]
                ids.store(node if valid else 0, (sample, corner))
                weights.store(previous - current if valid else 0.0, (sample, corner))
                previous = current
                if cutlass.const_expr(corner < 3):
                    node += strides[corner]


@aot_kernel("model_mpm_solver_particle_radii")
class ParticleRadiiKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="particle_radii",
            tensors=(
                SymbolicTensorSpec(
                    "volume",
                    "float32",
                    (SymDim("volume0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "radius",
                    "float32",
                    (SymDim("radius0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        volume: CuteTensorLike,
        radius: CuteTensorLike,
        ratio: Float32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if True:
            volume_view: GMemRead[F32] = GMemRead(volume, alignment_bytes=4)
            radius_view: GMemWrite[F32] = GMemWrite(radius, alignment_bytes=4)
            self.kernel(
                volume_view, radius_view, ratio, workers, cute.size(volume, mode=[0])
            ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        volume: GMemRead[F32],
        radius: GMemWrite[F32],
        ratio: Float32,
        workers: Int32,
        volume_extent0: Int32,
    ) -> None:
        start_index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for p in cutlass.range(
            start_index, volume_extent0, cute.arch.grid_dim()[0] * 128
        ):
            radius.store(
                ratio * cute.math.pow(cutlass.Float32(volume.load(p)), 1.0 / 3.0), p
            )


@aot_kernel("model_mpm_solver_grid_lift")
class GridLiftKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="grid_lift",
            tensors=(
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "solution",
                    "float32",
                    (
                        SymDim("solution0"),
                        SymDim("solution1"),
                        SymDim("solution2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "grid_ids",
                    "int32",
                    (SymDim("grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mapped",
                    "int32",
                    (
                        SymDim("mapped0"),
                        SymDim("mapped1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (
                        SymDim("weights0"),
                        SymDim("weights1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "world_displacement",
                    "float32",
                    (
                        SymDim("world_displacement0"),
                        SymDim("world_displacement1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        displacement: CuteTensorLike,
        layout: CuteTensorLike,
        solution: CuteTensorLike,
        grid_ids: CuteTensorLike,
        mapped: CuteTensorLike,
        weights: CuteTensorLike,
        world_displacement: CuteTensorLike,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if cute.size(displacement, mode=[0]) > 0:
            displacement_view: GMemWrite[F32] = GMemWrite(
                displacement, alignment_bytes=4
            )
            layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
            solution_view: GMemRead[F32] = GMemRead(solution, alignment_bytes=4)
            grid_ids_view: GMemRead[I32] = GMemRead(grid_ids, alignment_bytes=4)
            mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
            weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
            world_displacement_view: GMemWrite[F32] = GMemWrite(
                world_displacement, alignment_bytes=4
            )
            self.kernel(
                displacement_view,
                layout_view,
                solution_view,
                grid_ids_view,
                mapped_view,
                weights_view,
                world_displacement_view,
                workers,
                cute.size(displacement, mode=[0]),
                cute.size(grid_ids, mode=[0]),
                cute.size(mapped, mode=[0]),
            ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        displacement: GMemWrite[F32],
        layout: GMemRead[I32],
        solution: GMemRead[F32],
        grid_ids: GMemRead[I32],
        mapped: GMemRead[I32],
        weights: GMemRead[F32],
        world_displacement: GMemWrite[F32],
        workers: Int32,
        displacement_extent0: Int32,
        grid_ids_extent0: Int32,
        mapped_extent0: Int32,
    ) -> None:
        count = displacement_extent0
        block = cute.arch.block_idx()[0]
        for index in cutlass.range(
            block * 128 + cute.arch.thread_idx()[0],
            count,
            cute.arch.grid_dim()[0] * 128,
        ):
            for k in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                if index < cutlass.Int32(layout.load(0)):
                    value = cutlass.Float32(solution.load((index, k, 0)))
                elif index >= grid_ids_extent0 + mapped_extent0:
                    node = (
                        cutlass.Int32(layout.load(0))
                        + index
                        - grid_ids_extent0
                        - mapped_extent0
                    )
                    value = cutlass.Float32(solution.load((node, k, 0)))
                elif index >= grid_ids_extent0:
                    point = index - grid_ids_extent0
                    for part in cutlass.range(4):
                        node = cutlass.Int32(mapped.load((point, part)))
                        if node >= 0:
                            value += cutlass.Float32(
                                weights.load((point, part))
                            ) * cutlass.Float32(solution.load((node, k, 0)))
                displacement.store(value, (index, k, 0))
                if index < count - (
                    cutlass.Int32(layout.load(2)) - cutlass.Int32(layout.load(1))
                ):
                    world_displacement.store(value, (index, k))


@aot_kernel("model_mpm_solver_initialize_particles")
class InitializeParticlesKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_particles",
            tensors=(
                SymbolicTensorSpec(
                    "x",
                    "float32",
                    (
                        SymDim("x0"),
                        SymDim("x1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "v",
                    "float32",
                    (
                        SymDim("v0"),
                        SymDim("v1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "F",
                    "float32",
                    (
                        SymDim("F0"),
                        SymDim("F1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "G",
                    "float32",
                    (
                        SymDim("G0"),
                        SymDim("G1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "volume",
                    "float32",
                    (SymDim("volume0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mass",
                    "float32",
                    (SymDim("mass0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "parameters",
                    "float32",
                    (SymDim("parameters0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        v: CuteTensorLike,
        F: CuteTensorLike,
        G: CuteTensorLike,
        volume: CuteTensorLike,
        mass: CuteTensorLike,
        coefficients: CuteTensorLike,
        parameters: CuteTensorLike,
        density: Float64,
        young: Float64,
        poisson: Float64,
        angle: Float64,
        base_young: Float64,
        base_poisson: Float64,
        reduced: Boolean,
        hardening: Float32,
        n: Int32,
        h: Float64,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemRead[F32] = GMemRead(v, alignment_bytes=4)
        F_view: GMemWrite[F32] = GMemWrite(F, alignment_bytes=4)
        G_view: GMemWrite[F32] = GMemWrite(G, alignment_bytes=4)
        volume_view: GMemRead[F32] = GMemRead(volume, alignment_bytes=4)
        mass_view: GMemWrite[F32] = GMemWrite(mass, alignment_bytes=4)
        coefficients_view: GMemWrite[F32] = GMemWrite(coefficients, alignment_bytes=4)
        parameters_view: GMemWrite[F32] = GMemWrite(parameters, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(
            ParticleStatus(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            x_view,
            v_view,
            F_view,
            G_view,
            volume_view,
            mass_view,
            coefficients_view,
            parameters_view,
            density,
            young,
            poisson,
            angle,
            base_young,
            base_poisson,
            reduced,
            hardening,
            n,
            h,
            workers,
            status_view,
            cute.size(volume, mode=[0]),
            cute.size(coefficients, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemRead[F32],
        v: GMemRead[F32],
        F: GMemWrite[F32],
        G: GMemWrite[F32],
        volume: GMemRead[F32],
        mass: GMemWrite[F32],
        coefficients: GMemWrite[F32],
        parameters: GMemWrite[F32],
        density: Float64,
        young: Float64,
        poisson: Float64,
        angle: Float64,
        base_young: Float64,
        base_poisson: Float64,
        reduced: Boolean,
        hardening: Float32,
        n: Int32,
        h: Float64,
        workers: Int32,
        status: GMemReadWrite[I32],
        volume_extent0: Int32,
        coefficients_extent0: Int32,
    ) -> None:
        start = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        mu, bulk = moduli(young, poisson)
        if start == 0:
            sine = cute.math.sin(angle * cutlass.Float64(3.141592653589793 / 180))
            parameters.store(cutlass.Float32(mu), 0)
            parameters.store(
                cutlass.Float32(young * poisson / ((1 + poisson) * (1 - 2 * poisson))),
                1,
            )
            parameters.store(
                cutlass.Float32(
                    cute.math.sqrt(cutlass.Float64(2 / 3)) * 2 * sine / (3 - sine)
                ),
                2,
            )
            parameters.store(cutlass.Float32(density * h * h * h / 8), 3)
        base_mu, base_bulk = moduli(base_young, base_poisson)
        upper = nextafter(
            cutlass.Float32((n - cutlass.Float64(1.5)) * h),
            -cutlass.Float32(float("inf")),
        )
        for i in cutlass.range(start, volume_extent0, workers * 128):
            valid = cute.math.isfinite(volume.load(i)) and volume.load(i) > 0
            cell = cutlass.Int32(0)
            for k in cutlass.range_constexpr(3):
                q = x.load((i, k))
                valid = (
                    valid
                    and cute.math.isfinite(v.load((i, k)))
                    and (q >= cutlass.Float32(0.5 * h))
                    and (q <= upper)
                )
                if valid:
                    digit = cutlass.Int32(q / cutlass.Float32(h) - 0.5)
                    cell = cell * (n - 1) + digit
                    status.store(digit, (0, 2 + k))
                    status.store(n - 2 - digit, (0, 5 + k))
                for j in cutlass.range_constexpr(3):
                    F.store(cutlass.Float32(k == j), (i, 3 * k + j))
                    G.store(0.0, (i, 3 * k + j))
            mass.store(volume.load(i) * cutlass.Float32(density), i)
            if coefficients_extent0 > 0:
                factors = (
                    mu / base_mu,
                    (bulk + mu) / (base_bulk + base_mu),
                    bulk / base_bulk,
                )
                for j in cutlass.range_constexpr(3):
                    coefficients.store(
                        0.0 if reduced else cutlass.Float32(factors[j]), 4 * i + j
                    )
                coefficients.store(hardening, 4 * i + 3)
            if valid:
                bit = cutlass.Int32(1) << cell % 32
                old = status.load((8 + cell // 32, bit))
                if old & bit == 0:
                    status.store(cutlass.Int32(1), (2, 1))
            else:
                status.store(cutlass.Int32(1024), (1, 0))


@aot_kernel("model_mpm_solver_particle_report")
class ParticleReportKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="particle_report",
            tensors=(
                SymbolicTensorSpec(
                    "x",
                    "float32",
                    (
                        SymDim("x0"),
                        SymDim("x1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "v",
                    "float32",
                    (
                        SymDim("v0"),
                        SymDim("v1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "F",
                    "float32",
                    (
                        SymDim("F0"),
                        SymDim("F1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plastic_volume",
                    "float32",
                    (SymDim("plastic_volume0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "determinant",
                    "float32",
                    (SymDim("determinant0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        v: CuteTensorLike,
        F: CuteTensorLike,
        plastic_volume: CuteTensorLike,
        determinant: CuteTensorLike,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemRead[F32] = GMemRead(v, alignment_bytes=4)
        F_view: GMemRead[F32] = GMemRead(F, alignment_bytes=4)
        plastic_volume_view: GMemRead[F32] = GMemRead(plastic_volume, alignment_bytes=4)
        determinant_view: GMemWrite[F32] = GMemWrite(determinant, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            x_view,
            v_view,
            F_view,
            plastic_volume_view,
            determinant_view,
            workers,
            status_view,
            cute.size(x, mode=[0]),
            cute.size(plastic_volume, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemRead[F32],
        v: GMemRead[F32],
        F: GMemRead[F32],
        plastic_volume: GMemRead[F32],
        determinant: GMemWrite[F32],
        workers: Int32,
        status: GMemWrite[I32],
        x_extent0: Int32,
        plastic_volume_extent0: Int32,
    ) -> None:
        start = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(start, x_extent0, workers * 128):
            (f,) = local_arrays(1, (3, 3))
            valid = cutlass.Boolean(True)
            for k in cutlass.range_constexpr(3):
                valid = (
                    valid
                    and cute.math.isfinite(x.load((i, k)))
                    and cute.math.isfinite(v.load((i, k)))
                )
                for j in cutlass.range_constexpr(3):
                    f[k, j] = F.load((i, 3 * k + j))
                    valid = valid and cute.math.isfinite(f[k, j])
            if not valid:
                status.store(cutlass.Int32(1024), 0)
            if plastic_volume_extent0 > 0:
                determinant.store(
                    cutlass.Float32(determinant3(f)) * plastic_volume.load(i), i
                )


@aot_kernel("model_mpm_solver_grid_status")
class GridStatusKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="grid_status",
            tensors=(
                SymbolicTensorSpec(
                    "mpm_status",
                    "int32",
                    (SymDim("mpm_status0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "world_status",
                    "int32",
                    (
                        SymDim("world_status0"),
                        SymDim("world_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        mpm_status: CuteTensorLike,
        world_status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        mpm_status_view: GMemRead[I32] = GMemRead(mpm_status, alignment_bytes=4)
        world_status_view: GMemReadWrite[I32] = GMemReadWrite(
            WorldStatus(self.spec, world_status), alignment_bytes=4
        )
        self.kernel(mpm_status_view, world_status_view).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, mpm_status: GMemRead[I32], world_status: GMemReadWrite[I32]
    ) -> None:
        if cute.arch.thread_idx()[0] == 0 and cutlass.Int32(mpm_status.load(0)) != 0:
            world_status_active = world_status.load((0, 2)) == 0
            if world_status_active:
                world_status.store(cutlass.Int32(64), (0, 2))


@aot_kernel("model_mpm_solver_compact_body_bulk")
class CompactBodyBulkKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="compact_body_bulk",
            tensors=(
                SymbolicTensorSpec(
                    "diagonal",
                    "float32",
                    (SymDim("diagonal0"), SymDim("diagonal1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec("layout", "int32", (SymDim("layout0"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        diagonal: CuteTensorLike,
        layout: CuteTensorLike,
        geometry_soft: Int32,
        dofs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if dofs > 0:
            diagonal_view: GMemReadWrite[F32] = GMemReadWrite(
                diagonal, alignment_bytes=4
            )
            layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
            self.kernel(diagonal_view, layout_view, geometry_soft, dofs).launch(
                grid=(1, 1, 1), block=(1, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        diagonal: GMemReadWrite[F32],
        layout: GMemRead[I32],
        geometry_soft: Int32,
        dofs: Int32,
    ) -> None:
        if cute.arch.thread_idx()[0] == 0:
            for i in cutlass.range(dofs):
                diagonal.store(
                    diagonal.load((0, 3 * geometry_soft + i)),
                    (0, 3 * cutlass.Int32(layout.load(1)) + i),
                )


@aot_kernel("model_mpm_solver_plane_blocks")
class PlaneBlocksKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="plane_blocks",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions0"),
                        SymDim("positions1"),
                        SymDim("positions2"),
                    ),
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
                    "grid_ids",
                    "int32",
                    (SymDim("grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mapped",
                    "int32",
                    (
                        SymDim("mapped0"),
                        SymDim("mapped1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (
                        SymDim("weights0"),
                        SymDim("weights1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata0"),
                        SymDim("metadata1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        positions: CuteTensorLike,
        plane_table: CuteTensorLike,
        plane_active: CuteTensorLike,
        plane_state: CuteTensorLike,
        plane_tangent: CuteTensorLike,
        plane_compliance: CuteTensorLike,
        grid_ids: CuteTensorLike,
        layout: CuteTensorLike,
        mapped: CuteTensorLike,
        weights: CuteTensorLike,
        rows: CuteTensorLike,
        metadata: CuteTensorLike,
        soft: Int32,
        workers: Int32,
        coefficients: Addressable,
        inverse: Addressable,
        rhs: Addressable,
        diagnostic: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        plane_active_view: GMemRead[I32] = GMemRead(plane_active, alignment_bytes=4)
        plane_state_view: GMemRead[F32] = GMemRead(plane_state, alignment_bytes=4)
        plane_tangent_view: GMemRead[F32] = GMemRead(plane_tangent, alignment_bytes=4)
        plane_compliance_view: GMemRead[F32] = GMemRead(
            plane_compliance, alignment_bytes=4
        )
        grid_ids_view: GMemRead[I32] = GMemRead(grid_ids, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        coefficients_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, coefficients.iterator), alignment_bytes=4
        )
        inverse_view: GMemWrite[F32] = GMemWrite(
            MatrixAdd(
                self.spec,
                inverse.iterator,
                cutlass.Int64(cute.get(inverse.stride, mode=[0])),
            ),
            alignment_bytes=4,
        )
        rhs_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, rhs.iterator), alignment_bytes=4
        )
        diagnostic_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, diagnostic.iterator), alignment_bytes=4
        )
        self.kernel(
            integers_view,
            scalars_view,
            positions_view,
            plane_table_view,
            plane_active_view,
            plane_state_view,
            plane_tangent_view,
            plane_compliance_view,
            grid_ids_view,
            layout_view,
            mapped_view,
            weights_view,
            rows_view,
            metadata_view,
            soft,
            workers,
            coefficients_view,
            inverse_view,
            rhs_view,
            diagnostic_view,
            cute.size(grid_ids, mode=[0]),
            cute.size(plane_table, mode=[1]),
            cute.size(plane_state, mode=[2]),
            cute.size(mapped, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        positions: GMemRead[F32],
        plane_table: GMemRead[F32],
        plane_active: GMemRead[I32],
        plane_state: GMemRead[F32],
        plane_tangent: GMemRead[F32],
        plane_compliance: GMemRead[F32],
        grid_ids: GMemRead[I32],
        layout: GMemRead[I32],
        mapped: GMemRead[I32],
        weights: GMemRead[F32],
        rows: GMemRead[I32],
        metadata: GMemRead[I32],
        soft: Int32,
        workers: Int32,
        coefficients: GMemWrite[F32],
        inverse: GMemWrite[F32],
        rhs: GMemWrite[F32],
        diagnostic: GMemWrite[I32],
        grid_ids_extent0: Int32,
        plane_table_extent1: Int32,
        plane_state_extent2: Int32,
        mapped_extent0: Int32,
    ) -> None:
        first = grid_ids_extent0
        start_index = (
            cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
            + cute.arch.thread_idx()[0]
        )
        for index in cutlass.range(
            start_index, 3 * (soft - first), cute.arch.grid_dim()[0] * 128
        ):
            vertex, axis = (first + index // 3, index % 3)
            live = cutlass.Boolean(False)
            for plane in cutlass.range(plane_table_extent1):
                live = live or plane_active.load((plane, vertex, 0)) != 0
            if live:
                h = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                force = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                for j in cutlass.range_constexpr(3):
                    h[j] = 0.0
                plane_axis_response(
                    integers,
                    scalars,
                    positions,
                    plane_table,
                    plane_active,
                    plane_state,
                    (plane_tangent,),
                    (plane_compliance,),
                    vertex,
                    axis,
                    h,
                    force,
                    plane_table_extent1,
                    plane_state_extent2,
                )
                ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                ws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                embedded = mapped_extent0
                for i in cutlass.range_constexpr(4):
                    ids[i], ws[i] = (-1, 0.0)
                    if vertex < first + embedded:
                        ids[i] = mapped.load((vertex - first, i))
                        ws[i] = weights.load((vertex - first, i))
                    elif i == 0:
                        ids[i] = layout.load(0) + vertex - first - embedded
                        ws[i] = 1.0
                    if ids[i] >= 0:
                        geometry = ids[i] if vertex < first + embedded else vertex
                        flags = cutlass.Int32(integers.load((0, Field.particle_flags)))
                        if cutlass.Int32(integers.load((0, flags + geometry))) & 1 == 0:
                            ws[i] = 0.0
                for i in cutlass.range_constexpr(4):
                    row = ids[i]
                    if row >= 0 and ws[i] != 0:
                        rhs.store(ws[i] * force[0], 3 * row + axis)
                        for j in cutlass.range_constexpr(4):
                            col = ids[j]
                            if col >= row and ws[j] != 0:
                                at = find_column(
                                    metadata,
                                    rows.load(4 * row),
                                    rows.load(4 * row + 1),
                                    col,
                                )
                                if (
                                    at < rows.load(4 * row + 1)
                                    and metadata.load((at, 0)) == col
                                ):
                                    for k in cutlass.range_constexpr(3):
                                        entry = ws[i] * ws[j] * h[k]
                                        coefficients.store(entry, 9 * at + 3 * axis + k)
                                        if row == col:
                                            inverse.store(
                                                entry, (3 * row + axis, 3 + k)
                                            )
                                else:
                                    diagnostic.store(cutlass.Int32(1), 0)


@aot_kernel("model_mpm_solver_bulk_diagonal")
@variants(BulkSpec(False), BulkSpec(True))
class BulkDiagonalKernel(CuteKernel[BulkSpec]):
    @classmethod
    def default_spec(cls) -> BulkSpec:
        return BulkSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="bulk_diagonal",
            tensors=(
                SymbolicTensorSpec(
                    "forces",
                    "float32",
                    (
                        SymDim("forces0"),
                        SymDim("forces1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "grid_ids",
                    "int32",
                    (SymDim("grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions0"),
                        SymDim("positions1"),
                        SymDim("positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "incidence",
                    "int32",
                    (SymDim("incidence0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_offsets",
                    "int32",
                    (
                        SymDim("material_offsets0"),
                        SymDim("material_offsets1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids0"),
                        SymDim("ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagonal",
                    "float32",
                    (
                        SymDim("diagonal0"),
                        SymDim("diagonal1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (
                        SymDim("factors0"),
                        SymDim("factors1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        forces: CuteTensorLike,
        inverse: CuteTensorLike,
        rhs: CuteTensorLike,
        grid_ids: CuteTensorLike,
        layout: CuteTensorLike,
        integers: CuteTensorLike,
        positions: CuteTensorLike,
        scalars: CuteTensorLike,
        incidence: CuteTensorLike,
        material_offsets: CuteTensorLike,
        ids: CuteTensorLike,
        diagonal: CuteTensorLike,
        mpm_dt: Float32,
        tri_count: Int32,
        workers: Int32,
        factors: Addressable,
        diagnostic: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        forces_view: GMemRead[F32] = GMemRead(forces, alignment_bytes=4)
        inverse_view: GMemWrite[F32] = GMemWrite(inverse, alignment_bytes=4)
        rhs_view: GMemWrite[F32] = GMemWrite(rhs, alignment_bytes=4)
        grid_ids_view: GMemRead[I32] = GMemRead(grid_ids, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        incidence_view: GMemRead[I32] = GMemRead(incidence, alignment_bytes=4)
        material_offsets_view: GMemRead[I32] = GMemRead(
            material_offsets, alignment_bytes=4
        )
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        diagonal_view: GMemWrite[F32] = GMemWrite(diagonal, alignment_bytes=4)
        factors_view: GMemRead[F32] = GMemRead(
            MaterialFactors(FactorSpec(), factors), alignment_bytes=4
        )
        diagnostic_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, diagnostic.iterator), alignment_bytes=4
        )
        self.kernel(
            forces_view,
            inverse_view,
            rhs_view,
            grid_ids_view,
            layout_view,
            integers_view,
            positions_view,
            scalars_view,
            incidence_view,
            material_offsets_view,
            ids_view,
            diagonal_view,
            mpm_dt,
            tri_count,
            workers,
            factors_view,
            diagnostic_view,
            cute.size(grid_ids, mode=[0]),
            cute.size(ids, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        forces: GMemRead[F32],
        inverse: GMemWrite[F32],
        rhs: GMemWrite[F32],
        grid_ids: GMemRead[I32],
        layout: GMemRead[I32],
        integers: GMemRead[I32],
        positions: GMemRead[F32],
        scalars: GMemRead[F32],
        incidence: GMemRead[I32],
        material_offsets: GMemRead[I32],
        ids: GMemRead[I32],
        diagonal: GMemWrite[F32],
        mpm_dt: Float32,
        tri_count: Int32,
        workers: Int32,
        factors: GMemRead[F32],
        diagnostic: GMemWrite[I32],
        grid_ids_extent0: Int32,
        ids_extent0: Int32,
    ) -> None:
        lane = (
            cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
            + cute.arch.thread_idx()[0]
        )
        for row in cutlass.range(
            cutlass.Int32(layout.load(0)) + lane,
            cutlass.Int32(layout.load(1)),
            cute.arch.grid_dim()[0] * 64,
        ):
            vertex = geometry_row(layout, grid_ids_extent0, ids_extent0, row)
            h = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    h[a, b] = 0.0
            vertex_force(
                material_offsets,
                incidence,
                forces,
                vertex,
                force,
                (factors,),
                h,
                tri_count,
                self.spec.reinforced,
            )
            free = (
                cutlass.Int32(
                    integers.load(
                        (
                            0,
                            cutlass.Int32(integers.load((0, Field.particle_flags)))
                            + vertex,
                        )
                    )
                )
                & 1
                != 0
            )
            for a in cutlass.range_constexpr(3):
                force[a] += add_inertia(
                    integers, scalars, positions, vertex, a, h, mpm_dt
                )
                rhs.store(force[a] if free else 0.0, 3 * row + a)
                for b in cutlass.range_constexpr(3):
                    inverse.store(h[a, b], (3 * row + a, 3 + b))
                value = h[a, a] if free else cutlass.Float32(0.0)
                diagonal.store(value, (0, 3 * row + a))
                if free and (value <= 0 or not cute.math.isfinite(value)):
                    diagnostic.store(cutlass.Int32(1), 0)


@aot_kernel("solver_mpm_local_has_rows")
class HasRowsKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="has_rows",
            tensors=(
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int = 1) -> LaunchConfig:
        assert n == 1
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self, count: CuteTensorLike, handle: Uint64, stream: CuteStreamLike
    ) -> None:
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        self.kernel(count_view, handle).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, count: GMemRead[I32], handle: Uint64) -> None:
        set_conditional(handle, cutlass.Uint32(count.load(0) != 0))
