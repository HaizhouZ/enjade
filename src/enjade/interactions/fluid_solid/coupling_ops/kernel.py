"""Fluid–solid interface feedback operators."""

from cutlass.cute import Float32, Float64, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.core.operators._stflip_math.common import cross, norm, vec
from enjade.interactions.fluid_solid.coupling_ops.common import (
    inertia_solve,
    read3,
    read64,
    spin,
    sum3,
    sum64,
    write3,
    write64,
)
from enjade.interactions.fluid_solid.coupling_ops.components import AtomicMomentum
from enjade.interactions.fluid_solid.coupling_ops.spec import CouplingSpec
from enjade.interactions.fluid_solid.coupling_ops.workspace import CouplingWorkspace


@aot_kernel("solver_stflip_coupling_shells")
class ShellsKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="shells",
            tensors=(
                SymbolicTensorSpec(
                    "radius",
                    "float32",
                    (SymDim("radius0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "unit",
                    "int32",
                    (SymDim("unit0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "local",
                    "float32",
                    (SymDim("local0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "faces",
                    "int32",
                    (SymDim("faces0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        radius: CuteTensorLike,
        unit: CuteTensorLike,
        local: CuteTensorLike,
        owner: CuteTensorLike,
        faces: CuteTensorLike,
        offset: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        radius_view: GMemRead[F32] = GMemRead(radius, alignment_bytes=4)
        unit_view: GMemRead[I32] = GMemRead(unit, alignment_bytes=4)
        local_view: GMemWrite[F32] = GMemWrite(local, alignment_bytes=4)
        owner_view: GMemWrite[I32] = GMemWrite(owner, alignment_bytes=4)
        faces_view: GMemWrite[I32] = GMemWrite(faces, alignment_bytes=4)
        self.kernel(
            radius_view,
            unit_view,
            local_view,
            owner_view,
            faces_view,
            offset,
            workers,
            cute.size(radius, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        radius: GMemRead[F32],
        unit: GMemRead[I32],
        local: GMemWrite[F32],
        owner: GMemWrite[I32],
        faces: GMemWrite[I32],
        offset: Int32,
        workers: Int32,
        radius_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, radius_extent0, workers * 128):
            for k in cutlass.range_constexpr(6):
                owner.store(-2 - i, 6 * i + k)
                for axis in cutlass.range_constexpr(3):
                    local.store(
                        radius.load(i)
                        * cutlass.Float32((int(k < 3) * 2 - 1) * int(k % 3 == axis)),
                        18 * i + 3 * k + axis,
                    )
            for j in cutlass.range_constexpr(24):
                faces.store(offset + 6 * i + unit.load(j), 24 * i + j)


@aot_kernel("solver_stflip_coupling_boundary")
class BoundaryKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="boundary",
            tensors=(
                SymbolicTensorSpec(
                    "now",
                    "float32",
                    (SymDim("now0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "local",
                    "float32",
                    (SymDim("local0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "x",
                    "float32",
                    (SymDim("x0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        now: CuteTensorLike,
        local: CuteTensorLike,
        owner: CuteTensorLike,
        pose: CuteTensorLike,
        x: CuteTensorLike,
        start: Int32,
        nv: Int32,
        stride: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        now_view: GMemWrite[F32] = GMemWrite(now, alignment_bytes=4)
        local_view: GMemRead[F32] = GMemRead(local, alignment_bytes=4)
        owner_view: GMemRead[I32] = GMemRead(owner, alignment_bytes=4)
        pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        self.kernel(
            now_view,
            local_view,
            owner_view,
            pose_view,
            x_view,
            start,
            nv,
            stride,
            workers,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        now: GMemWrite[F32],
        local: GMemRead[F32],
        owner: GMemRead[I32],
        pose: GMemRead[F32],
        x: GMemRead[F32],
        start: Int32,
        nv: Int32,
        stride: Int32,
        workers: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(start + tid, nv, workers * 128):
            b = owner.load(i)
            point = read3(local, i - start)
            if b >= 0:
                R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                if stride == 12:
                    for j in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            R[j, k] = pose.load(12 * b + 3 + 3 * k + j)
                else:
                    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    for j in cutlass.range_constexpr(4):
                        q[j] = pose.load(stride * b + 3 + j)
                    quaternion_matrix(q, R)
                for j in cutlass.range_constexpr(3):
                    value = pose.load(stride * b + j)
                    for k in cutlass.range_constexpr(3):
                        value += R[j, k] * point[k]
                    now.store(value, 3 * i + j)
            elif b == -1:
                write3(now, i, point)
            else:
                write3(now, i, point + read3(x, -2 - b))


@aot_kernel("solver_stflip_coupling_particle_feedback")
class ParticleFeedbackKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="particle_feedback",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (SymDim("velocity0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mass",
                    "float32",
                    (SymDim("mass0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "now",
                    "float32",
                    (SymDim("now0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "x",
                    "float32",
                    (SymDim("x0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "G",
                    "float32",
                    (SymDim("G0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        velocity: CuteTensorLike,
        mass: CuteTensorLike,
        owner: CuteTensorLike,
        now: CuteTensorLike,
        x: CuteTensorLike,
        G: Addressable,
        nodes: Int32,
        h: Float32,
        start: Int32,
        n: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        velocity_view: GMemReadWrite[F32] = GMemReadWrite(velocity, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        owner_view: GMemRead[I32] = GMemRead(owner, alignment_bytes=4)
        now_view: GMemRead[F32] = GMemRead(now, alignment_bytes=4)
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        G_view: GMemWrite[F32] = GMemWrite(G, alignment_bytes=4)
        G_atomic = AtomicMomentum(self.spec, G.iterator)
        self.kernel(
            impulse_view,
            velocity_view,
            mass_view,
            owner_view,
            now_view,
            x_view,
            G_view,
            nodes,
            h,
            start,
            n,
            workers,
            G_atomic,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemRead[F32],
        velocity: GMemReadWrite[F32],
        mass: GMemRead[F32],
        owner: GMemRead[I32],
        now: GMemRead[F32],
        x: GMemRead[F32],
        G: GMemWrite[F32],
        nodes: Int32,
        h: Float32,
        start: Int32,
        n: Int32,
        workers: Int32,
        G_atomic: AtomicMomentum,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, workers * 128):
            first = start + 6 * i
            p = -2 - owner.load(first)
            total, torque = (vec(0, 0, 0), vec(0, 0, 0))
            for k in cutlass.range_constexpr(3):
                j = first + k
                a, b = (read3(impulse, j), read3(impulse, j + 3))
                arm = (read3(now, j) - read3(now, j + 3)) * 0.5
                total += a + b
                torque = torque + cross(arm, a - b)
            write3(velocity, p, read3(velocity, p) + total / mass.load(p))
            spin(G_atomic, x, p, mass, nodes, h, torque)


@aot_kernel("solver_stflip_coupling_feedback")
class FeedbackKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="feedback",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (SymDim("velocity0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mass",
                    "float32",
                    (SymDim("mass0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        velocity: CuteTensorLike,
        mass: CuteTensorLike,
        flags: CuteTensorLike,
        first: Int32,
        stop: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        velocity_view: GMemReadWrite[F32] = GMemReadWrite(velocity, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        flags_view: GMemRead[I32] = GMemRead(flags, alignment_bytes=4)
        self.kernel(
            impulse_view, velocity_view, mass_view, flags_view, first, stop, workers
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemRead[F32],
        velocity: GMemReadWrite[F32],
        mass: GMemRead[F32],
        flags: GMemRead[I32],
        first: Int32,
        stop: Int32,
        workers: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(first + tid, stop, workers * 128):
            if flags.load(i) & 1 != 0 and mass.load(i) > 0:
                write3(
                    velocity,
                    i,
                    read3(velocity, i)
                    + read3(impulse, i) * (cutlass.Float32(1) / mass.load(i)),
                )


@aot_kernel("solver_stflip_coupling_relax")
class RelaxKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="relax",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "guess",
                    "float32",
                    (SymDim("guess0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (SymDim("residual0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        guess: CuteTensorLike,
        residual: CuteTensorLike,
        relaxation: Float32,
        nv: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        guess_view: GMemReadWrite[F32] = GMemReadWrite(guess, alignment_bytes=4)
        residual_view: GMemWrite[F32] = GMemWrite(residual, alignment_bytes=4)
        self.kernel(
            impulse_view, guess_view, residual_view, relaxation, nv, workers
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemRead[F32],
        guess: GMemReadWrite[F32],
        residual: GMemWrite[F32],
        relaxation: Float32,
        nv: Int32,
        workers: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, nv, workers * 128):
            j = read3(guess, i)
            r = read3(impulse, i) - j
            write3(residual, i, r)
            write3(guess, i, j + r * relaxation)


@aot_kernel("solver_stflip_coupling_rigid")
class RigidKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="rigid",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (SymDim("velocity0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (SymDim("weights0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rate",
                    "float32",
                    (SymDim("rate0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (SymDim("inverse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        velocity: Addressable,
        owner: CuteTensorLike,
        weights: CuteTensorLike,
        pose: CuteTensorLike,
        rate: Addressable,
        inverse: CuteTensorLike,
        nv: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        velocity_view: GMemWrite[F32] = GMemWrite(velocity, alignment_bytes=4)
        owner_view: GMemRead[I32] = GMemRead(owner, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
        rate_view: GMemWrite[F32] = GMemWrite(rate, alignment_bytes=4)
        inverse_view: GMemRead[F32] = GMemRead(inverse, alignment_bytes=4)
        rate_atomic = AtomicMomentum(self.spec, rate.iterator)
        velocity_atomic = AtomicMomentum(self.spec, velocity.iterator)
        self.kernel(
            impulse_view,
            velocity_view,
            owner_view,
            weights_view,
            pose_view,
            rate_view,
            inverse_view,
            nv,
            workers,
            rate_atomic,
            velocity_atomic,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemRead[F32],
        velocity: GMemWrite[F32],
        owner: GMemRead[I32],
        weights: GMemRead[F32],
        pose: GMemRead[F32],
        rate: GMemWrite[F32],
        inverse: GMemRead[F32],
        nv: Int32,
        workers: Int32,
        rate_atomic: AtomicMomentum,
        velocity_atomic: AtomicMomentum,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, nv, workers * 128):
            body = owner.load(i)
            if body >= 0 and weights.load(4 * i) > 0:
                kick = read3(impulse, i)
                if dot(kick, kick) > 0:
                    velocity_atomic.add(body, kick * weights.load(4 * i))
                    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                    for k in cutlass.range_constexpr(4):
                        q[k] = pose.load(7 * body + 3 + k)
                    quaternion_matrix(q, R)
                    local = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    omega = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(3):
                        local[j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            local[j] += R[k, j] * kick[k]
                    torque = cross(
                        vec(
                            weights.load(4 * i + 1),
                            weights.load(4 * i + 2),
                            weights.load(4 * i + 3),
                        ),
                        local.load(),
                    )
                    for j in cutlass.range_constexpr(3):
                        omega[j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            omega[j] += inverse.load(9 * body + 3 * j + k) * torque[k]
                    for j in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            a, b = ((k + 1) % 3, (k + 2) % 3)
                            rate_atomic.add_scalar(
                                9 * body + 3 * j + k,
                                R[j, a] * omega[b] - R[j, b] * omega[a],
                            )


@aot_kernel("solver_stflip_coupling_affine")
class AffineKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="affine",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (SymDim("velocity0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (SymDim("weights0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        velocity: Addressable,
        owner: CuteTensorLike,
        weights: CuteTensorLike,
        nv: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        velocity_view: GMemWrite[F32] = GMemWrite(velocity, alignment_bytes=4)
        owner_view: GMemRead[I32] = GMemRead(owner, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        velocity_atomic = AtomicMomentum(self.spec, velocity.iterator)
        self.kernel(
            impulse_view,
            velocity_view,
            owner_view,
            weights_view,
            nv,
            workers,
            velocity_atomic,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemRead[F32],
        velocity: GMemWrite[F32],
        owner: GMemRead[I32],
        weights: GMemRead[F32],
        nv: Int32,
        workers: Int32,
        velocity_atomic: AtomicMomentum,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, nv, workers * 128):
            if owner.load(i) >= 0:
                for k in cutlass.range_constexpr(4):
                    w = weights.load(4 * i + k)
                    if w != 0:
                        velocity_atomic.add(
                            4 * owner.load(i) + k, read3(impulse, i) * w
                        )


@aot_kernel("solver_stflip_coupling_control")
class ControlKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="control",
            tensors=(
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (SymDim("residual0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "guess",
                    "float32",
                    (SymDim("guess0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prev",
                    "float32",
                    (SymDim("prev0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "state",
                    "float64",
                    (SymDim("state0"),),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        residual: CuteTensorLike,
        impulse: CuteTensorLike,
        guess: CuteTensorLike,
        prev: CuteTensorLike,
        state: CuteTensorLike,
        nv: Int32,
        relaxation: Float32,
        steps: Int32,
        tolerance: Float64,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        residual_view: GMemRead[F32] = GMemRead(residual, alignment_bytes=4)
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        guess_view: GMemReadWrite[F32] = GMemReadWrite(guess, alignment_bytes=4)
        prev_view: GMemReadWrite[F32] = GMemReadWrite(prev, alignment_bytes=4)
        state_view: GMemReadWrite[F64] = GMemReadWrite(state, alignment_bytes=8)
        self.kernel(
            residual_view,
            impulse_view,
            guess_view,
            prev_view,
            state_view,
            nv,
            relaxation,
            steps,
            tolerance,
            handle,
        ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        residual: GMemRead[F32],
        impulse: GMemRead[F32],
        guess: GMemReadWrite[F32],
        prev: GMemReadWrite[F32],
        state: GMemReadWrite[F64],
        nv: Int32,
        relaxation: Float32,
        steps: Int32,
        tolerance: Float64,
        handle: Int64,
    ) -> None:
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float64, cute.make_layout((8,)), byte_alignment=8
        )
        with CouplingWorkspace(self.spec, scratch) as workspace:
            tid = cute.arch.thread_idx()[0]
            r2, j2, dr2, proj = (
                cutlass.Float64(0),
                cutlass.Float64(0),
                cutlass.Float64(0),
                cutlass.Float64(0),
            )
            step = cutlass.Int32(state.load(0)) + 1
            omega = cutlass.Float64(relaxation) if step == 1 else state.load(2)
            cute.arch.sync_threads()
            for i in cutlass.range(tid, nv, 256):
                r, j = (read3(residual, i), read3(impulse, i))
                r2 += cutlass.Float64(dot(r, r))
                j2 += cutlass.Float64(dot(j, j))
                if step > 1:
                    last = read3(prev, i)
                    d = r - last
                    dr2 += cutlass.Float64(dot(d, d))
                    proj += cutlass.Float64(dot(last, d))
                write3(prev, i, r)
            r2 = sum64(r2, workspace)
            j2 = sum64(j2, workspace)
            dr2 = sum64(dr2, workspace)
            proj = sum64(proj, workspace)
            relative = cute.math.sqrt(r2) / max(
                cute.math.sqrt(j2), cutlass.Float64(1e-12)
            )
            again = step < steps and relative > tolerance
            if again and step > 1:
                if dr2 > cutlass.Float64(1e-30):
                    omega = min(
                        cutlass.Float64(1),
                        max(cutlass.Float64(0.05), -omega * proj / dr2),
                    )
                for i in cutlass.range(tid, nv, 256):
                    correction = read3(residual, i) * cutlass.Float32(
                        omega - cutlass.Float64(relaxation)
                    )
                    write3(guess, i, read3(guess, i) + correction)
            if tid == 0:
                state.store(cutlass.Float64(step), 0)
                state.store(relative, 1)
                state.store(omega, 2)
                if handle != 0:
                    set_conditional(cutlass.Uint64(handle), cutlass.Uint32(again))


@aot_kernel("solver_stflip_coupling_centroid")
class CentroidKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="centroid",
            tensors=(
                SymbolicTensorSpec(
                    "x",
                    "float32",
                    (SymDim("x0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "centroid",
                    "float64",
                    (SymDim("centroid0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        centroid: CuteTensorLike,
        n: Int32,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        centroid_view: GMemWrite[F64] = GMemWrite(centroid, alignment_bytes=8)
        self.kernel(x_view, centroid_view, n).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x: GMemRead[F32], centroid: GMemWrite[F64], n: Int32) -> None:
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float64, cute.make_layout((8,)), byte_alignment=8
        )
        with CouplingWorkspace(self.spec, scratch) as workspace:
            tid = cute.arch.thread_idx()[0]
            center = vec(0, 0, 0, cutlass.Float64)
            for i in cutlass.range(tid, n, 256):
                center = center + read3(x, i).to(cutlass.Float64)
            center = sum3(center, workspace) * (cutlass.Float64(1) / cutlass.Float64(n))
            if tid == 0:
                write64(centroid, 0, center)


@aot_kernel("solver_stflip_coupling_balance")
class BalanceKernel(CuteKernel[CouplingSpec]):
    @classmethod
    def default_spec(cls) -> CouplingSpec:
        return CouplingSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="balance",
            tensors=(
                SymbolicTensorSpec(
                    "impulse",
                    "float32",
                    (SymDim("impulse0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "now",
                    "float32",
                    (SymDim("now0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "centroid",
                    "float64",
                    (SymDim("centroid0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ledger",
                    "float32",
                    (SymDim("ledger0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "guess",
                    "float32",
                    (SymDim("guess0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (SymDim("residual0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        impulse: CuteTensorLike,
        now: CuteTensorLike,
        centroid: CuteTensorLike,
        ledger: CuteTensorLike,
        guess: CuteTensorLike,
        residual: CuteTensorLike,
        coupled: Int32,
        relaxation: Float32,
        n: Int32,
        nv: Int32,
        dp: Float32,
        dt: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        stream: CuteStreamLike,
    ) -> None:
        impulse_view: GMemReadWrite[F32] = GMemReadWrite(impulse, alignment_bytes=4)
        now_view: GMemRead[F32] = GMemRead(now, alignment_bytes=4)
        centroid_view: GMemRead[F64] = GMemRead(centroid, alignment_bytes=8)
        ledger_view: GMemReadWrite[F32] = GMemReadWrite(ledger, alignment_bytes=4)
        guess_view: GMemReadWrite[F32] = GMemReadWrite(guess, alignment_bytes=4)
        residual_view: GMemReadWrite[F32] = GMemReadWrite(residual, alignment_bytes=4)
        self.kernel(
            impulse_view,
            now_view,
            centroid_view,
            ledger_view,
            guess_view,
            residual_view,
            coupled,
            relaxation,
            n,
            nv,
            dp,
            dt,
            gx,
            gy,
            gz,
        ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        impulse: GMemReadWrite[F32],
        now: GMemRead[F32],
        centroid: GMemRead[F64],
        ledger: GMemReadWrite[F32],
        guess: GMemReadWrite[F32],
        residual: GMemReadWrite[F32],
        coupled: Int32,
        relaxation: Float32,
        n: Int32,
        nv: Int32,
        dp: Float32,
        dt: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
    ) -> None:
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float64, cute.make_layout((8,)), byte_alignment=8
        )
        correction_scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float64, cute.make_layout((6,)), byte_alignment=8
        )
        tid = cute.arch.thread_idx()[0]
        correction = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
        total = cutlass.Float64(0)
        center = vec(0, 0, 0, cutlass.Float64)
        for i in cutlass.range(tid, nv, 256):
            weight = cutlass.Float64(norm(read3(impulse, i)))
            total += weight
            center = center + read3(now, i).to(cutlass.Float64) * weight
        with CouplingWorkspace(self.spec, scratch) as workspace:
            total = sum64(total, workspace)
        if total != 0:
            with (
                CouplingWorkspace(self.spec, scratch) as inner_workspace,
                CouplingWorkspace(
                    self.spec, correction_scratch
                ) as correction_workspace,
            ):
                center = sum3(center, inner_workspace) * (1.0 / total)
                matrix = cute.make_rmem_tensor(
                    cute.make_layout((3, 3)), cutlass.Float64
                )
                matrix.fill(0.0)
                for i in cutlass.range(tid, nv, 256):
                    weight = cutlass.Float64(norm(read3(impulse, i))) / total
                    r = read3(now, i).to(cutlass.Float64) - center
                    for a in cutlass.range_constexpr(3):
                        for b in cutlass.range_constexpr(a, 3):
                            diag = (
                                dot(r, r)
                                if cutlass.const_expr(a == b)
                                else cutlass.Float64(0)
                            )
                            matrix[a, b] += weight * (diag - r[a] * r[b])
                for a in cutlass.range_constexpr(3):
                    for b in cutlass.range_constexpr(a, 3):
                        value = sum64(matrix[a, b], inner_workspace)
                        matrix[b, a], matrix[a, b] = (value, value)
                if tid == 0:
                    mass = cutlass.Float64(1000) * dp * dp * dp * n
                    initial = vec(gx, gy, gz, cutlass.Float64) * (mass * dt)
                    torque = cross(read64(centroid, 0), initial)
                    for k in cutlass.range_constexpr(2, 8):
                        diff = (
                            cutlass.Float64(ledger.load(k))
                            - ledger.load(56 + k)
                            - ledger.load(64 + k)
                        )
                        correction[k - 2] = (
                            initial[k - 2]
                            if cutlass.const_expr(k < 5)
                            else torque[k - 5]
                        ) + diff
                    linear = vec(
                        correction[0], correction[1], correction[2], cutlass.Float64
                    )
                    angular_rhs = vec(
                        correction[3], correction[4], correction[5], cutlass.Float64
                    )
                    angular = inertia_solve(matrix, angular_rhs - cross(center, linear))
                    for k in cutlass.range_constexpr(3):
                        correction[3 + k] = angular[k]
                with correction_workspace.produce_stage() as dst:
                    if tid == 0:
                        for k in cutlass.range_constexpr(6):
                            dst.store(correction[k], k)
                cute.arch.sync_threads()
                with correction_workspace.consume_stage() as src:
                    local = src.as_read_view()
                    linear = vec(
                        local.load(0), local.load(1), local.load(2), cutlass.Float64
                    )
                    angular = vec(
                        local.load(3), local.load(4), local.load(5), cutlass.Float64
                    )
                j, t = (vec(0, 0, 0, cutlass.Float64), vec(0, 0, 0, cutlass.Float64))
                for i in cutlass.range(tid, nv, 256):
                    x = read3(now, i).to(cutlass.Float64)
                    d = (linear + cross(angular, x - center)) * (
                        cutlass.Float64(norm(read3(impulse, i))) / total
                    )
                    fix = d.to(cutlass.Float32)
                    write3(impulse, i, read3(impulse, i) + fix)
                    if coupled != 0:
                        write3(residual, i, read3(residual, i) + fix)
                        write3(guess, i, read3(guess, i) + fix * relaxation)
                    j = j + d
                    t = t + cross(x, d)
                j, t = (sum3(j, inner_workspace), sum3(t, inner_workspace))
                if tid == 0:
                    for k in cutlass.range_constexpr(3):
                        ledger.store(
                            cutlass.Float32(
                                cutlass.Float64(ledger.load(66 + k)) + j[k]
                            ),
                            66 + k,
                        )
                        ledger.store(
                            cutlass.Float32(
                                cutlass.Float64(ledger.load(69 + k)) + t[k]
                            ),
                            69 + k,
                        )
