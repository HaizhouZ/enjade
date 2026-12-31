"""Flag non-finite vertex positions or velocities."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.solver.vertex.health.components import HealthFlags
from enjade.solver.vertex.health.spec import HealthSpec


@aot_kernel("solver_vertex_health")
class HealthKernel(CuteKernel[HealthSpec]):
    @classmethod
    def default_spec(cls) -> HealthSpec:
        return HealthSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_vertex_health_256",
            tensors=(
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (SymDim("pos0"), SymDim("pos1"), SymDim("pos2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_velocity",
                    "float32",
                    (SymDim("vel0"), SymDim("vel1"), SymDim("vel2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, vertices: int, worlds: int) -> LaunchConfig:
        assert vertices > 0 and worlds > 0
        return LaunchConfig(
            grid=((vertices + 255) // 256, worlds, 1), block=(256, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        arg_integration_positions: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_velocity: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        pos: GMemRead[F32] = GMemRead(arg_integration_positions, alignment_bytes=4)
        status: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        vel: GMemRead[F32] = GMemRead(arg_integration_velocity, alignment_bytes=4)
        flags = HealthFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int32(cute.get(arg_integration_status.stride, mode=[0])),
            cutlass.Int32(cute.get(arg_integration_status.stride, mode=[1])),
        )
        self.kernel(
            pos,
            status,
            vel,
            flags,
            cutlass.Int32(cute.size(arg_integration_positions, mode=[1])),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_integration_positions, mode=[1]), 256),
                cute.size(arg_integration_positions, mode=[0]),
                1,
            ),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        positions: GMemRead[F32],
        status: GMemReadWrite[I32],
        velocity: GMemRead[F32],
        flags: HealthFlags,
        vertices: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        world = cute.arch.block_idx()[1]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 256, cute.arch.block_dim()[0]
        ):
            vertex = block * 256 + lane
            if vertex < vertices:
                for axis in cutlass.range_constexpr(3):
                    if not abs(
                        cutlass.Float32(positions.load((world, vertex, axis)))
                    ) < cutlass.Float32(float("inf")) or not abs(
                        cutlass.Float32(velocity.load((world, vertex, axis)))
                    ) < cutlass.Float32(float("inf")):
                        flags.mark(world)
