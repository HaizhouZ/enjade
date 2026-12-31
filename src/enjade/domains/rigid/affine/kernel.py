"""Affine energy and initialization operations."""

from __future__ import annotations

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.math.spec import RealLike
from enjade.backend.views.common import local_arrays
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.core.operators.affine.common import update_affine
from enjade.domains.rigid.affine.common import mass_entry, orthogonality, second_moment
from enjade.domains.rigid.affine.spec import AffineSpec, StateSpec


@aot_kernel("model_affine_energy")
class EnergyKernel(CuteKernel[AffineSpec]):
    @classmethod
    def default_spec(cls) -> AffineSpec:
        return AffineSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="energy",
            tensors=(
                SymbolicTensorSpec(
                    "State",
                    "float32",
                    (
                        SymDim("State0"),
                        SymDim("State1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Target",
                    "float32",
                    (
                        SymDim("Target0"),
                        SymDim("Target1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Parameters",
                    "float32",
                    (
                        SymDim("Parameters0"),
                        SymDim("Parameters1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Energy",
                    "float32",
                    (SymDim("Energy0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Gradient",
                    "float32",
                    (
                        SymDim("Gradient0"),
                        SymDim("Gradient1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Hessian",
                    "float32",
                    (
                        SymDim("Hessian0"),
                        SymDim("Hessian1"),
                        SymDim("Hessian2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Positive",
                    "float32",
                    (
                        SymDim("Positive0"),
                        SymDim("Positive1"),
                        SymDim("Positive2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 31) // 32, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        State: CuteTensorLike,
        Target: CuteTensorLike,
        Parameters: CuteTensorLike,
        Energy: CuteTensorLike,
        Gradient: CuteTensorLike,
        Hessian: CuteTensorLike,
        Positive: CuteTensorLike,
        dt: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(State, mode=[0])
        if n > 0:
            State_view: GMemRead[F32] = GMemRead(State, alignment_bytes=4)
            Target_view: GMemRead[F32] = GMemRead(Target, alignment_bytes=4)
            Parameters_view: GMemRead[F32] = GMemRead(Parameters, alignment_bytes=4)
            Energy_view: GMemWrite[F32] = GMemWrite(Energy, alignment_bytes=4)
            Gradient_view: GMemWrite[F32] = GMemWrite(Gradient, alignment_bytes=4)
            Hessian_view: GMemWrite[F32] = GMemWrite(Hessian, alignment_bytes=4)
            Positive_view: GMemWrite[F32] = GMemWrite(Positive, alignment_bytes=4)
            self.kernel(
                State_view,
                Target_view,
                Parameters_view,
                Energy_view,
                Gradient_view,
                Hessian_view,
                Positive_view,
                cutlass.Float32(dt),
                cute.size(State, mode=[0]),
            ).launch(grid=(cute.ceil_div(n, 32), 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        State: GMemRead[F32],
        Target: GMemRead[F32],
        Parameters: GMemRead[F32],
        Energy: GMemWrite[F32],
        Gradient: GMemWrite[F32],
        Hessian: GMemWrite[F32],
        Positive: GMemWrite[F32],
        dt: Float32,
        state_extent0: Int32,
    ) -> None:
        _block = cute.arch.block_idx()[0]
        body = _block * 32 + cute.arch.thread_idx()[0]
        if body < state_extent0:
            state = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            inertia, moment = local_arrays(2, (3, 3))
            energy = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            gradient = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            exact, positive = local_arrays(2, (12, 12))
            for a in cutlass.range(12):
                state[a] = State.load((body, a))
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    inertia[i, j] = Parameters.load((body, 1 + 3 * i + j))
            second_moment(inertia, moment)
            orthogonality(
                state, Parameters.load((body, 10)), energy, gradient, exact, positive
            )
            for a in cutlass.range(12):
                for b in cutlass.range(12):
                    mass = mass_entry(Parameters.load((body, 0)), moment, a, b) / (
                        dt * dt
                    )
                    delta = cutlass.Float32(State.load((body, b))) - cutlass.Float32(
                        Target.load((body, b))
                    )
                    gradient[a] += mass * delta
                    energy[0] += (
                        0.5 * (state[a] - Target.load((body, a))) * mass * delta
                    )
                    Hessian.store(exact[a, b] + mass, (body, a, b))
                    Positive.store(positive[a, b] + mass, (body, a, b))
                Gradient.store(gradient[a], (body, a))
            Energy.store(energy[0], body)


@aot_kernel("model_affine_initialize_affine")
class InitializeAffineKernel(CuteKernel[AffineSpec]):
    @classmethod
    def default_spec(cls) -> AffineSpec:
        return AffineSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_affine",
            tensors=(
                SymbolicTensorSpec(
                    "initial_pose",
                    "float32",
                    (
                        SymDim("initial_pose0"),
                        SymDim("initial_pose1"),
                        SymDim("initial_pose2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "initial_twist",
                    "float32",
                    (
                        SymDim("initial_twist0"),
                        SymDim("initial_twist1"),
                        SymDim("initial_twist2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "committed",
                    "float32",
                    (
                        SymDim("committed0"),
                        SymDim("committed1"),
                        SymDim("committed2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior",
                    "float32",
                    (
                        SymDim("prior0"),
                        SymDim("prior1"),
                        SymDim("prior2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "anchor",
                    "float32",
                    (
                        SymDim("anchor0"),
                        SymDim("anchor1"),
                        SymDim("anchor2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (
                        SymDim("target0"),
                        SymDim("target1"),
                        SymDim("target2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inertia",
                    "float32",
                    (
                        SymDim("inertia0"),
                        SymDim("inertia1"),
                        SymDim("inertia2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion0"),
                        SymDim("motion1"),
                        SymDim("motion2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (
                        SymDim("velocity0"),
                        SymDim("velocity1"),
                        SymDim("velocity2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "basis",
                    "float32",
                    (
                        SymDim("basis0"),
                        SymDim("basis1"),
                        SymDim("basis2"),
                        SymDim("basis3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factor",
                    "float32",
                    (
                        SymDim("factor0"),
                        SymDim("factor1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ranges",
                    "int32",
                    (SymDim("ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "chunks",
                    "int32",
                    (
                        SymDim("chunks0"),
                        SymDim("chunks1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 31) // 32, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        initial_pose: CuteTensorLike,
        initial_twist: CuteTensorLike,
        committed: CuteTensorLike,
        prior: CuteTensorLike,
        trial: CuteTensorLike,
        anchor: CuteTensorLike,
        target: CuteTensorLike,
        inertia: CuteTensorLike,
        motion: CuteTensorLike,
        velocity: CuteTensorLike,
        basis: CuteTensorLike,
        factor: CuteTensorLike,
        ranges: CuteTensorLike,
        chunks: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(initial_pose, mode=[0]) * cute.size(initial_pose, mode=[1])
        if n > 0:
            initial_pose_view: GMemRead[F32] = GMemRead(initial_pose, alignment_bytes=4)
            initial_twist_view: GMemRead[F32] = GMemRead(
                initial_twist, alignment_bytes=4
            )
            committed_view: GMemWrite[F32] = GMemWrite(committed, alignment_bytes=4)
            prior_view: GMemWrite[F32] = GMemWrite(prior, alignment_bytes=4)
            trial_view: GMemWrite[F32] = GMemWrite(trial, alignment_bytes=4)
            anchor_view: GMemWrite[F32] = GMemWrite(anchor, alignment_bytes=4)
            target_view: GMemWrite[F32] = GMemWrite(target, alignment_bytes=4)
            inertia_view: GMemWrite[F32] = GMemWrite(inertia, alignment_bytes=4)
            motion_view: GMemWrite[F32] = GMemWrite(motion, alignment_bytes=4)
            velocity_view: GMemWrite[F32] = GMemWrite(velocity, alignment_bytes=4)
            basis_view: GMemWrite[F32] = GMemWrite(basis, alignment_bytes=4)
            factor_view: GMemWrite[F32] = GMemWrite(factor, alignment_bytes=4)
            ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
            chunks_view: GMemWrite[I32] = GMemWrite(chunks, alignment_bytes=4)
            self.kernel(
                initial_pose_view,
                initial_twist_view,
                committed_view,
                prior_view,
                trial_view,
                anchor_view,
                target_view,
                inertia_view,
                motion_view,
                velocity_view,
                basis_view,
                factor_view,
                ranges_view,
                chunks_view,
                cute.size(initial_pose, mode=[1]),
                cute.size(initial_pose, mode=[0]),
            ).launch(grid=(cute.ceil_div(n, 32), 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        initial_pose: GMemRead[F32],
        initial_twist: GMemRead[F32],
        committed: GMemWrite[F32],
        prior: GMemWrite[F32],
        trial: GMemWrite[F32],
        anchor: GMemWrite[F32],
        target: GMemWrite[F32],
        inertia: GMemWrite[F32],
        motion: GMemWrite[F32],
        velocity: GMemWrite[F32],
        basis: GMemWrite[F32],
        factor: GMemWrite[F32],
        ranges: GMemRead[I32],
        chunks: GMemWrite[I32],
        initial_pose_extent1: Int32,
        initial_pose_extent0: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        task = block * 32 + cute.arch.thread_idx()[0]
        body_count = initial_pose_extent1
        w, body = (task // body_count, task % body_count)
        if w < initial_pose_extent0:
            q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            A = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            for i in cutlass.range_constexpr(4):
                q[i] = initial_pose.load((w, body, 3 + i))
            quaternion_matrix(q, A)
            for a in cutlass.range_constexpr(12):
                i, column = (a % 3, a // 3 - 1)
                value = (
                    initial_pose.load((w, body, i)) if a < 3 else A[i, max(0, column)]
                )
                committed.store(value, (w, body, a))
                prior.store(value, (w, body, a))
                trial.store(value, (w, body, a))
                anchor.store(value, (w, body, a))
                target.store(value, (w, body, a))
                inertia.store(value, (w, body, a))
                motion.store(0.0, (w, body, a))
                if a < 3:
                    velocity.store(initial_twist.load((w, body, i)), (w, body, a))
                else:
                    j, k = ((i + 1) % 3, (i + 2) % 3)
                    velocity.store(
                        initial_twist.load((w, body, 3 + j)) * A[k, column]
                        - initial_twist.load((w, body, 3 + k)) * A[j, column],
                        (w, body, a),
                    )
            for a in cutlass.range_constexpr(12):
                for b in cutlass.range_constexpr(12):
                    basis.store(cutlass.Float32(a == b), (w, body, a, b))
            factor.store(1.0, (w, body))
            if w == 0:
                for at in cutlass.range(
                    cutlass.Int32(ranges.load(body)),
                    cutlass.Int32(ranges.load(body + 1)),
                    1,
                ):
                    chunks.store(body, (at, 0))
                    chunks.store(at, (at, 1))


@aot_kernel("model_affine_state")
@variants(StateSpec(1), StateSpec(2), StateSpec(3), StateSpec(4))
class StateKernel(CuteKernel[StateSpec]):
    @classmethod
    def default_spec(cls) -> StateSpec:
        return StateSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="state",
            tensors=(
                SymbolicTensorSpec(
                    "committed",
                    "float32",
                    (
                        SymDim("committed0"),
                        SymDim("committed1"),
                        SymDim("committed2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior",
                    "float32",
                    (
                        SymDim("prior0"),
                        SymDim("prior1"),
                        SymDim("prior2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "anchor",
                    "float32",
                    (
                        SymDim("anchor0"),
                        SymDim("anchor1"),
                        SymDim("anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (
                        SymDim("target0"),
                        SymDim("target1"),
                        SymDim("target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (
                        SymDim("velocity0"),
                        SymDim("velocity1"),
                        SymDim("velocity2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inertia",
                    "float32",
                    (
                        SymDim("inertia0"),
                        SymDim("inertia1"),
                        SymDim("inertia2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "force",
                    "float32",
                    (
                        SymDim("force0"),
                        SymDim("force1"),
                        SymDim("force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "parameters",
                    "float32",
                    (
                        SymDim("parameters0"),
                        SymDim("parameters1"),
                        SymDim("parameters2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mode_tensor",
                    "int32",
                    (SymDim("mode_tensor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "basis",
                    "float32",
                    (
                        SymDim("basis0"),
                        SymDim("basis1"),
                        SymDim("basis2"),
                        SymDim("basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factor",
                    "float32",
                    (
                        SymDim("factor0"),
                        SymDim("factor1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion0"),
                        SymDim("motion1"),
                        SymDim("motion2"),
                    ),
                    4,
                    "readwrite",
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
                    "status",
                    "int32",
                    (
                        SymDim("status0"),
                        SymDim("status1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "gravity",
                    "float32",
                    (
                        SymDim("gravity0"),
                        SymDim("gravity1"),
                    ),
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
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 31) // 32, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        committed: CuteTensorLike,
        prior: CuteTensorLike,
        anchor: CuteTensorLike,
        trial: CuteTensorLike,
        target: CuteTensorLike,
        velocity: CuteTensorLike,
        inertia: CuteTensorLike,
        force: CuteTensorLike,
        parameters: CuteTensorLike,
        mode_tensor: CuteTensorLike,
        basis: CuteTensorLike,
        factor: CuteTensorLike,
        motion: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        status: CuteTensorLike,
        gravity: CuteTensorLike,
        displacement: CuteTensorLike,
        diagnostic: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(trial, mode=[0]) * cute.size(trial, mode=[1])
        if n > 0:
            committed_view: GMemReadWrite[F32] = GMemReadWrite(
                committed, alignment_bytes=4
            )
            prior_view: GMemReadWrite[F32] = GMemReadWrite(prior, alignment_bytes=4)
            anchor_view: GMemReadWrite[F32] = GMemReadWrite(anchor, alignment_bytes=4)
            trial_view: GMemReadWrite[F32] = GMemReadWrite(trial, alignment_bytes=4)
            target_view: GMemRead[F32] = GMemRead(target, alignment_bytes=4)
            velocity_view: GMemReadWrite[F32] = GMemReadWrite(
                velocity, alignment_bytes=4
            )
            inertia_view: GMemWrite[F32] = GMemWrite(inertia, alignment_bytes=4)
            force_view: GMemRead[F32] = GMemRead(force, alignment_bytes=4)
            parameters_view: GMemRead[F32] = GMemRead(parameters, alignment_bytes=4)
            mode_tensor_view: GMemRead[I32] = GMemRead(mode_tensor, alignment_bytes=4)
            basis_view: GMemRead[F32] = GMemRead(basis, alignment_bytes=4)
            factor_view: GMemReadWrite[F32] = GMemReadWrite(factor, alignment_bytes=4)
            motion_view: GMemReadWrite[F32] = GMemReadWrite(motion, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
            gravity_view: GMemRead[F32] = GMemRead(gravity, alignment_bytes=4)
            displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
            diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
            self.kernel(
                committed_view,
                prior_view,
                anchor_view,
                trial_view,
                target_view,
                velocity_view,
                inertia_view,
                force_view,
                parameters_view,
                mode_tensor_view,
                basis_view,
                factor_view,
                motion_view,
                integers_view,
                scalars_view,
                status_view,
                gravity_view,
                displacement_view,
                diagnostic_view,
                cute.size(trial, mode=[0]),
                cute.size(trial, mode=[1]),
            ).launch(grid=(cute.ceil_div(n, 32), 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        committed: GMemReadWrite[F32],
        prior: GMemReadWrite[F32],
        anchor: GMemReadWrite[F32],
        trial: GMemReadWrite[F32],
        target: GMemRead[F32],
        velocity: GMemReadWrite[F32],
        inertia: GMemWrite[F32],
        force: GMemRead[F32],
        parameters: GMemRead[F32],
        mode_tensor: GMemRead[I32],
        basis: GMemRead[F32],
        factor: GMemReadWrite[F32],
        motion: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        status: GMemRead[I32],
        gravity: GMemRead[F32],
        displacement: GMemRead[F32],
        diagnostic: GMemRead[I32],
        trial_extent0: Int32,
        trial_extent1: Int32,
    ) -> None:
        task = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
        body_count = trial_extent1
        world, body = (task // body_count, task % body_count)
        if world < trial_extent0:
            update_affine(
                self.spec.mode,
                world,
                body,
                committed,
                prior,
                anchor,
                trial,
                target,
                velocity,
                inertia,
                force,
                parameters,
                mode_tensor,
                basis,
                factor,
                motion,
                integers,
                scalars,
                status,
                gravity,
                displacement,
                diagnostic,
            )
