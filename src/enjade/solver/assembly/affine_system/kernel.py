"""Affine assembly launchers."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import sym_index
from enjade.core.fields.spec import Field
from enjade.solver.assembly.affine_system.common import (
    contact_partial,
    invert_body,
    strain_entry,
)
from enjade.solver.assembly.affine_system.components import (
    AffineDiagnostic,
    JointPartials,
)
from enjade.solver.assembly.affine_system.spec import AffineSpec
from enjade.solver.assembly.affine_system.workspace import AffineWorkspace


@aot_kernel("assembly_bsr_affine_complete")
class CompleteKernel(CuteKernel[AffineSpec]):
    @classmethod
    def default_spec(cls) -> AffineSpec:
        return AffineSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_affine_complete",
            tensors=(
                SymbolicTensorSpec(
                    "mode_tensor",
                    "int32",
                    (SymDim("mode_tensor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "basis_out",
                    "float32",
                    (
                        SymDim("basis_out0"),
                        SymDim("basis_out1"),
                        SymDim("basis_out2"),
                        SymDim("basis_out3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (
                        SymDim("rhs0"),
                        SymDim("rhs1"),
                        SymDim("rhs2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagonal",
                    "float32",
                    (
                        SymDim("diagonal0"),
                        SymDim("diagonal1"),
                        SymDim("diagonal2"),
                        SymDim("diagonal3"),
                        SymDim("diagonal4"),
                        SymDim("diagonal5"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                        SymDim("inverse2"),
                        SymDim("inverse3"),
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
                    "partial",
                    "float32",
                    (
                        SymDim("partial0"),
                        SymDim("partial1"),
                        SymDim("partial2"),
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and bodies > 0
        return LaunchConfig(grid=(worlds * bodies, 1, 1), block=(160, 1, 1))

    @cute.jit
    def launch(
        self,
        mode_tensor: CuteTensorLike,
        basis_out: CuteTensorLike,
        rhs: CuteTensorLike,
        diagonal: CuteTensorLike,
        inverse: CuteTensorLike,
        ranges: CuteTensorLike,
        partial: CuteTensorLike,
        diagnostic: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        worlds, bodies = cute.size(basis_out, mode=[0]), cute.size(basis_out, mode=[1])
        mode_tensor_view: GMemRead[I32] = GMemRead(mode_tensor, alignment_bytes=4)
        basis_out_view: GMemRead[F32] = GMemRead(basis_out, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        diagonal_view: GMemReadWrite[F32] = GMemReadWrite(diagonal, alignment_bytes=4)
        inverse_view: GMemWrite[F32] = GMemWrite(inverse, alignment_bytes=4)
        ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
        partial_view: GMemRead[F32] = GMemRead(partial, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        flags = AffineDiagnostic(
            self.spec,
            diagnostic.iterator,
            cutlass.Int32(cute.get(diagnostic.stride, mode=[0])),
        )
        if worlds > 0 and bodies > 0:
            self.kernel(
                mode_tensor_view,
                basis_out_view,
                rhs_view,
                diagonal_view,
                inverse_view,
                ranges_view,
                partial_view,
                diagnostic_view,
                flags,
                worlds,
                bodies,
            ).launch(grid=(worlds * bodies, 1, 1), block=(160, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mode_tensor: GMemRead[I32],
        basis_out: GMemRead[F32],
        rhs: GMemReadWrite[F32],
        diagonal: GMemReadWrite[F32],
        inverse: GMemWrite[F32],
        ranges: GMemRead[I32],
        partial: GMemRead[F32],
        diagnostic: GMemReadWrite[I32],
        flags: AffineDiagnostic,
        worlds: Int32,
        bodies: Int32,
    ) -> None:
        body = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        owner, world = body % bodies, body // bodies
        active = body < worlds * bodies and mode_tensor.load(owner) == 0
        alloc = cutlass.utils.SmemAllocator()
        basis = alloc.allocate_tensor(cutlass.Float32, cute.make_layout((12, 12)), 4)
        external = alloc.allocate_tensor(cutlass.Float32, cute.make_layout((12, 12)), 4)
        product = alloc.allocate_tensor(cutlass.Float32, cute.make_layout((12, 12)), 4)
        force = alloc.allocate_tensor(cutlass.Float32, cute.make_layout((12,)), 4)
        factor = alloc.allocate_tensor(cutlass.Float32, cute.make_layout((12, 12)), 4)
        with (
            AffineWorkspace(self.spec, basis) as basis_ws,
            AffineWorkspace(self.spec, external) as external_ws,
            AffineWorkspace(self.spec, product) as product_ws,
            AffineWorkspace(self.spec, force) as force_ws,
            AffineWorkspace(self.spec, factor) as factor_ws,
        ):
            with (
                basis_ws.produce_stage() as basis_dst,
                external_ws.produce_stage() as external_dst,
                force_ws.produce_stage() as force_dst,
            ):
                if active and thread < 144:
                    row, column = thread // 12, thread % 12
                    channel = cutlass.Int32(12 + sym_index(row, column, 12))
                    external_dst.store(
                        contact_partial(ranges, partial, owner, world, channel),
                        (row, column),
                    )
                    basis_dst.store(
                        basis_out.load((world, owner, row, column)), (row, column)
                    )
                if active and thread < 12:
                    force_dst.store(
                        contact_partial(ranges, partial, owner, world, thread), thread
                    )
            cute.arch.sync_threads()
            with basis_ws.consume_stage() as basis_src:
                with (
                    external_ws.consume_stage() as external_src,
                    product_ws.produce_stage() as product_dst,
                ):
                    if active and thread < 144:
                        row, column = thread // 12, thread % 12
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(12):
                            value += external_src.as_read_view().load(
                                (row, k)
                            ) * basis_src.as_read_view().load((k, column))
                        product_dst.store(value, (row, column))
                cute.arch.sync_threads()
                with (
                    product_ws.consume_stage() as product_src,
                    force_ws.consume_stage() as force_src,
                    factor_ws.produce_stage() as factor_dst,
                ):
                    if active and thread < 12:
                        value = rhs.load((world, owner, thread))
                        for k in cutlass.range_constexpr(12):
                            value += basis_src.as_read_view().load(
                                (k, thread)
                            ) * force_src.as_read_view().load(k)
                        rhs.store(value, (world, owner, thread))
                    if active and thread < 144:
                        row, column = thread // 12, thread % 12
                        address = (
                            world,
                            owner,
                            row // 3,
                            column // 3,
                            row % 3,
                            column % 3,
                        )
                        value = diagonal.load(address)
                        for k in cutlass.range_constexpr(12):
                            value += basis_src.as_read_view().load(
                                (k, row)
                            ) * product_src.as_read_view().load((k, column))
                        diagonal.store(value, address)
                        factor_dst.store(value, (row, column))
            cute.arch.sync_threads()
            with factor_ws.consume_stage() as factor_src:
                if active and thread < 32:
                    invert_body(
                        factor_src.as_read_view(), inverse, flags, owner, world, thread
                    )


@aot_kernel("assembly_bsr_affine_bulk")
@variants(AffineSpec(False), AffineSpec(True))
class BulkKernel(CuteKernel[AffineSpec]):
    @classmethod
    def default_spec(cls) -> AffineSpec:
        return AffineSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_affine_bulk",
            tensors=(
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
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
                    "inertia",
                    "float32",
                    (
                        SymDim("inertia0"),
                        SymDim("inertia1"),
                        SymDim("inertia2"),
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
                    "basis_out",
                    "float32",
                    (
                        SymDim("basis_out0"),
                        SymDim("basis_out1"),
                        SymDim("basis_out2"),
                        SymDim("basis_out3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (
                        SymDim("rhs0"),
                        SymDim("rhs1"),
                        SymDim("rhs2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagonal",
                    "float32",
                    (
                        SymDim("diagonal0"),
                        SymDim("diagonal1"),
                        SymDim("diagonal2"),
                        SymDim("diagonal3"),
                        SymDim("diagonal4"),
                        SymDim("diagonal5"),
                    ),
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
                        SymDim("inverse2"),
                        SymDim("inverse3"),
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
                    "partial",
                    "float32",
                    (
                        SymDim("partial0"),
                        SymDim("partial1"),
                        SymDim("partial2"),
                    ),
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
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "readwrite",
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
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_partial",
                    "float32",
                    (
                        SymDim("joint_partial0"),
                        SymDim("joint_partial1"),
                        SymDim("joint_partial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "bulk_diagonal",
                    "float32",
                    (
                        SymDim("bulk_diagonal0"),
                        SymDim("bulk_diagonal1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and bodies > 0
        return LaunchConfig(grid=((worlds * bodies + 3) // 4, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        trial: CuteTensorLike,
        parameters: CuteTensorLike,
        inertia: CuteTensorLike,
        mode_tensor: CuteTensorLike,
        basis_out: CuteTensorLike,
        rhs: CuteTensorLike,
        diagonal: CuteTensorLike,
        inverse: CuteTensorLike,
        ranges: CuteTensorLike,
        partial: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        diagnostic: Addressable,
        displacement: CuteTensorLike,
        joint_offsets: CuteTensorLike | None,
        joint_entries: CuteTensorLike | None,
        joint_partial: CuteTensorLike | None,
        bulk_diagonal: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds, bodies = cute.size(trial, mode=[0]), cute.size(trial, mode=[1])
        solve_nodes = cute.size(displacement, mode=[0])
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        parameters_view: GMemRead[F32] = GMemRead(parameters, alignment_bytes=4)
        inertia_view: GMemRead[F32] = GMemRead(inertia, alignment_bytes=4)
        mode_tensor_view: GMemRead[I32] = GMemRead(mode_tensor, alignment_bytes=4)
        basis_out_view: GMemWrite[F32] = GMemWrite(basis_out, alignment_bytes=4)
        rhs_view: GMemWrite[F32] = GMemWrite(rhs, alignment_bytes=4)
        diagonal_view: GMemWrite[F32] = GMemWrite(diagonal, alignment_bytes=4)
        inverse_view: GMemWrite[F32] = GMemWrite(inverse, alignment_bytes=4)
        ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
        partial_view: GMemRead[F32] = GMemRead(partial, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
        joint_offsets_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert joint_offsets is not None
            joint_offsets_view = GMemRead(joint_offsets, alignment_bytes=4)
        joint_entries_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert joint_entries is not None
            joint_entries_view = GMemRead(joint_entries, alignment_bytes=4)
        joint_partial_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert joint_partial is not None
            joint_partial_view = GMemRead(joint_partial, alignment_bytes=4)
        bulk_diagonal_view: GMemWrite[F32] = GMemWrite(bulk_diagonal, alignment_bytes=4)
        flags = AffineDiagnostic(
            self.spec,
            diagnostic.iterator,
            cutlass.Int32(cute.get(diagnostic.stride, mode=[0])),
        )
        joints = JointPartials(
            self.spec, joint_offsets_view, joint_entries_view, joint_partial_view
        )
        if worlds > 0 and bodies > 0:
            self.kernel(
                trial_view,
                parameters_view,
                inertia_view,
                mode_tensor_view,
                basis_out_view,
                rhs_view,
                diagonal_view,
                inverse_view,
                ranges_view,
                partial_view,
                integers_view,
                scalars_view,
                diagnostic_view,
                displacement_view,
                joints,
                bulk_diagonal_view,
                flags,
                worlds,
                bodies,
                solve_nodes,
            ).launch(
                grid=(cute.ceil_div(worlds * bodies, 4), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        trial: GMemRead[F32],
        parameters: GMemRead[F32],
        inertia: GMemRead[F32],
        mode_tensor: GMemRead[I32],
        basis_out: GMemWrite[F32],
        rhs: GMemWrite[F32],
        diagonal: GMemWrite[F32],
        inverse: GMemWrite[F32],
        ranges: GMemRead[I32],
        partial: GMemRead[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        diagnostic: GMemReadWrite[I32],
        displacement: GMemRead[F32],
        joints: JointPartials,
        bulk_diagonal: GMemWrite[F32],
        flags: AffineDiagnostic,
        worlds: Int32,
        bodies: Int32,
        solve_nodes: Int32,
    ) -> None:
        thread = cute.arch.thread_idx()[0]
        warp, lane = thread // 32, thread % 32
        body = 4 * cute.arch.block_idx()[0] + warp
        valid = body < worlds * bodies
        owner, world = body % bodies, body // bodies
        active = cutlass.Boolean(False)
        if valid:
            active = mode_tensor.load(owner) == 0
        dt = scalars.load((0, integers.load((0, Field.dt))))
        alloc = cutlass.utils.SmemAllocator()
        a = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)), 4
        )
        moment = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)), 4
        )
        c = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)), 4
        )
        inverse_a = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)), 4
        )
        basis = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)), 4
        )
        external = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)), 4
        )
        product = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)), 4
        )
        force = alloc.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4, 12), order=(1, 0)), 4
        )
        with (
            AffineWorkspace(self.spec, a) as a_ws,
            AffineWorkspace(self.spec, moment) as moment_ws,
            AffineWorkspace(self.spec, c) as c_ws,
            AffineWorkspace(self.spec, inverse_a) as inverse_ws,
            AffineWorkspace(self.spec, basis) as basis_ws,
            AffineWorkspace(self.spec, external) as external_ws,
            AffineWorkspace(self.spec, product) as product_ws,
            AffineWorkspace(self.spec, force) as force_ws,
        ):
            force_value = cutlass.Float32(0)
            with (
                a_ws.produce_stage() as a_dst,
                moment_ws.produce_stage() as moment_dst,
                external_ws.produce_stage() as external_dst,
            ):
                if active:
                    if cutlass.const_expr(self.spec.has_joints) and lane < 12:
                        force_value = joints.sum(owner, world, lane)
                    for tile in cutlass.range(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            value = cutlass.Float32(0)
                            if cutlass.const_expr(self.spec.has_joints):
                                channel = cutlass.Int32(12 + sym_index(row, column, 12))
                                value = joints.sum(owner, world, channel)
                            external_dst.store(value, (warp, row, column))
                    if lane < 9:
                        i, j = lane // 3, lane % 3
                        a_dst.store(
                            trial.load((world, owner, 3 + 3 * j + i)), (warp, i, j)
                        )
                        trace = (
                            parameters.load((world, owner, 1))
                            + parameters.load((world, owner, 5))
                            + parameters.load((world, owner, 9))
                        )
                        moment_dst.store(
                            0.5 * trace * cutlass.Float32(i == j)
                            - parameters.load((world, owner, 1 + 3 * i + j)),
                            (warp, i, j),
                        )
            cute.arch.sync_warp()
            with a_ws.consume_stage() as a_src, moment_ws.consume_stage() as moment_src:
                with (
                    c_ws.produce_stage() as c_dst,
                    inverse_ws.produce_stage() as inverse_dst,
                    force_ws.produce_stage() as force_dst,
                ):
                    if active:
                        if lane < 9:
                            i, j = lane // 3, lane % 3
                            cc = -cutlass.Float32(i == j)
                            determinant = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                cc += a_src.as_read_view().load(
                                    (warp, k, i)
                                ) * a_src.as_read_view().load((warp, k, j))
                                u, v = (k + 1) % 3, (k + 2) % 3
                                determinant += a_src.as_read_view().load(
                                    (warp, 0, k)
                                ) * (
                                    a_src.as_read_view().load((warp, 1, u))
                                    * a_src.as_read_view().load((warp, 2, v))
                                    - a_src.as_read_view().load((warp, 1, v))
                                    * a_src.as_read_view().load((warp, 2, u))
                                )
                            c_dst.store(cc, (warp, i, j))
                            if lane == 0 and determinant <= 1e-12:
                                flags.mark(cutlass.Int32(0), cutlass.Int32(2))
                            aa, bb, cc2, dd = (
                                (j + 1) % 3,
                                (j + 2) % 3,
                                (i + 1) % 3,
                                (i + 2) % 3,
                            )
                            value = (
                                a_src.as_read_view().load((warp, aa, cc2))
                                * a_src.as_read_view().load((warp, bb, dd))
                                - a_src.as_read_view().load((warp, aa, dd))
                                * a_src.as_read_view().load((warp, bb, cc2))
                            ) / max(determinant, 1e-30)
                            inverse_dst.store(value, (warp, i, j))
                        if lane < 12:
                            aa, i = lane // 3, lane % 3
                            gradient = cutlass.Float32(0)
                            if aa == 0:
                                gradient = (
                                    parameters.load((world, owner, 0))
                                    * (
                                        trial.load((world, owner, i))
                                        - inertia.load((world, owner, i))
                                    )
                                    / (dt * dt)
                                )
                            else:
                                for j in cutlass.range_constexpr(3):
                                    gradient += (
                                        moment_src.as_read_view().load(
                                            (warp, aa - 1, j)
                                        )
                                        * (
                                            trial.load((world, owner, 3 + 3 * j + i))
                                            - inertia.load(
                                                (world, owner, 3 + 3 * j + i)
                                            )
                                        )
                                        / (dt * dt)
                                    )
                            force_dst.store(force_value - gradient, (warp, lane))
                cute.arch.sync_warp()
                with (
                    inverse_ws.consume_stage() as inverse_src,
                    basis_ws.produce_stage() as basis_dst,
                ):
                    if active:
                        for tile in cutlass.range(5):
                            entry = 32 * tile + lane
                            if entry < 144:
                                row, column = entry // 12, entry % 12
                                i, j = row % 3, row // 3 - 1
                                value = cutlass.Float32(0)
                                if row < 3:
                                    value = cutlass.Float32(row == column)
                                elif column >= 3 and column < 6:
                                    if column - 3 == (i + 1) % 3:
                                        value = a_src.as_read_view().load(
                                            (warp, (i + 2) % 3, j)
                                        )
                                    elif column - 3 == (i + 2) % 3:
                                        value = -a_src.as_read_view().load(
                                            (warp, (i + 1) % 3, j)
                                        )
                                elif column >= 6:
                                    for k in cutlass.range_constexpr(3):
                                        value += inverse_src.as_read_view().load(
                                            (warp, k, i)
                                        ) * strain_entry(
                                            column - 6, cutlass.Int32(k), j
                                        )
                                basis_dst.store(value, (warp, row, column))
                                basis_out.store(value, (world, owner, row, column))
                cute.arch.sync_warp()
                with basis_ws.consume_stage() as basis_src:
                    with (
                        external_ws.consume_stage() as external_src,
                        product_ws.produce_stage() as product_dst,
                    ):
                        if active:
                            for tile in cutlass.range(5):
                                entry = 32 * tile + lane
                                if entry < 144:
                                    row, column = entry // 12, entry % 12
                                    value = cutlass.Float32(0)
                                    for k in cutlass.range_constexpr(12):
                                        aa, bb = row // 3, k // 3
                                        mass = cutlass.Float32(0)
                                        if row % 3 == k % 3:
                                            if aa == 0 and bb == 0:
                                                mass = parameters.load(
                                                    (world, owner, 0)
                                                ) / (dt * dt)
                                            elif aa > 0 and bb > 0:
                                                mass = moment_src.as_read_view().load(
                                                    (warp, aa - 1, bb - 1)
                                                ) / (dt * dt)
                                        value += (
                                            mass
                                            + external_src.as_read_view().load(
                                                (warp, row, k)
                                            )
                                        ) * basis_src.as_read_view().load(
                                            (warp, k, column)
                                        )
                                    product_dst.store(value, (warp, row, column))
                    cute.arch.sync_warp()
                    with (
                        product_ws.consume_stage() as product_src,
                        c_ws.consume_stage() as c_src,
                        force_ws.consume_stage() as force_src,
                    ):
                        if active:
                            stiffness = parameters.load((world, owner, 10))
                            if lane < 12:
                                value = cutlass.Float32(0)
                                for k in cutlass.range_constexpr(12):
                                    value += basis_src.as_read_view().load(
                                        (warp, k, lane)
                                    ) * force_src.as_read_view().load((warp, k))
                                if lane >= 6:
                                    for i in cutlass.range_constexpr(3):
                                        for j in cutlass.range_constexpr(3):
                                            value -= (
                                                4.0
                                                * stiffness
                                                * c_src.as_read_view().load(
                                                    (warp, i, j)
                                                )
                                                * strain_entry(
                                                    cutlass.Int32(lane - 6),
                                                    cutlass.Int32(i),
                                                    cutlass.Int32(j),
                                                )
                                            )
                                rhs.store(value, (world, owner, lane))
                            for tile in cutlass.range(5):
                                entry = 32 * tile + lane
                                if entry < 144:
                                    row, column = entry // 12, entry % 12
                                    value = cutlass.Float32(0)
                                    for k in cutlass.range_constexpr(12):
                                        value += basis_src.as_read_view().load(
                                            (warp, k, row)
                                        ) * product_src.as_read_view().load(
                                            (warp, k, column)
                                        )
                                    if row == column and row >= 6:
                                        value += 8.0 * stiffness
                                    diagonal.store(
                                        value,
                                        (
                                            world,
                                            owner,
                                            row // 3,
                                            column // 3,
                                            row % 3,
                                            column % 3,
                                        ),
                                    )
                                    if row == column:
                                        if value <= 0 or not cute.math.isfinite(value):
                                            flags.mark(world, cutlass.Int32(1))
                                        bulk_diagonal.store(
                                            value,
                                            (
                                                world,
                                                3 * (solve_nodes - 4 * bodies)
                                                + 12 * owner
                                                + row,
                                            ),
                                        )
        if valid and not active:
            if lane < 12:
                rhs.store(0.0, (world, owner, lane))
                bulk_diagonal.store(
                    0.0, (world, 3 * (solve_nodes - 4 * bodies) + 12 * owner + lane)
                )
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    diagonal.store(
                        0.0, (world, owner, row // 3, column // 3, row % 3, column % 3)
                    )
                    inverse.store(0.0, (owner, row, column, world))
                    basis_out.store(
                        cutlass.Float32(row == column), (world, owner, row, column)
                    )
