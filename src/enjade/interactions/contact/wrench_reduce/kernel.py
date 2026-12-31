"""Reduce mesh and plane contact slots into per-body wrenches."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.interactions.contact.wrench_reduce.components import WrenchAccumulator
from enjade.interactions.contact.wrench_reduce.spec import WrenchSpec


@aot_kernel("contact_wrench_reduce_contacts")
class ReduceContactsKernel(CuteKernel[WrenchSpec]):
    @classmethod
    def default_spec(cls) -> WrenchSpec:
        return WrenchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="reduce_contacts",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"), SymDim("ids1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (SymDim("weights0"), SymDim("weights1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "state",
                    "float32",
                    (SymDim("state0"), SymDim("state1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owners",
                    "int32",
                    (SymDim("owners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (SymDim("positions0"), SymDim("positions1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "active",
                    "int32",
                    (SymDim("active0"), SymDim("active1")),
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
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "planes",
                    "float32",
                    (SymDim("planes0"), SymDim("planes1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assignment",
                    "int32",
                    (SymDim("assignment0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "origins",
                    "float32",
                    (SymDim("origins0"), SymDim("origins1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "wrench",
                    "float32",
                    (SymDim("wrench0"), SymDim("wrench1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "count",
                    "int32",
                    (SymDim("count0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "position",
                    "float32",
                    (SymDim("position0"), SymDim("position1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, bodies: int) -> LaunchConfig:
        assert bodies > 0
        return LaunchConfig(grid=(bodies, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        control: CuteTensorLike,
        ids: CuteTensorLike,
        weights: CuteTensorLike,
        state: CuteTensorLike,
        owners: CuteTensorLike,
        positions: CuteTensorLike,
        active: CuteTensorLike,
        plane_state: CuteTensorLike,
        planes: CuteTensorLike,
        assignment: CuteTensorLike,
        origins: CuteTensorLike,
        wrench: CuteTensorLike,
        count: CuteTensorLike,
        position: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        state_view: GMemRead[F32] = GMemRead(state, alignment_bytes=4)
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        plane_state_view: GMemRead[F32] = GMemRead(plane_state, alignment_bytes=4)
        planes_view: GMemRead[F32] = GMemRead(planes, alignment_bytes=4)
        assignment_view: GMemRead[I32] = GMemRead(assignment, alignment_bytes=4)
        origins_view: GMemRead[F32] = GMemRead(origins, alignment_bytes=4)
        wrench_view: GMemWrite[F32] = GMemWrite(wrench, alignment_bytes=4)
        count_view: GMemWrite[I32] = GMemWrite(count, alignment_bytes=4)
        position_view: GMemWrite[F32] = GMemWrite(position, alignment_bytes=4)
        self.kernel(
            rows_view,
            control_view,
            ids_view,
            weights_view,
            state_view,
            owners_view,
            positions_view,
            active_view,
            plane_state_view,
            planes_view,
            assignment_view,
            origins_view,
            wrench_view,
            count_view,
            position_view,
            cute.size(positions, mode=[0]),
            cute.size(state, mode=[0]),
            cute.size(active, mode=[0]),
        ).launch(
            grid=(cute.size(origins, mode=[0]), 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        rows: GMemRead[I32],
        control: GMemRead[I32],
        ids: GMemRead[I32],
        weights: GMemRead[F32],
        state: GMemRead[F32],
        owners: GMemRead[I32],
        positions: GMemRead[F32],
        active: GMemRead[I32],
        plane_state: GMemRead[F32],
        planes: GMemRead[F32],
        assignment: GMemRead[I32],
        origins: GMemRead[F32],
        wrench: GMemWrite[F32],
        count: GMemWrite[I32],
        position: GMemWrite[F32],
        positions_extent0: Int32,
        state_extent0: Int32,
        active_extent0: Int32,
    ) -> None:
        add = WrenchAccumulator(self.spec, positions, origins)
        body = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        vertices = positions_extent0
        capacity = state_extent0
        (total,) = local_arrays(1, (9,))
        force, mid = local_arrays(2)
        total.fill(0.0)
        hits = cutlass.Int32(0)
        for i in cutlass.range(lane, min(control.load(1), capacity), 32):
            slot = rows.load(i)
            if slot >= 0 and slot < capacity:
                mid.fill(0.0)
                hit = cutlass.Boolean(False)
                for h in cutlass.range_constexpr(4):
                    v, weight = (ids.load((h, slot)), weights.load((h, slot)))
                    if v >= 0 and v < vertices and (weight != 0.0):
                        for k in cutlass.range_constexpr(3):
                            mid[k] += 0.5 * abs(weight) * positions.load((v, k))
                        if owners.load(v) >= 0:
                            body_active = assignment.load(owners.load(v)) == body
                            if body_active:
                                for k in cutlass.range_constexpr(3):
                                    force[k] = weight * state.load((slot, k))
                                add.add(total, body, v, force)
                                hit = True
                if hit:
                    hits += 1
                    for k in cutlass.range_constexpr(3):
                        total[k + 6] += mid[k]
        for p in cutlass.range(active_extent0):
            for v in cutlass.range(lane, vertices, 32):
                if active.load((p, v)) != 0 and owners.load(v) >= 0:
                    body_active = assignment.load(owners.load(v)) == body
                    if body_active:
                        gap = -planes.load((p, 3))
                        for k in cutlass.range_constexpr(3):
                            gap += positions.load((v, k)) * planes.load((p, k))
                            force[k] = plane_state.load((p, v, k))
                        add.add(total, body, v, force)
                        hits += 1
                        for k in cutlass.range_constexpr(3):
                            total[k + 6] += positions.load(
                                (v, k)
                            ) - 0.5 * gap * planes.load((p, k))
        hits = cute.arch.warp_reduction_sum(hits)
        for k in cutlass.range_constexpr(9):
            total[k] = cute.arch.warp_reduction_sum(total[k])
        if lane == 0:
            count.store(hits, body)
            for k in cutlass.range_constexpr(6):
                wrench.store(total[k], (body, k))
            for k in cutlass.range_constexpr(3):
                position.store(total[k + 6] / max(hits, 1), (body, k))
