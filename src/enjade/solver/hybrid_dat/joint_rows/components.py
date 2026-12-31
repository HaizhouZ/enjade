"""Atomic row reservation and bounded sparse row publication."""

from cutlass.cute import Float32, Int32, Int64, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.joint_rows.spec import JointRowsSpec


class RowCounter(KernelComponent[JointRowsSpec]):
    def __init__(
        self,
        spec: JointRowsSpec,
        rows: GMemReadWrite[I32],
        address: Pointer,
        stride: Int64,
    ) -> None:
        super().__init__(spec, rows, address, stride)
        self.address, self.stride = address, stride

    @cute.jit
    def reserve(self, world: Int32) -> Int32:
        return cute.arch.atomic_add(
            self.address + world * self.stride, cutlass.Int32(1)
        )


class JointRowWriter(KernelComponent[JointRowsSpec]):
    def __init__(
        self,
        spec: JointRowsSpec,
        bound: GMemWrite[F32],
        budget: GMemWrite[F32],
        local: GMemWrite[F32],
        raw: GMemWrite[F32],
        scale: GMemWrite[F32],
        soft: GMemWrite[F32],
        soft_id: GMemWrite[I32],
        headers: GMemRead[I32],
        scalars: GMemRead[F32],
        capacity: Int32,
        counter: RowCounter,
        flags: StatusFlags[OwnerSpec],
    ) -> None:
        super().__init__(
            spec,
            bound,
            budget,
            local,
            raw,
            scale,
            soft,
            soft_id,
            headers,
            scalars,
            capacity,
            counter,
            flags,
        )
        self.bound, self.budget, self.local, self.raw, self.scale = (
            bound,
            budget,
            local,
            raw,
            scale,
        )
        self.soft, self.soft_id, self.headers, self.scalars = (
            soft,
            soft_id,
            headers,
            scalars,
        )
        self.capacity, self.counter, self.flags = capacity, counter, flags

    @cute.jit
    def store_pair(
        self,
        ids: CuteTensorLike,
        values: CuteTensorLike,
        bound: Float32,
        world: Int32,
        nq: Int32,
        terminal: Int32,
        kind: int | Int32 = 0,
        key: int | Int32 = 0,
    ) -> None:
        push = self.scalars.load(
            (world, self.headers.load((world, Field.dat_bound_push)))
        )
        limit = max(
            0.0, cute.math.add(bound, -push, rounding=cute.math.RoundingMode.DOWN)
        )
        if terminal != 1:
            if ids[0] == ids[1] and ids[0] < nq:
                values[0] += values[1]
                values[1] = 0.0
            if ids[0] > ids[1]:
                ids[0], ids[1] = ids[1], ids[0]
                values[0], values[1] = values[1], values[0]
        closing = max(values[0], 0.0) + max(values[1], 0.0)
        if closing > limit:
            row = self.counter.reserve(world)
            if row < self.capacity:
                self.bound.store(limit, (world, row))
                for h in cutlass.range_constexpr(2):
                    self.soft_id.store(ids[h], (world, row, h))
                    self.soft.store(values[h], (world, row, h))
                if terminal != 1:
                    joint = cutlass.Float32(0)
                    for h in cutlass.range_constexpr(2):
                        if ids[h] < nq:
                            joint += max(values[h], 0.0)
                    theta = joint / closing
                    norm = cutlass.Float32(1e-30)
                    for h in cutlass.range_constexpr(2):
                        raw = values[h] if ids[h] < nq else cutlass.Float32(0)
                        self.raw.store(raw, (world, row >> 5, joint_tile_slot(h, row)))
                        if ids[h] < nq:
                            self.soft.store(0.0, (world, row, h))
                        values[h] = max(raw, 0.0) - theta * max(-raw, 0.0)
                        norm = max(norm, abs(values[h]))
                    for h in cutlass.range_constexpr(2):
                        self.local.store(
                            values[h] / norm, (world, row >> 5, joint_tile_slot(h, row))
                        )
                    factor = theta / norm
                    self.scale.store(factor, (world, row, 0))
                    self.scale.store(closing, (world, row, 1))
                    self.budget.store(factor * limit, (world, row))
                    if terminal == 2:
                        self.soft.store(
                            cutlass.Int32(kind).bitcast(cutlass.Float32),
                            (world, row, 0),
                        )
                        self.soft.store(
                            cutlass.Int32(key).bitcast(cutlass.Float32), (world, row, 1)
                        )
            else:
                self.flags.set(world, cutlass.Int32(1))
