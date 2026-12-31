"""Publish conservative joint steps and convergence flags."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.joint_commit.spec import CommitSpec


class RunningFlags(KernelComponent[CommitSpec]):
    def __init__(
        self,
        spec: CommitSpec,
        view: GMemReadWrite[I32],
        pointer: Pointer,
        stride: Int64,
    ) -> None:
        super().__init__(spec, view, pointer, stride)
        self.pointer, self.stride = pointer, stride

    @cute.jit
    def mark(self, world: Int32) -> None:
        cute.arch.atomic_or(self.pointer + world * self.stride, cutlass.Int32(1))


class JointCommit(KernelComponent[CommitSpec]):
    def __init__(
        self,
        spec: CommitSpec,
        Bound: GMemRead[F32],
        Budget: GMemWrite[F32],
        JointNext: GMemRead[F32],
        JointPrevious: GMemReadWrite[F32],
        Raw: GMemRead[F32],
        Rows: GMemRead[I32],
        Scale: GMemRead[F32],
        Soft: GMemRead[F32],
        SoftId: GMemRead[I32],
        Work: GMemReadWrite[I32],
        candidates_I: GMemRead[I32],
        integration_factors: GMemWrite[F32],
        integration_scalars: GMemRead[F32],
        integration_status: GMemReadWrite[I32],
        iteration_Caps: GMemRead[F32],
        running: GMemRead[I32],
        accepted_soft: GMemReadWrite[F32],
        factors: GMemRead[F32],
        next_flags: RunningFlags,
        flags: StatusFlags[OwnerSpec],
        soft_count: Int32,
    ) -> None:
        super().__init__(
            spec,
            Bound,
            Budget,
            JointNext,
            JointPrevious,
            Raw,
            Rows,
            Scale,
            Soft,
            SoftId,
            Work,
            candidates_I,
            integration_factors,
            integration_scalars,
            integration_status,
            iteration_Caps,
            running,
            accepted_soft,
            factors,
            next_flags,
            flags,
            soft_count,
        )
        self.Bound = Bound
        self.Budget = Budget
        self.JointNext = JointNext
        self.JointPrevious = JointPrevious
        self.Raw = Raw
        self.Rows = Rows
        self.Scale = Scale
        self.Soft = Soft
        self.SoftId = SoftId
        self.Work = Work
        self.candidates_I = candidates_I
        self.integration_factors = integration_factors
        self.integration_scalars = integration_scalars
        self.integration_status = integration_status
        self.iteration_Caps = iteration_Caps
        self.running = running
        self.accepted_soft = accepted_soft
        self.factors = factors
        self.next_flags, self.flags, self.soft_count = next_flags, flags, soft_count

    @cute.jit
    def apply(self, nq: Int32, jobs: Int32) -> None:
        Bound = self.Bound
        Budget = self.Budget
        JointNext = self.JointNext
        JointPrevious = self.JointPrevious
        Raw = self.Raw
        Rows = self.Rows
        Scale = self.Scale
        Soft = self.Soft
        SoftId = self.SoftId
        Work = self.Work
        candidates_I = self.candidates_I
        integration_factors = self.integration_factors
        integration_scalars = self.integration_scalars
        integration_status = self.integration_status
        iteration_Caps = self.iteration_Caps
        running = self.running
        accepted_soft = self.accepted_soft
        factors = self.factors
        block, w = cute.arch.block_idx()[0:2]
        if cutlass.Int32(running.load(w)) != 0 and integration_status.load((w, 2)) == 0:
            lane = cute.arch.thread_idx()[0]
            changed, failed = (cutlass.Boolean(False), cutlass.Boolean(False))
            for tile in cutlass.range(
                cute.ceil_div(cutlass.Int32(Rows.load(w)), self.spec.width * jobs)
            ):
                r = (tile * jobs + block) * self.spec.width + lane
                if r < cutlass.Int32(Rows.load(w)):
                    acc = cutlass.Float32(-cutlass.Float32(Bound.load((w, r))))
                    upper = cutlass.Float32(-cutlass.Float32(Bound.load((w, r))))
                    closing, used = (cutlass.Float32(0), cutlass.Float32(0))
                    for slot in cutlass.range_constexpr(2):
                        j = min(SoftId.load((w, r, slot)), nq - 1)
                        coefficient = Raw.load((w, r >> 5, joint_tile_slot(slot, r)))
                        fraction_j = (
                            JointNext.load((w, j)) if nq > 0 else cutlass.Float32(0)
                        )
                        positive = max(0.0, coefficient)
                        closing += positive
                        used = cute.math.fma(positive, fraction_j, used)
                        acc = cute.math.fma(coefficient, fraction_j, acc)
                        upper = cute.math.fma(
                            coefficient,
                            fraction_j,
                            upper,
                            rounding=cute.math.RoundingMode.UP,
                        )
                    next_budget = cutlass.Float32(cutlass.Float32(Bound.load((w, r))))
                    for h in cutlass.range_constexpr(2):
                        if cutlass.Float32(Soft.load((w, r, h))) != 0:
                            value = factors.load((w, SoftId.load((w, r, h)) - nq))
                            acc = cute.math.fma(
                                cutlass.Float32(Soft.load((w, r, h))), value, acc
                            )
                            upper = cute.math.fma(
                                cutlass.Float32(Soft.load((w, r, h))),
                                value,
                                upper,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            if cutlass.Float32(Soft.load((w, r, h))) < 0:
                                next_budget -= (
                                    cutlass.Float32(Soft.load((w, r, h))) * value
                                )
                    if Soft.load((w, r, 0)) > 0 or Soft.load((w, r, 1)) > 0:
                        closing_active = closing > 0
                        if closing_active:
                            fraction = used / closing
                            for h in cutlass.range_constexpr(2):
                                if Soft.load((w, r, h)) > 0:
                                    accepted = factors.load(
                                        (w, SoftId.load((w, r, h)) - nq)
                                    )
                                    next_budget = cute.math.fma(
                                        Soft.load((w, r, h)),
                                        fraction - accepted,
                                        next_budget,
                                    )
                    next_budget *= Scale.load((w, r, 0))
                    Budget.store(next_budget, (w, r))
                    allowance = 8e-07 * cutlass.Float32(
                        integration_scalars.load(
                            (w, candidates_I.load((w, Field.length_scale)))
                        )
                    )
                    if (
                        not cute.math.isfinite(acc)
                        or not cute.math.isfinite(allowance)
                        or (not cute.math.isfinite(next_budget))
                    ):
                        failed = cutlass.Boolean(True)
                    elif not cute.math.isfinite(upper) or upper > allowance:
                        hi = cutlass.Float32(-cutlass.Float32(Bound.load((w, r))))
                        correction = cutlass.Float32(0)
                        finite = cutlass.Boolean(True)
                        for slot in cutlass.range(4):
                            coefficient = cutlass.Float32(0)
                            term_value = cutlass.Float32(0)
                            if slot < 2:
                                j = min(SoftId.load((w, r, slot)), nq - 1)
                                coefficient = cutlass.Float32(
                                    Raw.load((w, r >> 5, joint_tile_slot(slot, r)))
                                )
                                term_value = (
                                    JointNext.load((w, j))
                                    if nq > 0
                                    else cutlass.Float32(0)
                                )
                            else:
                                h = slot - 2
                                coefficient = cutlass.Float32(Soft.load((w, r, h)))
                                if coefficient != 0:
                                    term_value = factors.load(
                                        (w, SoftId.load((w, r, h)) - nq)
                                    )
                            product = cute.math.mul(coefficient, term_value)
                            product_error = cute.math.fma(
                                coefficient,
                                term_value,
                                -product,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            total = cute.math.add(hi, product)
                            z = cute.math.add(total, -hi)
                            e1 = cute.math.add(hi, -cute.math.add(total, -z))
                            e2 = cute.math.add(product, -z)
                            addition_error = cute.math.add(e1, e2)
                            correction = cute.math.add(
                                cute.math.add(
                                    correction,
                                    product_error,
                                    rounding=cute.math.RoundingMode.UP,
                                ),
                                addition_error,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            hi = total
                            finite = (
                                finite
                                and cute.math.isfinite(hi)
                                and cute.math.isfinite(correction)
                            )
                        certified_upper = cute.math.add(
                            hi, correction, rounding=cute.math.RoundingMode.UP
                        )
                        if (
                            not finite
                            or not cute.math.isfinite(certified_upper)
                            or certified_upper > allowance
                        ):
                            failed = cutlass.Boolean(True)
            for tile in cutlass.range(
                cute.ceil_div(self.soft_count, self.spec.width * jobs)
            ):
                v = (tile * jobs + block) * self.spec.width + lane
                if v < self.soft_count:
                    if (
                        abs(
                            cutlass.Float32(factors.load((w, v)))
                            - cutlass.Float32(accepted_soft.load((w, v)))
                        )
                        >= 1e-12
                    ):
                        changed = cutlass.Boolean(True)
                    integration_factors.store(
                        cutlass.Float32(factors.load((w, v))), (w, v)
                    )
                    accepted_soft.store(iteration_Caps.load((w, v)), (w, v))
            if block == 0 and lane < nq:
                value = cutlass.Float32(JointNext.load((w, lane)))
                if (
                    not cute.math.isfinite(value)
                    or value < cutlass.Float32(JointPrevious.load((w, lane))) - 1e-10
                    or value > 1 + 1e-10
                ):
                    failed = cutlass.Boolean(True)
                if abs(value - cutlass.Float32(JointPrevious.load((w, lane)))) >= 1e-12:
                    changed = cutlass.Boolean(True)
                JointPrevious.store(value, (w, lane))
            changes = cute.arch.vote_ballot_sync(changed)
            errors = cute.arch.vote_ballot_sync(failed)
            if lane % 32 == 0:
                if changes != 0:
                    self.next_flags.mark(w)
                if errors != 0:
                    self.flags.set(w, cutlass.Int32(32))
            if lane == 0:
                block_active = block == 0
                if block_active:
                    Work.store(cutlass.Int32(Work.load((w, 0))) + 1, (w, 0))
                    if cutlass.Int32(Work.load((w, 3))) != 0:
                        self.flags.set(w, cutlass.Int32(32))
