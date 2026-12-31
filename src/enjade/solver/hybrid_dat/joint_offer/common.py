"""Conservative block-local and distributed point offers."""

from cutlass.cute import Boolean, Int32
from kCuteDSL.core import GMemRead, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.device.common import block_any
from enjade.backend.math.common import binary_bound, eliminate_pair
from enjade.core.fields.spec import Field
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.core.geometry.simplex.common import pair_fraction
from enjade.solver.hybrid_dat.joint_offer.components import (
    FactorMinimum,
    OfferCache,
    OfferScratch,
)
from enjade.solver.hybrid_dat.joint_offer.spec import BLOCK_THREADS, OfferSpec


class JointOffer(KernelComponent[OfferSpec]):
    def __init__(
        self,
        spec: OfferSpec,
        Bound: GMemRead[F32],
        Budget: GMemRead[F32],
        JointNext: GMemWrite[F32],
        JointPrevious: GMemRead[F32],
        Local: GMemRead[F32],
        Raw: GMemRead[F32],
        Rows: GMemRead[I32],
        Scale: GMemRead[F32],
        Soft: GMemRead[F32],
        SoftId: GMemRead[I32],
        candidates_Active: GMemRead[I32],
        candidates_ActiveCount: GMemRead[I32],
        candidates_Coefficients: GMemRead[F32],
        candidates_I: GMemRead[I32],
        integration_scalars: GMemRead[F32],
        integration_status: GMemRead[I32],
        running: GMemRead[I32],
        next_running: GMemWrite[I32],
        accepted_soft: GMemRead[F32],
        factor_min: FactorMinimum,
    ) -> None:
        super().__init__(
            spec,
            Bound,
            Budget,
            JointNext,
            JointPrevious,
            Local,
            Raw,
            Rows,
            Scale,
            Soft,
            SoftId,
            candidates_Active,
            candidates_ActiveCount,
            candidates_Coefficients,
            candidates_I,
            integration_scalars,
            integration_status,
            running,
            next_running,
            accepted_soft,
            factor_min,
        )
        self.Bound = Bound
        self.Budget = Budget
        self.JointNext = JointNext
        self.JointPrevious = JointPrevious
        self.Local = Local
        self.Raw = Raw
        self.Rows = Rows
        self.Scale = Scale
        self.Soft = Soft
        self.SoftId = SoftId
        self.candidates_Active = candidates_Active
        self.candidates_ActiveCount = candidates_ActiveCount
        self.candidates_Coefficients = candidates_Coefficients
        self.candidates_I = candidates_I
        self.integration_scalars = integration_scalars
        self.integration_status = integration_status
        self.running = running
        self.next_running = next_running
        self.accepted_soft = accepted_soft
        self.factor_min = factor_min

    @cute.jit
    def run(self, nq: Int32, jobs: Int32, cache: OfferCache, initial: Boolean) -> None:
        Bound = self.Bound
        Budget = self.Budget
        JointNext = self.JointNext
        JointPrevious = self.JointPrevious
        Local = self.Local
        Raw = self.Raw
        Rows = self.Rows
        Scale = self.Scale
        Soft = self.Soft
        SoftId = self.SoftId
        candidates_Active = self.candidates_Active
        candidates_ActiveCount = self.candidates_ActiveCount
        candidates_Coefficients = self.candidates_Coefficients
        candidates_I = self.candidates_I
        integration_scalars = self.integration_scalars
        integration_status = self.integration_status
        running = self.running
        next_running = self.next_running
        accepted_soft = self.accepted_soft
        factor_min = self.factor_min
        block, w = cute.arch.block_idx()[0:2]
        enabled = (
            cutlass.Int32(running.load(w)) != 0 and integration_status.load((w, 2)) == 0
        )
        if block == 0 and cute.arch.thread_idx()[0] == 0:
            next_running.store(0, w)
        if enabled:
            if block == 0 and (not self.spec.points_only) and (nq > 0):
                lane = cutlass.Int32(cute.arch.thread_idx()[0])
                mem = cutlass.utils.SmemAllocator()
                caps = mem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 4)
                frozen = mem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((64,)), 4
                )
                reject = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
                scratch = OfferScratch(
                    self.spec, caps, frozen, reject, cache.keys, cache.heads
                )
                if lane < nq:
                    scratch.set_cap(1.0, lane)
                if lane == 0:
                    scratch.set_rejected(cutlass.Int32(Rows.load(w) > BLOCK_THREADS))
                cute.arch.sync_threads()
                if Rows.load(w) <= BLOCK_THREADS and Rows.load(w) > 0:
                    pos, neg = (cutlass.Int32(0), cutlass.Int32(0))
                    a, b, rhs = (
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                    )
                    nnz = cutlass.Int32(0)
                    positives = cutlass.Int32(0)
                    down = cute.math.RoundingMode.DOWN
                    up = cute.math.RoundingMode.UP
                    if lane < Rows.load(w):
                        rhs = Budget.load((w, lane))
                    classify = cutlass.Boolean(True)
                    if cutlass.const_expr(self.spec.cached):
                        classify = initial
                    if classify:
                        if lane < Rows.load(w):
                            for slot in cutlass.range_constexpr(2):
                                j = cutlass.Int32(
                                    min(SoftId.load((w, lane, slot)), nq - 1)
                                )
                                c = cutlass.Float32(
                                    Local.load(
                                        (w, lane >> 5, joint_tile_slot(slot, lane))
                                    )
                                )
                                if c > 0:
                                    if positives == 1:
                                        neg, b = (pos, a)
                                    positives = cutlass.Int32(positives + 1)
                                    pos, a = (j, c)
                                if c < 0:
                                    neg, b = (j, -c)
                                if c != 0:
                                    nnz = cutlass.Int32(nnz + 1)
                        if cutlass.const_expr(self.spec.cached):
                            cache.set_record(
                                pos | neg << 6 | nnz << 12 | positives << 19, 0
                            )
                            cache.set_record(a.bitcast(cutlass.Int32), 1)
                            cache.set_record(b.bitcast(cutlass.Int32), 2)
                    elif cutlass.const_expr(self.spec.cached):
                        code = cutlass.Int32(cache.record(0))
                        pos, neg = (
                            cutlass.Int32(code & 63),
                            cutlass.Int32((code >> 6) & 63),
                        )
                        nnz, positives = (
                            cutlass.Int32((code >> 12) & 127),
                            cutlass.Int32(code >> 19),
                        )
                        a, b = (
                            cutlass.Float32(
                                cutlass.Int32(cache.record(1)).bitcast(cutlass.Float32)
                            ),
                            cutlass.Float32(
                                cutlass.Int32(cache.record(2)).bitcast(cutlass.Float32)
                            ),
                        )
                    if cutlass.const_expr(not self.spec.points_only):
                        paired = nnz == 2 and positives == 1
                        shared = nnz == 2 and positives == 2
                        lo, hi = (min(pos, neg), max(pos, neg))
                        bucket = hi * 67 + lo & 255
                        shared_key = nq * nq + hi * nq + lo
                        build = cutlass.Boolean(True)
                        if cutlass.const_expr(self.spec.cached):
                            build = initial
                        if build:
                            for i in cutlass.range(lane, 256, cute.arch.block_dim()[0]):
                                scratch.set_head(-1, i)
                            cute.arch.sync_threads()
                            if paired or shared:
                                key = pos * nq + neg if paired else shared_key
                                prev = scratch.exchange_head(
                                    bucket, cutlass.Int32(lane)
                                )
                                scratch.set_key(key << 11 | prev + 1, lane)
                            cute.arch.sync_threads()
                        if paired:
                            reuse = cutlass.Boolean(False)
                            fixed = cutlass.Boolean(False)
                            limit = cutlass.Float64(1)
                            if cutlass.const_expr(self.spec.cached):
                                initial_active = not initial
                                if initial_active:
                                    limit = cutlass.Float64(cache.limit())
                                    reuse = limit >= 0
                                    fixed = (
                                        Soft.load((w, lane, 0)) == 0
                                        and Soft.load((w, lane, 1)) == 0
                                    )
                            if not reuse:
                                limit = cutlass.Float64(1)
                                other = cutlass.Int32(scratch.head(bucket))
                                while other >= 0:
                                    entry = scratch.key(other)
                                    match = entry >> 11
                                    if match == neg * nq + pos or match == shared_key:
                                        if cutlass.const_expr(self.spec.cached):
                                            fixed = (
                                                fixed
                                                and Soft.load((w, other, 0)) == 0
                                                and (Soft.load((w, other, 1)) == 0)
                                            )
                                        first, second = (
                                            cutlass.Int32(neg > pos),
                                            cutlass.Int32(pos > neg),
                                        )
                                        c = cutlass.Float64(
                                            Local.load(
                                                (
                                                    w,
                                                    other >> 5,
                                                    joint_tile_slot(first, other),
                                                )
                                            )
                                        )
                                        d = -cutlass.Float64(
                                            Local.load(
                                                (
                                                    w,
                                                    other >> 5,
                                                    joint_tile_slot(second, other),
                                                )
                                            )
                                        )
                                        limit = min(
                                            limit,
                                            eliminate_pair(
                                                cutlass.Float64(a),
                                                cutlass.Float64(b),
                                                cutlass.Float64(rhs),
                                                c,
                                                d,
                                                cutlass.Float64(
                                                    Budget.load((w, other))
                                                ),
                                                True,
                                            ),
                                        )
                                    other = (entry & 2047) - 1
                                if cutlass.const_expr(self.spec.cached):
                                    cache.set_limit(
                                        cutlass.Float32(limit)
                                        if fixed and limit >= 0
                                        else cutlass.Float32(-1)
                                    )
                            if limit < 1:
                                scratch.min_cap(
                                    pos,
                                    max(
                                        JointPrevious.load((w, pos)),
                                        cutlass.Float32(limit),
                                    ),
                                )
                        cute.arch.sync_threads()
                    scratch.propagate_caps(
                        JointPrevious,
                        w,
                        cutlass.Int32(lane),
                        nq,
                        cutlass.Int32(nnz),
                        cutlass.Int32(positives),
                        pos,
                        neg,
                        a,
                        b,
                        rhs,
                    )
                    if cutlass.const_expr(not self.spec.points_only):
                        if lane < nq:
                            scratch.set_frozen(scratch.cap(lane), lane)
                        cute.arch.sync_threads()
                        changed = cutlass.Boolean(False)
                        if nnz == 2 and positives == 2:
                            x, y = (pos, neg) if a <= b else (neg, pos)
                            low, high = (min(a, b), max(a, b))
                            ycap = max(
                                JointPrevious.load((w, y)),
                                binary_bound(high, -low, rhs, scratch.frozen_value(x)),
                            )
                            if ycap < scratch.frozen_value(y):
                                scratch.min_cap(y, ycap)
                                changed = cutlass.Boolean(True)
                            xcap = max(
                                JointPrevious.load((w, x)),
                                binary_bound(
                                    low, -high, rhs, JointPrevious.load((w, y))
                                ),
                            )
                            if xcap < scratch.frozen_value(x):
                                scratch.min_cap(x, xcap)
                                changed = cutlass.Boolean(True)
                        if block_any(changed):
                            scratch.propagate_caps(
                                JointPrevious,
                                w,
                                cutlass.Int32(lane),
                                nq,
                                cutlass.Int32(nnz),
                                cutlass.Int32(positives),
                                pos,
                                neg,
                                a,
                                b,
                                rhs,
                            )
                    if lane < Rows.load(w):
                        residual = -rhs
                        if nnz <= 2 and positives == 1:
                            budget = cute.math.fma(
                                b, scratch.cap(neg), rhs, rounding=down
                            )
                            residual = cute.math.fma(
                                a, scratch.cap(pos), -budget, rounding=up
                            )
                        else:
                            for slot in cutlass.range_constexpr(2):
                                j = cutlass.Int32(
                                    min(SoftId.load((w, lane, slot)), nq - 1)
                                )
                                residual = cute.math.fma(
                                    Local.load(
                                        (w, lane >> 5, joint_tile_slot(slot, lane))
                                    ),
                                    scratch.cap(j),
                                    residual,
                                    rounding=up,
                                )
                        if not residual <= 0:
                            scratch.reject_row()
                    cute.arch.sync_threads()
                if scratch.rejected() != 0:
                    if lane < nq:
                        scratch.set_frozen(JointPrevious.load((w, lane)), lane)
                        scratch.set_cap(1.0, lane)
                    cute.arch.sync_threads()
                    for row in cutlass.range(lane, Rows.load(w), BLOCK_THREADS):
                        slack = cutlass.Float32(Budget.load((w, row)))
                        demand = cutlass.Float32(0)
                        for slot in cutlass.range_constexpr(2):
                            j = min(SoftId.load((w, row, slot)), nq - 1)
                            c = cutlass.Float32(
                                Local.load((w, row >> 5, joint_tile_slot(slot, row)))
                            )
                            slack = cute.math.fma(
                                -c,
                                scratch.frozen_value(j),
                                slack,
                                rounding=cute.math.RoundingMode.DOWN,
                            )
                            remaining = cute.math.add(
                                1.0,
                                -scratch.frozen_value(j),
                                rounding=cute.math.RoundingMode.UP,
                            )
                            demand = cute.math.fma(
                                max(c, 0.0),
                                remaining,
                                demand,
                                rounding=cute.math.RoundingMode.UP,
                            )
                        if demand > 0 and slack < demand:
                            step = cute.math.div(
                                max(slack, 0.0),
                                demand,
                                rounding=cute.math.RoundingMode.DOWN,
                            )
                            for slot in cutlass.range_constexpr(2):
                                j = min(SoftId.load((w, row, slot)), nq - 1)
                                if (
                                    Local.load(
                                        (w, row >> 5, joint_tile_slot(slot, row))
                                    )
                                    > 0
                                ):
                                    room = cute.math.add(
                                        1.0,
                                        -scratch.frozen_value(j),
                                        rounding=cute.math.RoundingMode.DOWN,
                                    )
                                    limit = cute.math.fma(
                                        step,
                                        room,
                                        scratch.frozen_value(j),
                                        rounding=cute.math.RoundingMode.DOWN,
                                    )
                                    scratch.min_cap(j, limit)
                    cute.arch.sync_threads()
                if lane < nq:
                    JointNext.store(scratch.cap(lane), (w, lane))
            if block != 0:
                ns = candidates_I.load((w, Field.soft_vertex_count))
                for tile in cutlass.range(
                    cute.ceil_div(candidates_ActiveCount.load(w), BLOCK_THREADS * jobs)
                ):
                    entry = (
                        tile * jobs + block - 1
                    ) * BLOCK_THREADS + cute.arch.thread_idx()[0]
                    if entry < candidates_ActiveCount.load(w):
                        e = cutlass.Int32(candidates_Active.load((w, entry)))
                        start = candidates_I.load((w, Field.dat_candidates)) + 5 * e
                        kind = candidates_I.load((w, start))
                        for h in cutlass.range(4):
                            if kind != 0 or h < 3:
                                a = 0 if kind == 0 else h // 2
                                b = min(h + 1, 3) if kind == 0 else 2 + h % 2
                                va, vb = (
                                    candidates_I.load((w, start + 1 + a)),
                                    candidates_I.load((w, start + 1 + b)),
                                )
                                if va < ns and vb < ns:
                                    ca, cb = (
                                        cutlass.Float32(
                                            candidates_Coefficients.load((w, e, 4 + a))
                                        ),
                                        cutlass.Float32(
                                            candidates_Coefficients.load((w, e, 4 + b))
                                        ),
                                    )
                                    za, zb = (
                                        accepted_soft.load((w, va)),
                                        accepted_soft.load((w, vb)),
                                    )
                                    safe = pair_fraction(
                                        ca,
                                        cb,
                                        candidates_Coefficients.load((w, e, h)),
                                        za,
                                        zb,
                                        integration_scalars.load(
                                            (w, candidates_I.load((w, Field.dat_gamma)))
                                        ),
                                    )
                                    for endpoint in cutlass.range_constexpr(2):
                                        v, c = (va, ca) if endpoint == 0 else (vb, cb)
                                        if c < 0:
                                            limit = safe
                                            if ca < 0 and cb < 0 and (za != zb):
                                                old = za if endpoint == 0 else zb
                                                other = zb if endpoint == 0 else za
                                                weight = -cb if endpoint == 0 else -ca
                                                down = cute.math.RoundingMode.DOWN
                                                budget = cute.math.mul(
                                                    integration_scalars.load(
                                                        (
                                                            w,
                                                            candidates_I.load(
                                                                (w, Field.dat_gamma)
                                                            ),
                                                        )
                                                    ),
                                                    candidates_Coefficients.load(
                                                        (w, e, h)
                                                    ),
                                                    rounding=down,
                                                )
                                                budget = cute.math.fma(
                                                    weight,
                                                    cute.math.add(
                                                        old, -other, rounding=down
                                                    ),
                                                    budget,
                                                    rounding=down,
                                                )
                                                closing = cute.math.add(
                                                    -ca,
                                                    -cb,
                                                    rounding=cute.math.RoundingMode.UP,
                                                )
                                                limit = max(
                                                    old,
                                                    cute.math.div(
                                                        budget, closing, rounding=down
                                                    ),
                                                )
                                            if limit < 1:
                                                factor_min.offer(w, v, limit)
                for tile in cutlass.range(
                    cute.ceil_div(cutlass.Int32(Rows.load(w)), BLOCK_THREADS * jobs)
                ):
                    r = (
                        tile * jobs + block - 1
                    ) * BLOCK_THREADS + cute.arch.thread_idx()[0]
                    if r < cutlass.Int32(Rows.load(w)):
                        soft_active = (
                            cutlass.Float32(Soft.load((w, r, 0))) > 0
                            or cutlass.Float32(Soft.load((w, r, 1))) > 0
                        )
                        if soft_active:
                            for h in cutlass.range_constexpr(2):
                                if Soft.load((w, r, h)) > 0:
                                    v = cutlass.Int32(SoftId.load((w, r, h)) - nq)
                                    old = cutlass.Float32(accepted_soft.load((w, v)))
                                    budget = cutlass.Float32(Bound.load((w, r)))
                                    down = cute.math.RoundingMode.DOWN
                                    for slot in cutlass.range_constexpr(2):
                                        j = min(SoftId.load((w, r, slot)), nq - 1)
                                        c = cutlass.Float32(
                                            Raw.load(
                                                (w, r >> 5, joint_tile_slot(slot, r))
                                            )
                                        )
                                        z = (
                                            cutlass.Float32(JointPrevious.load((w, j)))
                                            if nq > 0
                                            else cutlass.Float32(0)
                                        )
                                        delta = (
                                            cute.math.add(old, -z, rounding=down)
                                            if c > 0
                                            else z
                                        )
                                        budget = cute.math.fma(
                                            abs(c), delta, budget, rounding=down
                                        )
                                    for k in cutlass.range_constexpr(2):
                                        if k != h and Soft.load((w, r, k)) != 0:
                                            c = cutlass.Float32(Soft.load((w, r, k)))
                                            z = cutlass.Float32(
                                                accepted_soft.load(
                                                    (w, SoftId.load((w, r, k)) - nq)
                                                )
                                            )
                                            delta = (
                                                cute.math.add(old, -z, rounding=down)
                                                if c > 0
                                                else z
                                            )
                                            budget = cute.math.fma(
                                                abs(c), delta, budget, rounding=down
                                            )
                                    limit = min(
                                        1.0,
                                        cute.math.div(
                                            budget, Scale.load((w, r, 1)), rounding=down
                                        ),
                                    )
                                    factor_min.offer(w, v, max(old, limit))
