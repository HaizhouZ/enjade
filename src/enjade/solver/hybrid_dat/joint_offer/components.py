"""Own the shared offer scratch and its atomic updates."""

from cutlass.cute import Float, Float32, Int32, Int64, Integer, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.common import block_any
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import binary_bound
from enjade.solver.hybrid_dat.joint_offer.spec import OfferSpec


class FactorMinimum(KernelComponent[OfferSpec]):
    def __init__(
        self,
        spec: OfferSpec,
        view: GMemReadWrite[F32],
        pointer: Pointer,
        world_stride: Int64,
        vertex_stride: Int64,
    ) -> None:
        super().__init__(spec, view, pointer, world_stride, vertex_stride)
        self.pointer, self.world_stride, self.vertex_stride = (
            pointer,
            world_stride,
            vertex_stride,
        )

    @cute.jit
    def offer(self, world: Int32, vertex: Int32, value: float | Float) -> None:
        cute.arch.atomic_fmin(
            self.pointer + world * self.world_stride + vertex * self.vertex_stride,
            cutlass.Float32(value),
        )


class OfferCache(KernelComponent[OfferSpec]):
    """Per-lane classification and per-block reverse-index storage."""

    def __init__(
        self,
        spec: OfferSpec,
        records: CuteTensorLike,
        limits: CuteTensorLike,
        keys: Addressable,
        heads: Addressable,
    ) -> None:
        super().__init__(spec, records, limits, keys, heads)
        self.records, self.limits, self.keys, self.heads = records, limits, keys, heads

    @cute.jit
    def record(self, index: int | Integer) -> Int32:
        return self.records[index]

    @cute.jit
    def set_record(self, value: Int32, index: int | Integer) -> None:
        records = self.records
        records[index] = value

    @cute.jit
    def limit(self) -> Float32:
        return self.limits[0]

    @cute.jit
    def set_limit(self, value: Float32) -> None:
        limits = self.limits
        limits[0] = value


class OfferScratch(KernelComponent[OfferSpec]):
    """CTA-owned caps, snapshots, rejection flag and reverse hash index."""

    def __init__(
        self,
        spec: OfferSpec,
        caps: Addressable,
        frozen: Addressable,
        reject: Addressable,
        keys: Addressable,
        heads: Addressable,
    ) -> None:
        super().__init__(spec, caps, frozen, reject, keys, heads)
        self.caps, self.frozen, self.reject, self.keys, self.heads = (
            caps,
            frozen,
            reject,
            keys,
            heads,
        )

    @cute.jit
    def cap(self, index: int | Integer) -> Float32:
        return self.caps[index]

    @cute.jit
    def set_cap(self, value: float | Float32, index: int | Integer) -> None:
        caps = self.caps
        caps[index] = value

    @cute.jit
    def min_cap(self, index: int | Integer, value: float | Float) -> None:
        cute.arch.atomic_fmin(self.caps.iterator + index, cutlass.Float32(value))

    @cute.jit
    def frozen_value(self, index: int | Integer) -> Float32:
        return self.frozen[index]

    @cute.jit
    def set_frozen(self, value: float | Float32, index: int | Integer) -> None:
        frozen = self.frozen
        frozen[index] = value

    @cute.jit
    def rejected(self) -> Int32:
        return self.reject[0]

    @cute.jit
    def set_rejected(self, value: Int32) -> None:
        reject = self.reject
        reject[0] = value

    @cute.jit
    def reject_row(self) -> None:
        cute.arch.atomic_or(self.reject.iterator, cutlass.Int32(1))

    @cute.jit
    def head(self, index: int | Integer) -> Int32:
        return self.heads[index]

    @cute.jit
    def set_head(self, value: int | Int32, index: int | Integer) -> None:
        heads = self.heads
        heads[index] = value

    @cute.jit
    def exchange_head(self, index: int | Integer, value: Int32) -> Int32:
        return cute.arch.atomic_exch(self.heads.iterator + index, value)

    @cute.jit
    def key(self, index: int | Integer) -> Int32:
        return self.keys[index]

    @cute.jit
    def set_key(self, value: Int32, index: int | Integer) -> None:
        keys = self.keys
        keys[index] = value

    @cute.jit
    def propagate_caps(
        self,
        previous: GMemRead[F32],
        world: Int32,
        lane: Int32,
        nq: Int32,
        nnz: Int32,
        positives: Int32,
        pos: Int32,
        neg: Int32,
        a: Float32,
        b: Float32,
        rhs: Float32,
    ) -> None:
        sweep, changing = cutlass.Int32(0), cutlass.Boolean(True)
        while sweep < nq and changing:
            contracted = cutlass.Boolean(False)
            if lane < nq:
                self.set_frozen(self.cap(lane), lane)
            cute.arch.sync_threads()
            if nnz <= 2 and positives == 1 and (sweep == 0 or b > 0):
                limit = binary_bound(a, b, rhs, self.frozen_value(neg))
                if limit < self.frozen_value(pos):
                    proposed = max(limit, previous.load((world, pos)))
                    contracted = proposed < self.frozen_value(pos)
                    self.min_cap(pos, cutlass.Float32(proposed))
            changing = block_any(contracted)
            sweep += 1


class PackedHeaders(KernelComponent[OfferSpec]):
    """Borrow the original flat per-world header layout."""

    def __init__(
        self,
        spec: OfferSpec,
        declared: GMemRead[I32],
        pointer: Pointer,
        worlds: Int32,
        width: Int32,
    ) -> None:
        packed = cute.make_tensor(
            pointer, cute.make_layout((worlds, width), stride=(width, 1))
        )
        view: GMemRead[I32] = GMemRead(packed, alignment_bytes=4)
        super().__init__(spec, declared, view)
        self.view = view
