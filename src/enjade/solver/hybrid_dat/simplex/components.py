"""Borrowed inverse banks, keyed by local basis columns."""

from cutlass.cute import Boolean, Int32, Integer, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, KernelComponent
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, F64, I32, U32

from enjade.backend.device.spec import Addressable
from enjade.solver.hybrid_dat.simplex.spec import SimplexSpec


class SubsetInverse(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        dimension: Integer,
        shared_columns: Integer,
        slot: Addressable,
        original: Addressable,
        offset: Addressable,
        resident: Addressable,
        overflow: Addressable,
        has_offset: Boolean,
    ) -> None:
        super().__init__(
            spec,
            dimension,
            shared_columns,
            slot,
            original,
            offset,
            resident,
            overflow,
            has_offset,
        )
        self.dimension = dimension
        self.shared_columns = shared_columns
        self.slot = slot
        self.original = original
        self.offset = offset
        self.resident = resident
        self.overflow = overflow
        self.has_offset = has_offset


class SpatialGroups(KernelComponent[SimplexSpec]):
    def __init__(self, spec: SimplexSpec, header: Addressable) -> None:
        super().__init__(spec, header)
        self.header = header


class SpatialRows(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        parent: Addressable,
        group: Addressable,
        index: Addressable,
        widths: Addressable,
        counts: Addressable,
        col_begin: Addressable,
        row_begin: Addressable,
        inverse_begin: Addressable,
        columns: Addressable,
        variable: Addressable,
        vector_work: Addressable,
        inverse: Addressable,
        values: Addressable,
        rhs: Addressable,
        scale: Addressable,
        cols: Addressable,
        count: Addressable,
        raw: Addressable,
        order: Addressable,
        offsets: Addressable,
        pitch: Integer,
        inverse_words: Integer,
    ) -> None:
        super().__init__(
            spec,
            parent,
            group,
            index,
            widths,
            counts,
            col_begin,
            row_begin,
            inverse_begin,
            columns,
            variable,
            vector_work,
            inverse,
            values,
            rhs,
            scale,
            cols,
            count,
            raw,
            order,
            offsets,
            pitch,
            inverse_words,
        )
        self.parent = parent
        self.group = group
        self.index = index
        self.widths = widths
        self.counts = counts
        self.col_begin = col_begin
        self.row_begin = row_begin
        self.inverse_begin = inverse_begin
        self.columns = columns
        self.variable = variable
        self.vector_work = vector_work
        self.inverse = inverse
        self.values = values
        self.rhs = rhs
        self.scale = scale
        self.cols = cols
        self.count = count
        self.raw = raw
        self.order = order
        self.offsets = offsets
        self.pitch = pitch
        self.inverse_words = inverse_words


class Input(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        owner_bases: GMemRead[I32],
        soft: GMemReadWrite[F64],
        bound: GMemRead[F64],
        caps: GMemRead[F32],
        mixed_count: GMemRead[I32],
        points: Int32,
        precise: GMemReadWrite[F64],
        ids: GMemRead[U32] | None,
        coefficients: Pointer,
    ) -> None:
        super().__init__(
            spec,
            owner_bases,
            soft,
            bound,
            caps,
            mixed_count,
            points,
            precise,
            *((ids,) if ids is not None else ()),
            coefficients,
        )
        self.owner_bases = owner_bases
        self.soft = soft
        self.bound = bound
        self.caps = caps
        self.mixed_count = mixed_count
        self.points = points
        self.precise = precise
        self.ids = ids
        self.coefficients = coefficients


class Compact(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        warp_offset: GMemReadWrite[I32],
        kept: GMemReadWrite[I32],
    ) -> None:
        super().__init__(spec, warp_offset, kept)
        self.warp_offset = warp_offset
        self.kept = kept


class Work(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        header: GMemReadWrite[I32],
        variable: GMemReadWrite[I32],
        candidate: GMemReadWrite[I32],
        best: GMemReadWrite[F64],
        packets: GMemReadWrite[F64],
        control: Pointer,
        variables: Pointer,
        packet_base: Pointer,
    ) -> None:
        super().__init__(
            spec,
            header,
            variable,
            candidate,
            best,
            packets,
            control,
            variables,
            packet_base,
        )
        self.header = header
        self.variable = variable
        self.candidate = candidate
        self.best = best
        self.packets = packets
        self.control = control
        self.variables = variables
        self.packet_base = packet_base


class BasisCache(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        epoch: GMemReadWrite[I32],
        dimension: GMemReadWrite[I32],
        head: GMemReadWrite[I32],
        index: GMemReadWrite[I32],
        row: GMemReadWrite[I32],
        loss: GMemReadWrite[F64],
        basic: GMemReadWrite[F64],
        inverse: GMemReadWrite[F64],
        round: GMemRead[I32],
        original_rows: GMemRead[I32],
        stats: GMemReadWrite[I32],
        wide: GMemReadWrite[I32],
        winv: GMemReadWrite[F64],
        position: GMemReadWrite[I32],
        statistics: Pointer,
    ) -> None:
        super().__init__(
            spec,
            epoch,
            dimension,
            head,
            index,
            row,
            loss,
            basic,
            inverse,
            round,
            original_rows,
            stats,
            wide,
            winv,
            position,
            statistics,
        )
        self.epoch = epoch
        self.dimension = dimension
        self.head = head
        self.index = index
        self.row = row
        self.loss = loss
        self.basic = basic
        self.inverse = inverse
        self.round = round
        self.original_rows = original_rows
        self.stats = stats
        self.wide = wide
        self.winv = winv
        self.position = position
        self.statistics = statistics


class PricingWorkspace(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        loss: GMemReadWrite[F64],
        value: GMemReadWrite[F64],
        row: GMemReadWrite[I32],
        request: GMemReadWrite[I32],
        completed: GMemReadWrite[I32],
        requests: Pointer,
        completions: Pointer,
    ) -> None:
        super().__init__(
            spec, loss, value, row, request, completed, requests, completions
        )
        self.loss = loss
        self.value = value
        self.row = row
        self.request = request
        self.completed = completed
        self.requests = requests
        self.completions = completions


class ColumnMap(KernelComponent[SimplexSpec]):
    def __init__(
        self, spec: SimplexSpec, columns: GMemReadWrite[I32], address: Pointer
    ) -> None:
        super().__init__(spec, columns, address)
        self.columns = columns
        self.address = address


class IterationState(KernelComponent[SimplexSpec]):
    def __init__(
        self, spec: SimplexSpec, entries: GMemReadWrite[I32], address: Pointer
    ) -> None:
        super().__init__(spec, entries, address)
        self.entries = entries
        self.address = address


class TableArena(KernelComponent[SimplexSpec]):
    def __init__(
        self,
        spec: SimplexSpec,
        storage: GMemReadWrite[F64],
        base: Pointer,
        words: Int32,
    ) -> None:
        super().__init__(spec, storage, base, words)
        self.storage = storage
        self.base = base
        self.words = words

    @cute.jit
    def tensor(self) -> Addressable:
        return cute.make_tensor(self.base, cute.make_layout((self.words,)))
