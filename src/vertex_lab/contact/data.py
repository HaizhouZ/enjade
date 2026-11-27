"""ContactAlgo layouts shared by device declarations and runtime ownership."""

from __future__ import annotations

import cutlass
from cutlass import cute

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

from vertex_lab.common.runtime import Tensor

if TYPE_CHECKING:
    import cutlass
    from cutlass import cute
    from vertex_lab.solver.runtime import World


TensorValue = TypeVar("TensorValue", Tensor, cute.Tensor)


class DATIterationData(Generic[TensorValue]):
    """The shared Jacobi iterates and per-owner admissible caps."""

    Previous: TensorValue
    Next: TensorValue
    Caps: TensorValue


class DATRefinementData(Generic[TensorValue]):
    candidates: ContactCandidatesData[TensorValue]
    iteration: DATIterationData[TensorValue]
    Owners: TensorValue
    Kind: TensorValue
    Values: TensorValue
    Bounds: TensorValue
    Entries: TensorValue
    Counts: TensorValue
    Offsets: TensorValue
    Cursor: TensorValue
    Dirty: TensorValue

    def allocate_refinement_storage(self: DATRefinementData[Tensor], allocate):
        worlds, capacity = self.candidates.Active.shape
        extent = self.iteration.Next.shape[1]
        self.Owners = allocate((worlds, capacity, 4), dtype="int32")
        self.Kind = allocate((worlds, capacity), dtype="int32")
        self.Values = allocate((worlds, capacity, 8), dtype="float32")
        self.Bounds = allocate((worlds, capacity, 4), dtype="float32")
        self.Entries = allocate((worlds, 4 * capacity), dtype="int32")
        self.Counts = allocate((worlds, extent), dtype="int32")
        self.Offsets = allocate((worlds, extent + 1), dtype="int32")
        self.Cursor = allocate((worlds, extent), dtype="int32")
        self.Dirty = allocate((worlds, extent), dtype="int32")


class TreeBuildData(Generic[TensorValue]):
    Rest: TensorValue
    Primitives: TensorValue
    Centers: TensorValue
    Current: TensorValue
    Queue: TensorValue
    Tree: TensorValue
    LevelMap: TensorValue
    Keys: TensorValue
    levels: list[TensorValue]
    level: int | cutlass.Int32
    jobs: int | cutlass.Int32
    local_sort: int | cutlass.Int32
    internal_offset: int | cutlass.Int32
    last_internal: int | cutlass.Int32


class QueryPlanData(Generic[TensorValue]):
    I: TensorValue
    Tree: TensorValue
    Leaves: TensorValue
    Rest: TensorValue
    Rank: TensorValue
    Extent: TensorValue
    Keys: TensorValue
    Order: TensorValue
    Plan: TensorValue
    result: TensorValue
    leaves: int | cutlass.Int32


class SearchData(Generic[TensorValue]):
    """Persistent search state and grouped pages, allocated once per search."""

    Raw: TensorValue
    Canonical: TensorValue
    Queue: TensorValue
    Counts: TensorValue
    Heads: TensorValue
    Lengths: TensorValue
    Mask: TensorValue
    Changed: TensorValue
    DependencyMask: TensorValue
    Pages: TensorValue
    Free: TensorValue
    State: TensorValue
    Sizes: TensorValue

    world: World
    worlds: int
    trees: list[tuple]
    query_plans: list[TensorValue]
    wide_trees: list[TensorValue]
    control: TensorValue
    vertex_dirty: TensorValue
    node_dirty: TensorValue
    search_motion: TensorValue
    cache_motion: TensorValue
    search_delta: TensorValue
    rest: TensorValue
    query_sizes: TensorValue
    query_rows: TensorValue
    coverage: TensorValue
    anchor: TensorValue
    saved_settings: TensorValue
    guard_partial: TensorValue
    triangles: int | cutlass.Int32
    capacity: int | cutlass.Int32
    slack: float | cutlass.Float32

    def allocate_pages(self: SearchData[Tensor], allocate, worlds, capacity, groups, pages):
        self.Raw = allocate((worlds, capacity, 4), dtype="int32")
        self.Queue = allocate((worlds, capacity, 2), dtype="int32")
        self.Counts = allocate((worlds, groups), dtype="int32")
        self.Sizes = allocate((worlds, 2), dtype="int32")
        self.DependencyMask = allocate((worlds, 32), dtype="int32")
        self.Canonical = allocate((worlds, pages * 16, 4), dtype="int32")
        self.Heads = allocate((worlds, groups), dtype="int32")
        self.Lengths = allocate((worlds, groups), dtype="int32")
        self.Mask = allocate((worlds, groups, 32), dtype="int32")
        self.Changed = allocate((worlds, groups), dtype="int32")
        self.Pages = allocate((worlds, pages, 3), dtype="int32")
        self.Free = allocate((worlds, pages), dtype="int32")
        self.State = allocate((worlds, 3), dtype="int32")


@dataclass(eq=False)
class ContactCandidatesData(Generic[TensorValue]):
    """Candidate geometry produced by detection and consumed by DAT."""

    I: TensorValue
    Geometry: TensorValue
    Coefficients: TensorValue
    Active: TensorValue
    ActiveCount: TensorValue

    @classmethod
    def allocate(cls: type[ContactCandidatesData[Tensor]], worlds, integers, capacity) -> ContactCandidatesData[Tensor]:
        from vertex_lab.common import runtime as gpu
        from vertex_lab.common.fields import Field

        ni = integers.shape[1]
        packed = gpu.empty((worlds, ni + 5 * capacity), dtype="int32")
        packed[:, :ni].copy_(integers)
        packed[:, Field.dat_candidates] = ni
        return cls(
            packed,
            gpu.empty((worlds, capacity, 10)),
            gpu.empty((worlds, capacity, 8)),
            gpu.empty((worlds, capacity), dtype="int32"),
            gpu.zeros((worlds,), dtype="int32"),
        )


@dataclass
class ContactHistoryData(Generic[TensorValue]):
    keys: TensorValue
    ids: TensorValue
    weights: TensorValue
    data: TensorValue
    state: TensorValue
    seen: TensorValue
    free: TensorValue
    free_count: TensorValue
    previous: TensorValue
    control: TensorValue
    rows: TensorValue
    births: TensorValue
    order_rank: TensorValue
    numeric_slots: TensorValue
    numeric_counts: TensorValue
    order_work: TensorValue
    order_offsets: TensorValue
    response_heads: TensorValue
    response_geometry: TensorValue

    def buffers(self):
        return (
            self.keys,
            self.ids,
            self.weights,
            self.data,
            self.state,
            self.seen,
            self.free,
            self.free_count,
            self.previous,
            self.control,
            self.rows,
            self.births,
            self.order_rank,
            self.numeric_slots,
            self.numeric_counts,
            self.order_work,
            self.order_offsets,
            self.response_heads,
            self.response_geometry,
        )

    @classmethod
    def allocate(
        cls,
        worlds,
        capacity,
        fields,
        *,
        finish=False,
        keys=False,
        outputs=None,
        basic=True,
        publication=False,
        birth=False,
        vertices=None,
    ):
        from vertex_lab.common import runtime as gpu

        if worlds is not None:
            raise ValueError("Contact history allocation requires a host world")
        prefix = ()
        finish = keys = basic = publication = birth = True

        if vertices is None:
            raise ValueError("Contact history requires a vertex count")
        host_history: ContactHistoryData[Tensor] = ContactHistoryData.__new__(ContactHistoryData)
        if keys:
            host_history.keys = gpu.zeros((*prefix, 2, capacity), dtype="int32")
        if basic:
            host_history.ids = gpu.zeros((*prefix, 4, capacity), dtype="int32")
            host_history.weights = gpu.zeros((*prefix, 4, capacity), dtype="float32")
            host_history.data = gpu.zeros((*prefix, fields, capacity), dtype="float32")
            host_history.state = gpu.zeros((*prefix, capacity, 8), dtype="float32")
            host_history.rows = gpu.zeros((*prefix, capacity), dtype="int32")
        if publication:
            host_history.seen = gpu.zeros((*prefix, capacity), dtype="int32")
        if birth:
            host_history.free = gpu.zeros((*prefix, capacity), dtype="int32")
            host_history.free_count = gpu.zeros(prefix, dtype="int32")
        if finish:
            host_history.previous = gpu.zeros((*prefix, capacity), dtype="int32")
            host_history.control = gpu.zeros((*prefix, 4), dtype="int32")
        if publication:
            host_history.births = gpu.zeros((*prefix, capacity), dtype="int32")
        host_history.order_rank = gpu.zeros((4 * capacity,), dtype="int32")
        host_history.numeric_counts = gpu.zeros((vertices + 1,), dtype="int32")
        host_history.order_work = gpu.zeros((8 * capacity,), dtype="int32")
        host_history.order_offsets = gpu.zeros((2 * vertices,), dtype="int32")
        if publication:
            host_history.numeric_slots = gpu.zeros((*prefix, capacity + 1), dtype="int32")
        if outputs is not None:
            host_history.response_heads = gpu.zeros(
                (*prefix, 4 * capacity + 2), dtype="int32"
            )
            host_history.response_geometry = gpu.zeros(
                (*prefix, capacity, outputs), dtype="float32"
            )
        return host_history

    @classmethod
    def stack(cls, histories: list[ContactHistoryData[Tensor]]) -> ContactHistoryData[Tensor]:
        from vertex_lab.common import runtime as gpu

        if len(histories) == 1:
            return ContactHistoryData[Tensor](
                *(buffer.view((1, *buffer.shape)) for buffer in histories[0].buffers())
            )
        groups = zip(*(history.buffers() for history in histories), strict=True)
        return ContactHistoryData[Tensor](*(gpu.stack(group, dim=0) for group in groups))

    def world(self: ContactHistoryData[Tensor], index: int) -> ContactHistoryData[Tensor]:
        return ContactHistoryData(
            *(buffer.select(0, index) for buffer in self.buffers())
        )
