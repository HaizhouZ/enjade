"""ContactAlgo layouts shared by device declarations and runtime ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vertex_lab.common.runtime import Tensor

if TYPE_CHECKING:
    from tvm.tirx import Buffer, Var
    from vertex_lab.solver.runtime import World


class DATIterationData:
    """The shared Jacobi iterates and per-owner admissible caps."""

    Previous: Tensor | Buffer
    Next: Tensor | Buffer
    Caps: Tensor | Buffer


class DATRefinementData:
    candidates: ContactCandidatesData
    iteration: DATIterationData
    Owners: Tensor | Buffer
    Kind: Tensor | Buffer
    Values: Tensor | Buffer
    Bounds: Tensor | Buffer
    Entries: Tensor | Buffer
    Counts: Tensor | Buffer
    Offsets: Tensor | Buffer
    Cursor: Tensor | Buffer
    Dirty: Tensor | Buffer

    def allocate_refinement_storage(self, allocate):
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


class TreeBuildData:
    Rest: Tensor | Buffer
    Primitives: Tensor | Buffer
    Centers: Tensor | Buffer
    Current: Tensor | Buffer
    Queue: Tensor | Buffer
    Tree: Tensor | Buffer
    LevelMap: Tensor | Buffer
    Keys: Tensor | Buffer
    levels: list[Tensor]
    level: int | Var
    jobs: int | Var
    local_sort: int | Var
    internal_offset: int | Var
    last_internal: int | Var


class QueryPlanData:
    I: Tensor | Buffer
    Tree: Tensor | Buffer
    Leaves: Tensor | Buffer
    Rest: Tensor | Buffer
    Rank: Tensor | Buffer
    Extent: Tensor | Buffer
    Keys: Tensor | Buffer
    Order: Tensor | Buffer
    Plan: Tensor | Buffer
    result: Tensor
    leaves: int | Var


class SearchData:
    """Persistent search state and grouped pages, allocated once per search."""

    Raw: Tensor | Buffer
    Canonical: Tensor | Buffer
    Queue: Tensor | Buffer
    Counts: Tensor | Buffer
    Heads: Tensor | Buffer
    Lengths: Tensor | Buffer
    Mask: Tensor | Buffer
    Changed: Tensor | Buffer
    DependencyMask: Tensor | Buffer
    Pages: Tensor | Buffer
    Free: Tensor | Buffer
    State: Tensor | Buffer
    Sizes: Tensor | Buffer

    world: World
    worlds: int
    trees: list[tuple]
    query_plans: list[Tensor]
    wide_trees: list[Tensor]
    control: Tensor | Buffer
    vertex_dirty: Tensor | Buffer
    node_dirty: Tensor | Buffer
    search_motion: Tensor | Buffer
    cache_motion: Tensor | Buffer
    search_delta: Tensor | Buffer
    rest: Tensor | Buffer
    query_sizes: Tensor | Buffer
    query_rows: Tensor | Buffer
    coverage: Tensor | Buffer
    anchor: Tensor | Buffer
    saved_settings: Tensor | Buffer
    guard_partial: Tensor | Buffer
    triangles: int | Var
    capacity: int | Var
    slack: float | Var

    def allocate_pages(self, allocate, worlds, capacity, groups, pages):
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

    @classmethod
    def native_coverage(cls, worlds, vertices):
        import tilelang.language as T

        data = cls()
        data.coverage = T.Tensor((worlds, vertices, 5), "float32")
        return data


@dataclass(eq=False)
class ContactCandidatesData:
    """Candidate geometry produced by detection and consumed by DAT."""

    I: Tensor | Buffer
    Geometry: Tensor | Buffer
    Coefficients: Tensor | Buffer
    Active: Tensor | Buffer
    ActiveCount: Tensor | Buffer

    @classmethod
    def allocate(cls, worlds, integers, capacity):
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
class ContactHistoryData:
    keys: Tensor | Buffer
    ids: Tensor | Buffer
    weights: Tensor | Buffer
    data: Tensor | Buffer
    state: Tensor | Buffer
    seen: Tensor | Buffer
    free: Tensor | Buffer
    free_count: Tensor | Buffer
    previous: Tensor | Buffer
    control: Tensor | Buffer
    rows: Tensor | Buffer
    births: Tensor | Buffer
    order_rank: Tensor | Buffer
    numeric_slots: Tensor | Buffer
    numeric_counts: Tensor | Buffer
    order_work: Tensor | Buffer
    order_offsets: Tensor | Buffer
    response_heads: Tensor | Buffer
    response_geometry: Tensor | Buffer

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

        native = worlds is not None
        prefix = (worlds,) if native else ()
        if native:
            import tilelang.language as T

            allocate = T.Tensor
        else:
            allocate = gpu.zeros
        if not native:
            finish = keys = basic = publication = birth = True

        history = cls.__new__(cls)
        if keys:
            history.keys = allocate((*prefix, 2, capacity), dtype="int32")
        if basic:
            history.ids = allocate((*prefix, 4, capacity), dtype="int32")
            history.weights = allocate((*prefix, 4, capacity), dtype="float32")
            history.data = allocate((*prefix, fields, capacity), dtype="float32")
            history.state = allocate((*prefix, capacity, 8), dtype="float32")
            history.rows = allocate((*prefix, capacity), dtype="int32")
        if publication:
            history.seen = allocate((*prefix, capacity), dtype="int32")
        if birth:
            history.free = allocate((*prefix, capacity), dtype="int32")
            history.free_count = allocate(prefix, dtype="int32")
        if finish:
            history.previous = allocate((*prefix, capacity), dtype="int32")
            history.control = allocate((*prefix, 4), dtype="int32")
        if publication:
            history.births = allocate((*prefix, capacity), dtype="int32")
        if not native:
            history.order_rank = allocate((4 * capacity,), dtype="int32")
            history.numeric_counts = allocate((vertices + 1,), dtype="int32")
            history.order_work = allocate((8 * capacity,), dtype="int32")
            history.order_offsets = allocate((2 * vertices,), dtype="int32")
        if publication:
            history.numeric_slots = allocate((*prefix, capacity + 1), dtype="int32")
        if outputs is not None:
            history.response_heads = allocate(
                (*prefix, 4 * capacity + 2), dtype="int32"
            )
            history.response_geometry = allocate(
                (*prefix, capacity, outputs), dtype="float32"
            )
        return history

    @classmethod
    def stack(cls, histories):
        from vertex_lab.common import runtime as gpu

        if len(histories) == 1:
            return cls(
                *(buffer.view((1, *buffer.shape)) for buffer in histories[0].buffers())
            )
        groups = zip(*(history.buffers() for history in histories), strict=True)
        return cls(*(gpu.stack(group, dim=0) for group in groups))

    def world(self, index):
        return ContactHistoryData(
            *(buffer.select(0, index) for buffer in self.buffers())
        )
