"""ContactAlgo layouts shared by device declarations and runtime ownership."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Protocol, TypeVar

import cutlass
from cutlass import cute
from kCuteDSL.core import allow_host_comm
from numpy.typing import DTypeLike

from enjade.backend.runtime import Tensor
from enjade.core.state import Lifetime, StateRecord

if TYPE_CHECKING:
    from enjade.core.capabilities import ContactSiteGeometry, SearchLayout


TensorValue = TypeVar("TensorValue", Tensor, cute.Tensor)


class TensorAllocator(Protocol):
    def __call__(
        self, shape: tuple[int, ...], *, dtype: DTypeLike = ..., sparse: bool = ...
    ) -> Tensor: ...


@dataclass(frozen=True)
class ContactSites(StateRecord, lifetime=Lifetime.WORLD):
    """Immutable work list shared by all replicas of a geometry template."""

    vertices: Tensor
    slots: Tensor
    ranges: Tensor

    @classmethod
    def build(
        cls, model: ContactSiteGeometry, plane_map: Tensor, mask: Tensor
    ) -> ContactSites | None:
        import numpy as np

        from enjade.backend import runtime as gpu
        from enjade.backend.aot.dispatch import core_kernels
        from enjade.core import prepare

        soft = model.soft_vertex_count
        if len(mask) == soft:
            return None
        kernels = core_kernels().layout.mesh_init.kernel
        stream = gpu.current_stream().native_handle
        flags = gpu.empty_like(mask)
        kernels.contact_flags(
            plane_map.as_cute(1), mask.as_cute(0), flags.as_cute(0), stream
        )
        prefix = prepare.scan(flags)
        with allow_host_comm(
            reason="Allocate contact rows from the final prefix count"
        ):
            count = int(prefix[-1:].numpy()[0])
        if count == len(mask):
            return None
        vertices = gpu.empty(count, dtype=gpu.int32)
        slots = gpu.empty(count - soft, dtype=gpu.int32)
        ranges = gpu.tensor(
            np.cumsum([0, *(b.slot_count for b in model.bodies)], dtype=np.int32)
        )
        kernels.contact_sites(
            prefix.as_cute(0),
            vertices.as_cute(0),
            slots.as_cute(0),
            ranges.as_cute(0),
            soft,
            stream,
        )
        return cls(vertices, slots, ranges)


class DATIterationData[TensorValue: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    """The shared Jacobi iterates and per-owner admissible caps."""

    Previous: TensorValue
    Next: TensorValue
    Caps: TensorValue


class DATRefinementData[TensorValue: (Tensor, cute.Tensor)](
    StateRecord,
    lifetime=Lifetime.SOLVER,
    conditional=("Owners Kind Values Bounds Entries Counts Offsets Cursor Dirty"),
):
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

    def allocate_refinement_storage(
        self: DATRefinementData[Tensor], allocate: TensorAllocator
    ) -> None:
        worlds, capacity = self.candidates.Active.shape
        extent = self.iteration.Next.shape[1]
        # The active prefix, not the reserved VT/EE capacity, determines
        # which refinement rows and incidence entries are touched.
        sparse = capacity >= 1 << 18
        self.Owners = allocate((worlds, capacity, 4), dtype="int32", sparse=sparse)
        self.Kind = allocate((worlds, capacity), dtype="int32", sparse=sparse)
        self.Values = allocate((worlds, capacity, 8), dtype="float32", sparse=sparse)
        self.Bounds = allocate((worlds, capacity, 4), dtype="float32", sparse=sparse)
        self.Entries = allocate((worlds, 4 * capacity), dtype="int32", sparse=sparse)
        self.Counts = allocate((worlds, extent), dtype="int32")
        self.Offsets = allocate((worlds, extent + 1), dtype="int32")
        self.Cursor = allocate((worlds, extent), dtype="int32")
        self.Dirty = allocate((worlds, extent), dtype="int32")


class SearchData[TensorValue: (Tensor, cute.Tensor)](
    StateRecord,
    lifetime=Lifetime.SOLVER,
    conditional=(
        "Canonical Changed Counts DependencyMask Free Heads Lengths Mask Pages Raw State "
        "anchor cache_motion control guard_partial node_dirty point_motion query_rows "
        "query_sizes rebuild_stats saved_settings search_delta search_motion triangles "
        "vertex_dirty"
    ),
):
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

    world: SearchLayout
    worlds: int
    trees: list[tuple[TensorValue, list[TensorValue]]]
    bounds: list[TensorValue]
    query_plans: list[TensorValue]
    wide_trees: list[TensorValue]
    control: TensorValue
    vertex_dirty: TensorValue
    node_dirty: TensorValue
    point_motion: TensorValue
    search_motion: TensorValue
    cache_motion: TensorValue
    rebuild_stats: TensorValue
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

    def allocate_pages(
        self: SearchData[Tensor],
        allocate: TensorAllocator,
        worlds: int,
        capacity: int,
        groups: int,
        pages: int,
    ) -> None:
        # Only live rows and allocated pages need backing. Keep the masks
        # and free list dense because a new generation initializes them all.
        sparse = capacity >= 1 << 18
        self.Raw = allocate((worlds, capacity, 4), dtype="int32", sparse=sparse)
        self.Queue = allocate((worlds, capacity, 2), dtype="int32", sparse=sparse)
        self.Counts = allocate((worlds, groups), dtype="int32")
        self.Sizes = allocate((worlds, 2), dtype="int32")
        self.DependencyMask = allocate((worlds, 32), dtype="int32")
        self.Canonical = allocate((worlds, pages * 16, 4), dtype="int32", sparse=sparse)
        self.Heads = allocate((worlds, groups), dtype="int32")
        self.Lengths = allocate((worlds, groups), dtype="int32")
        self.Mask = allocate((worlds, groups, 32), dtype="int32")
        self.Changed = allocate((worlds, groups), dtype="int32")
        self.Pages = allocate((worlds, pages, 3), dtype="int32")
        self.Free = allocate((worlds, pages), dtype="int32")
        self.State = allocate((worlds, 3), dtype="int32")


@dataclass(eq=False)
class ContactCandidatesData[TensorValue: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    """Candidate geometry produced by detection and consumed by DAT."""

    I: TensorValue
    Geometry: TensorValue
    Coefficients: TensorValue
    Active: TensorValue
    ActiveCount: TensorValue

    @classmethod
    def allocate(
        cls: type[ContactCandidatesData[Tensor]], packed: Tensor, capacity: int
    ) -> ContactCandidatesData[Tensor]:
        from enjade.backend import runtime as gpu
        from enjade.core.fields.spec import Field

        worlds, width = packed.shape
        # The live prefix is usually much smaller than the VT/EE capacity.
        sparse = capacity >= 1 << 18
        packed[:, Field.dat_candidates] = width - 5 * capacity
        return cls(
            packed,
            gpu.empty((worlds, capacity, 10), sparse=sparse),
            gpu.empty((worlds, capacity, 8), sparse=sparse),
            gpu.empty((worlds, capacity), dtype="int32", sparse=sparse),
            gpu.zeros((worlds,), dtype="int32"),
        )


@dataclass
class ContactHistoryData[TensorValue: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.WORLD
):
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
    corner_masks: TensorValue
    numeric_counts: TensorValue
    order_work: TensorValue
    order_offsets: TensorValue
    response_heads: TensorValue
    response_geometry: TensorValue

    def buffers(self) -> tuple[TensorValue, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))

    @classmethod
    def allocate(
        cls: type[ContactHistoryData[Tensor]],
        capacity: int,
        fields: int,
        *,
        vertices: int,
        outputs: int,
    ) -> ContactHistoryData[Tensor]:
        from enjade.backend import runtime as gpu

        def integers(*shape: int) -> Tensor:
            return gpu.zeros(shape, dtype="int32")

        # Publication consumes the birth queue before BSR counts and sorting
        # overwrite this scratch. Each phase writes its entire live prefix.
        order_work = gpu.empty(8 * capacity, dtype="int32", sparse=capacity >= 1 << 18)
        return cls(
            keys=integers(2, capacity),
            ids=integers(4, capacity),
            weights=gpu.zeros((4, capacity), dtype="float32"),
            data=gpu.zeros((fields, capacity), dtype="float32"),
            state=gpu.zeros((capacity, 8), dtype="float32"),
            seen=integers(capacity),
            free=integers(capacity),
            free_count=integers(),
            previous=integers(capacity),
            control=integers(5),
            rows=integers(capacity),
            births=order_work[:capacity],
            order_rank=integers(4 * capacity),
            corner_masks=integers(capacity),
            numeric_counts=integers(vertices + 1),
            order_work=order_work,
            order_offsets=integers(2 * vertices),
            response_heads=integers(4 * capacity + 2),
            response_geometry=gpu.zeros((capacity, outputs), dtype="float32"),
        )

    def initialize(self: ContactHistoryData[Tensor]) -> None:
        """Initialize free slots and empty identity tables."""
        from enjade.backend import runtime as gpu
        from enjade.core.layout.mesh import arange

        n = len(self.free)
        self.response_heads[: 3 * n].fill_(-1)
        self.response_heads[3 * n : 4 * n].copy_(arange(n))
        self.response_geometry.view(gpu.int32)[:, 8:10].fill_(-1)
        self.free.copy_(arange(n, reverse=True))
        self.free_count.fill_(n)
        self.ids.fill_(-1)
        self.rows.fill_(-1)
        self.order_rank.fill_(-1)

    def batch_view(self: ContactHistoryData[Tensor]) -> ContactHistoryData[Tensor]:
        return ContactHistoryData(
            *(buffer.view(1, *buffer.shape) for buffer in self.buffers())
        )
