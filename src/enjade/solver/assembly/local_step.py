"""Runtime assembly data and scheduling."""

from __future__ import annotations

from collections.abc import Callable, Sequence, Sized
from typing import TYPE_CHECKING, Protocol, Self, TypeVar

from cutlass import cute

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.core.fields.spec import Field
from enjade.core.layout.assembly_data import PlaneHistoryData, PlaneStateData
from enjade.core.state import Lifetime, StateRecord

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from enjade.core.data import IntegrationData
    from enjade.core.layout.plan import (
        CompactMaterialData,
        MaterialReferenceData,
        MaterialTopologyData,
    )

    class _LocalGeometryData(Protocol):
        @property
        def tri_indices(self) -> Sized: ...
        @property
        def edge_indices(self) -> Sized: ...

    class _LocalModel(Protocol):
        @property
        def planes(self) -> Sized: ...
        @property
        def analytic_collision(self) -> bool: ...
        @property
        def data(self) -> _LocalGeometryData: ...

    class _LocalPreparation[BatchT](Protocol):
        def compact_plan(
            self, batch: BatchT
        ) -> CompactMaterialData[gpu.Tensor, int]: ...

    class _LocalWorld[BatchT](Protocol):
        n: int
        cap: int
        material_revision: int
        plane_history: PlaneHistoryData[gpu.Tensor] | None
        plane_table: gpu.Tensor

        @property
        def model(self) -> _LocalModel: ...
        @property
        def header(self) -> NDArray[np.int32]: ...
        @property
        def cloth_fb(self) -> bool: ...
        @property
        def preparation(self) -> _LocalPreparation[BatchT]: ...
        def scratch(self, name: str, shape: gpu.Shape) -> gpu.Tensor: ...

    class _LocalBatch(Protocol):
        @property
        def worlds(self) -> Sequence[_LocalWorld[Self]]: ...
        @property
        def size(self) -> int: ...
        @property
        def planes(self) -> gpu.Tensor: ...
        @property
        def integration(self) -> IntegrationData[gpu.Tensor]: ...


TensorT = TypeVar("TensorT", gpu.Tensor, cute.Tensor)
SizeT = TypeVar("SizeT", int, cute.SymInt)
PlanT = TypeVar(
    "PlanT",
    bound="MaterialReferenceData[gpu.Tensor] | MaterialReferenceData[cute.Tensor] | MaterialTopologyData[gpu.Tensor, int] | MaterialTopologyData[gpu.Tensor, cute.SymInt] | MaterialTopologyData[cute.Tensor, int] | MaterialTopologyData[cute.Tensor, cute.SymInt]",
)


class CompactLocalData[
    TensorT: (gpu.Tensor, cute.Tensor),
    SizeT: (int, cute.SymInt),
    PlanT: "MaterialReferenceData[gpu.Tensor] | MaterialReferenceData[cute.Tensor] | MaterialTopologyData[gpu.Tensor, int] | MaterialTopologyData[gpu.Tensor, cute.SymInt] | MaterialTopologyData[cute.Tensor, int] | MaterialTopologyData[cute.Tensor, cute.SymInt]",
](StateRecord, lifetime=Lifetime.SOLVER):
    prior0: TensorT
    prior1: TensorT
    integration: IntegrationData[TensorT]
    error: TensorT
    plan: PlanT
    n: SizeT
    cap: SizeT
    layout: tuple[int, ...]
    material_revisions: tuple[int, ...]
    contact_offsets: TensorT
    births: TensorT


class PlaneStoreAlgo:
    data: PlaneStateData[gpu.Tensor]
    planes: int
    call_plane_table: Callable[[], None]
    call_plane_count: Callable[[], None]

    def __init__(self, batch: _LocalBatch, *, pdas: bool = False) -> None:
        w = batch.worlds[0]
        self.planes = len(w.model.planes)
        width = 12 if pdas else 8 if w.model.analytic_collision else 4
        old = w.plane_history
        if old is None or old.state.shape[-1] != width:
            storage = gpu.zeros((width + 1, self.planes, w.n))
            created: PlaneHistoryData[gpu.Tensor] = PlaneHistoryData()
            created.active = storage[0].view("int32")
            created.state = storage[1:].view(self.planes, w.n, width)
            created.previous_normals = (
                gpu.zeros((self.planes, 3)) if old is None else old.previous_normals
            )
            if old is not None:
                created.active.copy_(old.active)
                keep = min(width, old.state.shape[-1])
                created.state.view(-1, width)[:, :keep].copy_(
                    old.state.view(-1, old.state.shape[-1])[:, :keep]
                )
            w.plane_history = created
        history = w.plane_history
        assert history is not None
        self.data = PlaneStateData()
        self.data.recovered = gpu.empty((self.planes, w.n, 3, batch.size))
        self.data.state = history.state.view((*history.state.shape, 1))
        self.data.active = history.active.view((*history.active.shape, 1))
        self.data.previous_normals = history.previous_normals.view(
            1, *history.previous_normals.shape
        )
        self.data.table = gpu.empty((batch.size, self.planes, 22), device="cuda")
        self.data.tangent_compliance = gpu.zeros(
            (self.planes, w.n, 2, batch.size), device="cuda"
        )
        self.data.compliance = gpu.zeros((self.planes, w.n, batch.size), device="cuda")
        self.data.counts = gpu.zeros((batch.size,), dtype=gpu.int32, device="cuda")
        w.plane_table = self.data.table[0]
        plane_input, integration, data = batch.planes, batch.integration, self.data
        dt_offset = int(w.header[Field.dt])
        native = solver_kernels().assembly.local_init.kernel

        def plane_table() -> None:
            native.assembly_local_plane_table(
                plane_input.as_cute(2),
                integration.settings.as_cute(1),
                integration.scalars.as_cute(1),
                data.previous_normals.as_cute(2),
                data.table.as_cute(2),
                data.counts.as_cute(0),
                dt_offset,
                int(w.cloth_fb),
                gpu.current_stream().native_handle,
            )

        def plane_count() -> None:
            native.assembly_local_plane_count(
                integration.status.as_cute(1),
                data.counts.as_cute(0),
                gpu.current_stream().native_handle,
            )

        self.call_plane_table, self.call_plane_count = plane_table, plane_count


class CompactLocalAlgo:
    data: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    call_prior: Callable[[], None] | None

    def __init__(self, batch: _LocalBatch) -> None:
        self.data = CompactLocalData()
        self.data.integration = batch.integration
        group = batch.worlds
        w = group[0]
        self.data.n, self.data.cap = w.n, w.cap
        self.data.layout = tuple(map(int, w.header))
        integers = batch.integration.integers
        offsets = self.data.layout[Field.contact_offsets]
        incidence = self.data.layout[Field.contact_inc]
        self.data.contact_offsets = integers[:, offsets : offsets + self.data.n + 1]
        self.data.births = integers[:, incidence : incidence + 4 * self.data.cap]
        self.data.plan = w.preparation.compact_plan(batch)
        self.data.material_revisions = tuple(x.material_revision for x in group)
        W, N = len(group), self.data.n
        batch.integration.aligned = gpu.zeros((N, W, 4))
        ne0 = len(w.model.data.tri_indices)
        ne1 = len(w.model.data.edge_indices)
        self.data.error = (
            self.data.plan.material_error.clone()
            if ne0 or ne1
            else gpu.zeros(1, dtype=gpu.int32)
        )
        self.data.prior0 = w.scratch("triangle_prior", (ne0, W, 4))
        self.data.prior1 = w.scratch("edge_prior", (ne1, W, 2))
        self.call_prior = None
        if ne0 or ne1:
            native = solver_kernels().assembly.material_history.kernel
            data = self.data

            def prior() -> None:
                integers, scalars = data.integration.integers, data.integration.scalars
                error, prior0, prior1 = data.error, data.prior0, data.prior1
                edge_angles, scales = data.plan.edge_angles, data.plan.scales
                native.assembly_local_prior(
                    integers.as_cute(1),
                    scalars.as_cute(1),
                    prior0.as_cute(2),
                    prior1.as_cute(2),
                    edge_angles.as_cute(1),
                    scales.as_cute(0),
                    error.as_cute(0),
                    gpu.current_stream().native_handle,
                )

            self.call_prior = prior
