"""Runtime assembly data and scheduling."""
from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from collections.abc import Callable

from cutlass import cute
import cuda.bindings.driver as cuda

from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.assembly.data import PlaneHistoryData, PlaneStateData
from enjade.common import runtime as gpu
from enjade.common.fields import Field

if TYPE_CHECKING:
    from enjade.assembly.plan import CompactMaterialData, MaterialReferenceData, MaterialTopologyData
    from enjade.solver.data import IntegrationData


TensorT = TypeVar("TensorT", gpu.Tensor, cute.Tensor)
SizeT = TypeVar("SizeT", int, cute.SymInt)
PlanT = TypeVar("PlanT", bound="MaterialReferenceData | MaterialTopologyData")


class CompactLocalData(StateRecord, Generic[TensorT, SizeT, PlanT], lifetime=Lifetime.SOLVER):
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
    integration: IntegrationData[gpu.Tensor]
    plane_input: gpu.Tensor
    dt_offset: int
    call_plane_table: Callable[[], None]
    call_plane_count: Callable[[], None]

    def __init__(self, batch, *, pdas=False):
        w = batch.worlds[0]
        self.planes = len(w.model.planes)
        self.integration = batch.integration
        self.plane_input = batch.planes
        width = 12 if pdas else 8 if w.model.analytic_collision else 4
        for world in batch.worlds:
            if world.plane_history is None:
                world.plane_history = PlaneHistoryData()
                world.plane_history.active = gpu.zeros((self.planes, w.n), dtype="int32")
                world.plane_history.depth = gpu.zeros((self.planes, w.n), dtype="float32")
                world.plane_history.previous_normals = gpu.zeros((self.planes, 3), dtype="float32")
            old = getattr(world.plane_history, "state", None)
            if old is None or old.shape[-1] != width:
                history = PlaneHistoryData()
                history.active = world.plane_history.active
                history.depth = world.plane_history.depth
                history.previous_normals = world.plane_history.previous_normals
                history.state = gpu.zeros((self.planes, w.n, width))
                if old is not None and self.planes:
                    keep = min(width, old.shape[-1])
                    history.state.view(-1, width)[:, :keep].copy_(old.view(-1, old.shape[-1])[:, :keep])
                world.plane_history = history
        if batch.size == 1:
            history = w.plane_history
            self.data = PlaneStateData()
            self.data.recovered = gpu.empty((self.planes, w.n, 3, batch.size))
            self.data.state = history.state.view((*history.state.shape, 1))
            self.data.active = history.active.view((*history.active.shape, 1))
            self.data.depth = history.depth.view((*history.depth.shape, 1))
            self.data.previous_normals = history.previous_normals.view(
                    (1, *history.previous_normals.shape)
                )
        else:
            self.data = PlaneStateData()
            self.data.recovered = gpu.empty((self.planes, w.n, 3, batch.size))
            self.data.state = gpu.stack(
                    [world.plane_history.state for world in batch.worlds], dim=-1
                )
            self.data.active = gpu.stack(
                    [world.plane_history.active for world in batch.worlds], dim=-1
                )
            self.data.depth = gpu.stack(
                    [world.plane_history.depth for world in batch.worlds], dim=-1
                )
            self.data.previous_normals = gpu.stack(
                    [world.plane_history.previous_normals for world in batch.worlds],
                    dim=0,
                )
            for index, world in enumerate(batch.worlds):
                world.plane_history = PlaneHistoryData()
                world.plane_history.state = self.data.state.select(-1, index)
                world.plane_history.active = self.data.active.select(-1, index)
                world.plane_history.depth = self.data.depth.select(-1, index)
                world.plane_history.previous_normals = self.data.previous_normals.select(0, index)
        self.data.table = gpu.empty((batch.size, self.planes, 22), device="cuda")
        self.data.tangent_compliance = gpu.zeros((self.planes, w.n, 2, batch.size), device="cuda")
        self.data.compliance = gpu.zeros((self.planes, w.n, batch.size), device="cuda")
        self.data.counts = gpu.zeros((batch.size,), dtype=gpu.int32, device="cuda")
        for index, world in enumerate(batch.worlds):
            world.plane_table = self.data.table[index]
        self.dt_offset = int(w.header[Field.dt])
        native = programs().assembly.local
        plane_input = self.plane_input
        integration = self.integration
        data = self.data
        dt_offset = self.dt_offset
        def plane_table():
            native.plane_table(
                plane_input.as_cute(2),
                integration.settings.as_cute(1),
                integration.scalars.as_cute(1),
                data.previous_normals.as_cute(2),
                data.table.as_cute(2),
                data.counts.as_cute(0), dt_offset,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        def plane_count():
            native.plane_count(integration.status.as_cute(1),
                data.counts.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_plane_table, self.call_plane_count = plane_table, plane_count

class CompactLocalAlgo:
    data: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    call_prior: Callable[[], None] | None

    def __init__(self, batch):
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
        self.data.material_revisions = tuple((x.material_revision for x in group))
        W, N = len(group), self.data.n
        batch.integration.aligned = gpu.zeros((N, W, 4))
        ne0 = len(w.model.data.tri_indices)
        ne1 = len(w.model.data.edge_indices)
        self.data.error = (
            self.data.plan.material_error.clone()
            if ne0 or ne1
            else gpu.zeros(1, dtype=gpu.int32)
        )
        self.data.prior0 = gpu.empty((ne0, W, 4))
        self.data.prior1 = gpu.empty((ne1, W, 2))
        self.call_prior = None
        if ne0 or ne1:
            native = programs().assembly.local
            def prior():
                integers, scalars = self.data.integration.integers, self.data.integration.scalars
                error, prior0, prior1 = self.data.error, self.data.prior0, self.data.prior1
                edge_angles, scales = self.data.plan.edge_angles, self.data.plan.scales
                native.prior(
                    integers.as_cute(1),
                scalars.as_cute(1),
                error.as_cute(0),
                prior0.as_cute(2),
                prior1.as_cute(2),
                edge_angles.as_cute(1),
                scales.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
            self.call_prior = prior
