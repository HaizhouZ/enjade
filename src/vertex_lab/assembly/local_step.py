"""Runtime assembly data and scheduling."""
from __future__ import annotations

from typing import TYPE_CHECKING

from collections.abc import Callable

from vertex_lab.aot.dispatch import programs
from vertex_lab.assembly.data import PlaneHistoryData, PlaneStateData
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field

if TYPE_CHECKING:
    from tvm.tirx import Buffer
    from vertex_lab.assembly.plan import CompactMaterialData
    from vertex_lab.solver.data import IntegrationData


class CompactLocalData:
    prior0: gpu.Tensor | Buffer | None
    prior1: gpu.Tensor | Buffer | None
    integration: IntegrationData
    error: gpu.Tensor | Buffer | None
    plan: CompactMaterialData
    n: int
    cap: int
    layout: tuple[int, ...]
    material_revisions: tuple[int, ...]
    contact_offsets: gpu.Tensor | Buffer | None
    births: gpu.Tensor | Buffer | None


    @classmethod
    def native_contact(
        cls, worlds, vertices, capacity=None, *, offsets=True, sizes=False
    ):
        import tilelang.language as T

        local = cls()
        if sizes:
            from tvm.tirx import Var

            local.n, local.cap = Var("n", "int32"), Var("cap", "int32")
        local.contact_offsets = (
            T.Tensor((worlds, vertices + 1), "int32") if offsets else None
        )
        local.births = (
            T.Tensor((worlds, 4 * capacity), "int32") if capacity is not None else None
        )
        return local



class PlaneStoreAlgo:
    data: PlaneStateData
    planes: int
    integration: IntegrationData
    plane_input: gpu.Tensor | Buffer
    dt_offset: int
    call_plane_table: Callable[[], None]
    call_plane_count: Callable[[], None]

    def __init__(self, batch):
        w = batch.worlds[0]
        self.planes = len(w.model.planes)
        self.integration = batch.integration
        self.plane_input = batch.planes
        for world in batch.worlds:
            if world.plane_history is None:
                world.plane_history = PlaneHistoryData(
                    state=gpu.zeros(
                        (self.planes, w.n, 8 if w.model.analytic_collision else 4),
                        dtype="float32",
                    ),
                    active=gpu.zeros((self.planes, w.n), dtype="int32"),
                    depth=gpu.zeros((self.planes, w.n), dtype="float32"),
                    previous_normals=gpu.zeros((self.planes, 3), dtype="float32"),
                )
        if batch.size == 1:
            history = w.plane_history
            self.data = PlaneStateData(
                recovered=gpu.empty((self.planes, w.n, 3, batch.size)),
                state=history.state.view((*history.state.shape, 1)),
                active=history.active.view((*history.active.shape, 1)),
                depth=history.depth.view((*history.depth.shape, 1)),
                previous_normals=history.previous_normals.view(
                    (1, *history.previous_normals.shape)
                ),
            )
        else:
            self.data = PlaneStateData(
                recovered=gpu.empty((self.planes, w.n, 3, batch.size)),
                state=gpu.stack(
                    [world.plane_history.state for world in batch.worlds], dim=-1
                ),
                active=gpu.stack(
                    [world.plane_history.active for world in batch.worlds], dim=-1
                ),
                depth=gpu.stack(
                    [world.plane_history.depth for world in batch.worlds], dim=-1
                ),
                previous_normals=gpu.stack(
                    [world.plane_history.previous_normals for world in batch.worlds],
                    dim=0,
                ),
            )
            for index, world in enumerate(batch.worlds):
                world.plane_history = PlaneHistoryData(
                    state=self.data.state.select(-1, index),
                    active=self.data.active.select(-1, index),
                    depth=self.data.depth.select(-1, index),
                    previous_normals=self.data.previous_normals.select(0, index),
                )
        self.data.table = gpu.empty((batch.size, self.planes, 22), device="cuda")
        self.data.tangent_compliance = gpu.zeros((self.planes, w.n, 2, batch.size), device="cuda")
        self.data.compliance = gpu.zeros((self.planes, w.n, batch.size), device="cuda")
        self.data.counts = gpu.zeros((batch.size,), dtype=gpu.int32, device="cuda")
        for index, world in enumerate(batch.worlds):
            world.plane_table = self.data.table[index]
        self.dt_offset = int(w.header[Field.dt])
        programs().assembly.local.bind_planestorealgo(self)

class CompactLocalAlgo:
    data: CompactLocalData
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
        self.data.error = (
            self.data.plan.material_error.clone()
            if self.data.plan.material_error is not None
            else gpu.zeros(1, dtype=gpu.int32)
        )
        ne0 = len(w.model.data.tri_indices)
        ne1 = len(w.model.data.edge_indices)
        self.data.prior0 = gpu.empty((ne0, W, 4))
        self.data.prior1 = gpu.empty((ne1, W, 2))
        self.call_prior = None
        if ne0 or ne1:
            programs().assembly.local.bind_compactlocalalgo(self)
