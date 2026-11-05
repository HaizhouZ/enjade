"""Runtime material storage and preparation scheduling."""
from __future__ import annotations

from typing import TYPE_CHECKING

from dataclasses import dataclass
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import prepare as device
from vertex_lab.common import runtime as gpu


if TYPE_CHECKING:
    from tvm.tirx import Buffer, Var
    from vertex_lab.solver.data import IntegrationData

@dataclass(eq=False)
class MaterialReferenceData:
    scales: gpu.Tensor | Buffer | None
    edge_angles: gpu.Tensor | Buffer


@dataclass(eq=False)
class MaterialTopologyData:
    elements: gpu.Tensor | Buffer
    tri_count: int | Var


@dataclass(eq=False)
class MaterialConnectivityData:
    offsets: gpu.Tensor | Buffer | None = None
    incidence: gpu.Tensor | Buffer | None = None
    pairs: gpu.Tensor | Buffer | None = None
    contributions: gpu.Tensor | Buffer | None = None
    sources: gpu.Tensor | Buffer | None = None
    rows: gpu.Tensor | Buffer | None = None
    columns: gpu.Tensor | Buffer | None = None
    static_capacity: int = 0


class CompactMaterialData(MaterialReferenceData, MaterialTopologyData):
    material_error: gpu.Tensor | Buffer | None


class CompactMaterialPlanAlgo:
    data: CompactMaterialData
    edge_count: int | Var
    valid_edge_count: int | Var
    tetrahedra_count: int | Var
    edge_flags: gpu.Tensor | Buffer | None
    integration: IntegrationData | None

    def __init__(self, batch=None):
        self.data = CompactMaterialData.__new__(CompactMaterialData)
        kernels = programs().assembly.preparation
        model = batch.worlds[0].model
        self.integration = batch.integration
        self.data.tri_count = len(model.data.tri_indices)
        self.edge_count = len(model.data.edge_indices)
        self.valid_edge_count = model.valid_edge_count
        self.tetrahedra_count = len(model.data.tet_indices)
        active = self.data.tri_count or self.edge_count
        self.data.material_error = gpu.zeros(1, dtype=gpu.int32) if active else None
        self.data.scales = gpu.empty(16) if active else None
        self.data.edge_angles = gpu.empty((self.edge_count, len(batch.worlds)))
        self.data.elements = gpu.empty(
            (self.data.tri_count + self.valid_edge_count + self.tetrahedra_count, 17),
            dtype=gpu.uint32,
        )
        self.edge_flags = None
        if active:
            kernels.bind_kernel_scales(self)()
        if self.data.tri_count:
            kernels.bind_kernel_triangle_elements(self)()
        if self.edge_count:
            self.edge_flags = gpu.empty(self.edge_count, dtype=gpu.int32)
            kernels.bind_kernel_edge_inputs(self)()
            if self.valid_edge_count:
                device.scan(self.edge_flags, inplace=True)
                kernels.bind_kernel_edge_elements(self)()
            self.edge_flags = None
        if self.tetrahedra_count:
            kernels.bind_kernel_tetrahedron_elements(self)()
        self.integration = None


class MaterialPlanAlgo:
    data: MaterialConnectivityData
    material: MaterialTopologyData | None
    keys: gpu.Tensor | Buffer | None
    order: gpu.Tensor | Buffer | None
    flags: gpu.Tensor | Buffer | None
    metadata: gpu.Tensor | Buffer | None
    source_storage: gpu.Tensor | Buffer | None

    def __init__(self, local=None, world=None):
        self.data = MaterialConnectivityData()
        kernels = programs().assembly.preparation
        soft = world.model.soft_vertex_count
        self.material = local.plan
        membranes = self.material.tri_count
        total = len(self.material.elements)
        four_corner = total - membranes
        corner_count = 3 * membranes + 4 * four_corner
        source_count = 6 * membranes + 10 * four_corner
        self.keys = gpu.empty((source_count + soft, 2), dtype=gpu.uint32)
        self.source_storage = gpu.empty(corner_count + source_count, dtype=gpu.int32)
        self.data.incidence = self.source_storage[:corner_count]
        self.data.sources = self.source_storage[corner_count:]
        row_storage = gpu.empty(2 * soft + 3 if total else soft + 2, dtype=gpu.int32)
        self.data.rows = row_storage[: soft + 2]
        self.data.offsets = row_storage[soft + 2 :] if total else self.data.rows[: soft + 1]
        kernels.bind_kernel_topology_keys(self)()
        if total:
            self.order = device.order(self.keys)
            self.flags = gpu.empty((2, len(self.keys)), dtype=gpu.int32)
            kernels.bind_kernel_pair_source_flags(self)()
            device.scan(self.flags, inplace=True)
            self.metadata = self.data.incidence[:3]
            kernels.bind_kernel_capacity(self)()
            device.scan(self.data.rows, inplace=True)
            pair_count, cols_count, self.data.static_capacity = (
                self.metadata.numpy().tolist()
            )
            self.data.pairs = gpu.empty((pair_count, 2), dtype=gpu.int32)
            self.data.contributions = gpu.empty(pair_count + 1, dtype=gpu.int32)
            self.data.columns = gpu.empty(cols_count, dtype=gpu.int32)
            kernels.bind_kernel_pair_source_publish(self)()
            self.data.rows = self.data.rows[: soft + 1]
        else:
            self.data.pairs = self.keys.view(gpu.int32)
            self.data.contributions = self.data.offsets
            self.data.rows = self.data.offsets
            self.data.columns = self.data.incidence
            self.data.static_capacity = 8 * soft
        self.keys = self.order = self.flags = self.metadata = None
        self.source_storage = None
        self.material = None


