"""Runtime material storage and preparation scheduling."""
from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from dataclasses import dataclass, field

from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import prepare as device
from vertex_lab.common import runtime as gpu


if TYPE_CHECKING:
    from vertex_lab.solver.data import IntegrationData

TensorT = TypeVar("TensorT", gpu.Tensor, cute.Tensor)
SizeT = TypeVar("SizeT", int, cute.SymInt)


@dataclass(eq=False)
class MaterialReferenceData(Generic[TensorT]):
    scales: TensorT = field(init=False)
    edge_angles: TensorT


@dataclass(eq=False)
class MaterialTopologyData(Generic[TensorT, SizeT]):
    elements: TensorT
    tri_count: SizeT


@dataclass(eq=False)
class MaterialConnectivityData(Generic[TensorT]):
    offsets: TensorT = field(init=False)
    incidence: TensorT = field(init=False)
    pairs: TensorT = field(init=False)
    contributions: TensorT = field(init=False)
    sources: TensorT = field(init=False)
    rows: TensorT = field(init=False)
    columns: TensorT = field(init=False)
    static_capacity: int = 0


class CompactMaterialData(MaterialReferenceData[TensorT], MaterialTopologyData[TensorT, SizeT]):
    material_error: TensorT


class CompactMaterialPlanAlgo:
    data: CompactMaterialData[gpu.Tensor, int]
    edge_count: int
    valid_edge_count: int
    tetrahedra_count: int
    edge_flags: gpu.Tensor | None
    integration: IntegrationData[gpu.Tensor] | None

    def __init__(self, batch=None):
        if batch is None:
            raise ValueError("batch is required")
        self.data = CompactMaterialData.__new__(CompactMaterialData)
        kernels = programs().assembly.preparation
        model = batch.worlds[0].model
        self.integration = batch.integration
        self.data.tri_count = len(model.data.tri_indices)
        self.edge_count = len(model.data.edge_indices)
        self.valid_edge_count = model.valid_edge_count
        self.tetrahedra_count = len(model.data.tet_indices)
        active = self.data.tri_count or self.edge_count
        if active:
            self.data.material_error = gpu.zeros(1, dtype=gpu.int32)
            self.data.scales = gpu.empty(16)
        self.data.edge_angles = gpu.empty((self.edge_count, len(batch.worlds)))
        self.data.elements = gpu.empty(
            (self.data.tri_count + self.valid_edge_count + self.tetrahedra_count, 17),
            dtype=gpu.uint32,
        )
        self.edge_flags = None
        if active:
            kernels.scales(batch.integration.integers.as_cute(1), batch.integration.scalars.as_cute(1), self.data.scales.as_cute(0), self.data.tri_count, self.edge_count, cuda.CUstream(gpu.current_stream().cuda_stream))
        if self.data.tri_count:
            kernels.triangle_elements(batch.integration.integers.as_cute(1), batch.integration.scalars.as_cute(1), self.data.scales.as_cute(0), self.data.edge_angles.as_cute(1), self.data.material_error.as_cute(0), self.data.elements.as_cute(1), self.data.tri_count, cuda.CUstream(gpu.current_stream().cuda_stream))
        if self.edge_count:
            self.edge_flags = gpu.empty(self.edge_count, dtype=gpu.int32)
            kernels.edge_inputs(batch.integration.integers.as_cute(1), batch.integration.scalars.as_cute(1), self.data.scales.as_cute(0), self.data.edge_angles.as_cute(1), self.data.material_error.as_cute(0), self.edge_flags.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
            if self.valid_edge_count:
                device.scan(self.edge_flags, inplace=True)
                kernels.edge_elements(batch.integration.integers.as_cute(1), batch.integration.scalars.as_cute(1), self.data.scales.as_cute(0), self.data.elements.as_cute(1), self.edge_flags.as_cute(0), self.data.tri_count, cuda.CUstream(gpu.current_stream().cuda_stream))
            self.edge_flags = None
        if self.tetrahedra_count:
            kernels.tetrahedron_elements(batch.integration.integers.as_cute(1), self.data.elements.as_cute(1), self.data.tri_count, self.valid_edge_count, self.tetrahedra_count, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.integration = None


class MaterialPlanAlgo:
    data: MaterialConnectivityData[gpu.Tensor]
    material: MaterialTopologyData[gpu.Tensor, int] | None
    keys: gpu.Tensor | cute.Tensor | None
    order: gpu.Tensor | cute.Tensor | None
    flags: gpu.Tensor | cute.Tensor | None
    metadata: gpu.Tensor | cute.Tensor | None
    source_storage: gpu.Tensor | cute.Tensor | None

    def __init__(self, local=None, world=None):
        if local is None or world is None:
            raise ValueError("local and world are required")
        self.data = MaterialConnectivityData()
        kernels = programs().assembly.preparation
        soft = world.model.soft_vertex_count
        self.material = local.plan
        membranes = local.plan.tri_count
        total = len(local.plan.elements)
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
        kernels.topology_keys(self.keys.as_cute(1), self.data.rows.as_cute(0), local.plan.elements.as_cute(1), membranes, cuda.CUstream(gpu.current_stream().cuda_stream))
        if total:
            self.order = device.order(self.keys)
            self.flags = gpu.empty((2, len(self.keys)), dtype=gpu.int32)
            kernels.pair_source_flags(self.keys.as_cute(1), self.order.as_cute(0), self.flags.as_cute(1), self.data.rows.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
            device.scan(self.flags, inplace=True)
            self.metadata = self.data.incidence[:3]
            kernels.capacity(self.data.rows.as_cute(0), self.flags.as_cute(1), self.metadata.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
            device.scan(self.data.rows, inplace=True)
            pair_count, cols_count, self.data.static_capacity = (
                self.metadata.numpy().tolist()
            )
            self.data.pairs = gpu.empty((pair_count, 2), dtype=gpu.int32)
            self.data.contributions = gpu.empty(pair_count + 1, dtype=gpu.int32)
            self.data.columns = gpu.empty(cols_count, dtype=gpu.int32)
            kernels.pair_source_publish(self.keys.as_cute(1), self.order.as_cute(0), self.flags.as_cute(1), self.data.rows.as_cute(0), local.plan.elements.as_cute(1), self.source_storage.as_cute(0), self.data.offsets.as_cute(0), self.data.contributions.as_cute(0), self.data.pairs.as_cute(1), self.data.columns.as_cute(0), membranes, cuda.CUstream(gpu.current_stream().cuda_stream))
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


