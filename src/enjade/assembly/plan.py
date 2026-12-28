"""Runtime material storage and preparation scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

from cutlass import cute

from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.common import prepare as device
from enjade.common import runtime as gpu


TensorT = TypeVar("TensorT", gpu.Tensor, cute.Tensor)
SizeT = TypeVar("SizeT", int, cute.SymInt)


@dataclass(eq=False)
class MaterialReferenceData(StateRecord, Generic[TensorT], lifetime=Lifetime.SOLVER, conditional="scales"):
    scales: TensorT = field(init=False)
    edge_angles: TensorT


@dataclass(eq=False)
class MaterialTopologyData(StateRecord, Generic[TensorT, SizeT], lifetime=Lifetime.SOLVER):
    elements: TensorT
    tri_count: SizeT


def material_row_tiles(pairs: gpu.Tensor, soft: int, tiled: bool) -> tuple[gpu.Tensor, gpu.Tensor]:
    """Build the immutable lane map once per shared topology, outside graph capture."""
    rows = gpu.empty(soft + 1, dtype=gpu.int32)
    if not soft:
        rows.fill_(0)
        return rows, gpu.empty((2, 0), dtype=gpu.int32)
    kernels = programs().assembly.preparation
    stream = gpu.current_stream().native_handle
    ends = gpu.empty(soft if tiled else 0, dtype=gpu.int32)
    kernels.tile_counts(pairs.as_cute(1), rows.as_cute(0), ends.as_cute(0), stream)
    if not tiled:
        return rows, gpu.empty((2, 0), dtype=gpu.int32)
    device.scan(ends, inplace=True)
    segments = int(ends[soft - 1 : soft].numpy()[0])
    tiles = gpu.empty((2, ((segments + 3) // 4) * 32), dtype=gpu.int32)
    tiles.fill_(-1)
    kernels.row_tiles(pairs.as_cute(1), rows.as_cute(0), ends.as_cute(0), tiles.as_cute(1), stream)
    return rows, tiles


@dataclass(eq=False)
class MaterialConnectivityData(StateRecord, Generic[TensorT], lifetime=Lifetime.SOLVER):
    offsets: TensorT = field(init=False)
    incidence: TensorT = field(init=False)
    pairs: TensorT = field(init=False)
    pair_rows: TensorT = field(init=False)
    tiles: TensorT = field(init=False)
    contributions: TensorT = field(init=False)
    sources: TensorT = field(init=False)
    rows: TensorT = field(init=False)
    columns: TensorT = field(init=False)
    static_capacity: int = 0
    reinforced: bool = False


@dataclass(eq=False)
class CompactMaterialData(
    MaterialReferenceData[TensorT], MaterialTopologyData[TensorT, SizeT], lifetime=Lifetime.SOLVER,
    conditional=(
        "material_error"
    ),
):
    material_error: TensorT = field(init=False)


class CompactMaterialPlanAlgo:
    data: CompactMaterialData[gpu.Tensor, int]

    def __init__(self, batch=None):
        if batch is None:
            raise ValueError("batch is required")
        model = batch.worlds[0].model
        tri_count = len(model.data.tri_indices)
        edge_count = len(model.data.edge_indices)
        valid_edges = model.valid_edge_count
        tetrahedra = len(model.data.tet_indices)
        data = self.data = CompactMaterialData(
            tri_count=tri_count,
            edge_angles=gpu.empty((edge_count, len(batch.worlds))),
            elements=gpu.empty((tri_count + valid_edges + tetrahedra, 17), dtype=gpu.uint32),
        )

        kernels = programs().assembly.preparation
        stream = gpu.current_stream().native_handle
        integers = batch.integration.integers.as_cute(1)
        elements = data.elements.as_cute(1)
        if data.tri_count or edge_count:
            data.material_error = gpu.zeros(1, dtype=gpu.int32)
            data.scales = gpu.empty(16)
            material = (integers, batch.integration.scalars.as_cute(1), data.scales.as_cute(0))
            reference = (data.edge_angles.as_cute(1), data.material_error.as_cute(0))
            kernels.scales(*material, data.tri_count, edge_count, stream)
            if data.tri_count:
                kernels.triangle_elements(*material, *reference, elements, data.tri_count, stream)
            if edge_count:
                flags = gpu.empty(edge_count, dtype=gpu.int32)
                kernels.edge_inputs(*material, *reference, flags.as_cute(0), stream)
                if valid_edges:
                    device.scan(flags, inplace=True)
                    kernels.edge_elements(*material, elements, flags.as_cute(0), data.tri_count, stream)
        if tetrahedra:
            kernels.tetrahedron_elements(integers, elements, data.tri_count, valid_edges, tetrahedra, stream)


class MaterialPlanAlgo:
    data: MaterialConnectivityData[gpu.Tensor]

    def __init__(self, local=None, world=None):
        if local is None or world is None:
            raise ValueError("local and world are required")
        data = self.data = MaterialConnectivityData()
        kernels = programs().assembly.preparation
        stream = gpu.current_stream().native_handle
        soft = world.model.soft_vertex_count
        membranes = local.plan.tri_count
        total = len(local.plan.elements)
        four_corner = total - membranes
        corner_count = 3 * membranes + 4 * four_corner
        source_count = 6 * membranes + 10 * four_corner
        keys = gpu.empty((source_count + soft, 2), dtype=gpu.uint32)
        sources = gpu.empty(corner_count + source_count, dtype=gpu.int32)
        data.incidence = sources[:corner_count]
        data.sources = sources[corner_count:]
        row_storage = gpu.empty(2 * soft + 3 if total else soft + 2, dtype=gpu.int32)
        rows = row_storage[: soft + 2]
        data.rows = rows[: soft + 1]
        elements = local.plan.elements.as_cute(1)
        # Reuse source storage until publication. Read the reinforcement flag
        # alongside the existing capacity counts, before binding the graph.
        metadata = sources[:4]
        if total:
            metadata[3:4].zero_()
        kernels.topology_keys(keys.as_cute(1), rows.as_cute(0), elements, metadata.as_cute(0), membranes, stream)
        if total:
            data.offsets = row_storage[soft + 2 :]
            order = device.order(keys)
            flags = gpu.empty((2, len(keys)), dtype=gpu.int32)
            topology = (keys.as_cute(1), order.as_cute(0), flags.as_cute(1), rows.as_cute(0))
            kernels.pair_source_flags(*topology, stream)
            device.scan(flags, inplace=True)
            kernels.capacity(rows.as_cute(0), flags.as_cute(1), metadata.as_cute(0), stream)
            device.scan(rows, inplace=True)
            pair_count, cols_count, data.static_capacity, reinforced = metadata.numpy().tolist()
            data.reinforced = bool(reinforced)
            data.pairs = gpu.empty((pair_count, 2), dtype=gpu.int32)
            data.contributions = gpu.empty(pair_count + 1, dtype=gpu.int32)
            data.columns = gpu.empty(cols_count, dtype=gpu.int32)
            kernels.pair_source_publish(
                *topology,
                elements,
                sources.as_cute(0),
                data.offsets.as_cute(0),
                data.contributions.as_cute(0),
                data.pairs.as_cute(1),
                data.columns.as_cute(0),
                membranes,
                stream,
            )
        else:
            data.pairs = keys.view(gpu.int32)
            data.contributions = data.offsets = data.rows
            data.columns = data.incidence
            data.static_capacity = 8 * soft
        data.pair_rows, data.tiles = material_row_tiles(data.pairs, soft, world.model.mpm is None)
