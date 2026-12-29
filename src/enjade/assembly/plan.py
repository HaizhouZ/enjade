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
        world = batch.worlds[0]
        model = world.model
        tri_count = len(model.data.tri_indices)
        edge_count = len(model.data.edge_indices)
        valid_edges = model.valid_edge_count
        tetrahedra = len(model.data.tet_indices)
        data = self.data = CompactMaterialData(
            tri_count=tri_count,
            edge_angles=gpu.empty((edge_count, len(batch.worlds)), dtype=gpu.float32),
            elements=gpu.empty((tri_count + valid_edges + tetrahedra, 17), dtype=gpu.uint32),
        )

        kernels = programs().assembly.preparation
        stream = gpu.current_stream().native_handle
        integers = batch.integration.integers.as_cute(1)
        elements = data.elements.as_cute(1)
        if data.tri_count or edge_count:
            data.material_error = gpu.empty((1,), dtype=gpu.int32).zero_()
            data.scales = gpu.empty((16,), dtype=gpu.float32)
            material = (integers, batch.integration.scalars.as_cute(1), data.scales.as_cute(0))
            reference = (data.edge_angles.as_cute(1), data.material_error.as_cute(0))
            kernels.scales(*material, data.tri_count, edge_count, stream)
            if data.tri_count:
                kernels.triangle_elements(*material, *reference, elements, data.tri_count, stream)
            if edge_count:
                flags = gpu.empty((edge_count,), dtype=gpu.int32)
                kernels.edge_inputs(*material, *reference, flags.as_cute(0), stream)
                if valid_edges:
                    device.scan(flags, inplace=True)
                    kernels.edge_elements(*material, elements, flags.as_cute(0), data.tri_count, stream)
        if tetrahedra:
            kernels.tetrahedron_elements(integers, elements, data.tri_count, valid_edges, tetrahedra, stream)


def material_ranges(rows):
    """Static CSR shares adjacent bounds. Split rows own independent intervals."""
    if rows.ndim == 1:
        rows = rows._view((len(rows)-1, 2), (1, 1))
    return rows.as_cute(1)


class MaterialPlanAlgo:
    data: MaterialConnectivityData[gpu.Tensor]

    def __init__(self, local=None, world=None, *, dynamic=False):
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
        sources = gpu.empty((corner_count + source_count,), dtype=gpu.int32)
        data.incidence = sources[:corner_count]
        data.sources = sources[corner_count:]
        row_storage = gpu.empty((2 * soft + 3 if total else soft + 2,), dtype=gpu.int32)
        rows = row_storage[: soft + 2]
        data.rows = rows[: soft + 1]
        elements = local.plan.elements.as_cute(1)
        data.pair_rows = gpu.empty((soft+1,), dtype=gpu.int32)
        tiled = world.model.mpm is None and soft > 0
        ends = gpu.empty((soft if tiled else 0,), dtype=gpu.int32)
        if not total:
            data.pairs = keys.view(gpu.int32)
            data.contributions = data.offsets = data.rows
            data.columns = data.incidence
            data.static_capacity = 8 * soft
            kernels.topology_keys(keys.as_cute(1), rows.as_cute(0), elements, sources.as_cute(0), 0, stream)
            kernels.tile_counts(rows.as_cute(0), sources.as_cute(0), data.pair_rows.as_cute(0),
                                ends.as_cute(0), stream)
            if tiled:
                device.scan(ends, inplace=True)
            segments = soft if tiled else 0
            data.tiles = gpu.empty((2, ((segments+3)//4)*32), dtype=gpu.int32)
            if segments:
                data.tiles.fill_(-1)
                kernels.row_tiles(data.pairs.as_cute(1), data.pair_rows.as_cute(0), ends.as_cute(0),
                                  data.tiles.as_cute(1), stream)
            return

        data.offsets = row_storage[soft+2:]
        metadata = sources[:5]
        order = device.OrderAlgo(keys)
        flags = gpu.empty((2, len(keys)), dtype=gpu.int32)
        topology = (keys.as_cute(1), order.result.as_cute(0), flags.as_cute(1), rows.as_cute(0))
        scan_flags = device.ScanAlgo(flags, inplace=True)
        scan_rows = device.ScanAlgo(rows, inplace=True)
        scan_ends = device.ScanAlgo(ends, inplace=True) if tiled else None

        metadata[3:4].zero_()
        kernels.topology_keys(keys.as_cute(1), rows.as_cute(0), elements, metadata.as_cute(0),
                              membranes, stream)
        order()
        kernels.pair_source_flags(*topology, data.offsets.as_cute(0), stream)
        scan_flags()
        kernels.capacity(rows.as_cute(0), flags.as_cute(1), metadata.as_cute(0), stream)
        scan_rows()
        kernels.tile_counts(data.offsets.as_cute(0), flags[0].as_cute(0), data.pair_rows.as_cute(0),
                            ends.as_cute(0), stream)
        if scan_ends is not None:
            scan_ends()
        if tiled:
            metadata[4:5].copy_(ends[-1:])
        else:
            metadata[4:5].zero_()
        pairs, columns, data.static_capacity, reinforced, segments = metadata.numpy().tolist()
        data.reinforced = bool(reinforced)
        data.pairs = gpu.empty((pairs, 2), dtype=gpu.int32)
        data.contributions = gpu.empty((pairs+1,), dtype=gpu.int32)
        data.columns = gpu.empty((columns,), dtype=gpu.int32)
        data.tiles = gpu.empty((2, ((segments+3)//4)*32), dtype=gpu.int32)

        kernels.pair_source_publish(
            *topology, elements, sources.as_cute(0), data.offsets.as_cute(0),
            data.contributions.as_cute(0), data.pairs.as_cute(1), data.columns.as_cute(0),
            membranes, stream,
        )
        if segments:
            data.tiles.fill_(-1)
            kernels.row_tiles(data.pairs.as_cute(1), data.pair_rows.as_cute(0), ends.as_cute(0),
                              data.tiles.as_cute(1), stream)

        if not dynamic:
            return

        from enjade.model.mesh import arange

        # A vertex split partitions the original corner interval. Disjoint
        # bounds keep all other rows stable, including already split rows.
        capacity = world.mesh_budget.material_capacity(soft, corner_count)
        workers = world.mesh_budget.workers(soft)
        offsets = gpu.empty((soft, 2), dtype=gpu.int32)
        offsets[:, 0].copy_(data.offsets[:-1])
        offsets[:, 1].copy_(data.offsets[1:])
        data.offsets = offsets
        data.incidence = data.incidence.clone()
        data.rows = gpu.empty_like(offsets)
        data.pair_rows = gpu.empty_like(offsets)
        data.pairs = gpu.empty((capacity, 2), dtype=gpu.int32)
        data.columns = gpu.empty(capacity, dtype=gpu.int32)
        data.sources = gpu.empty_like(data.columns)
        data.contributions = gpu.empty_like(data.pairs)
        data.tiles = gpu.empty((2, capacity if tiled else 0), dtype=gpu.int32)
        data.static_capacity = 8*soft + 2*capacity
        dirty = gpu.zeros(soft, dtype=gpu.int32)
        scratch = gpu.empty_like(data.incidence)
        queue = gpu.empty(soft+1, dtype=gpu.int32)
        queue[1:].copy_(arange(soft))
        queue[:1].fill_(soft)
        stars = (local.plan.elements.view("int32"), offsets, data.incidence)

        def emit(stream, degrees):
            kernels.publish_rows(
                *(t.as_cute() for t in (*stars, dirty, queue, data.rows, data.columns,
                                        data.pair_rows, data.pairs, data.contributions, data.sources, data.tiles, degrees)),
                membranes, workers, stream,
            )

        def refresh(events, count, first, degrees):
            stream = gpu.current_stream().native_handle
            queue[:1].zero_()
            kernels.partition(
                *(t.as_cute() for t in (*stars, scratch, dirty, queue, events, count)),
                first, membranes, workers, stream,
            )
            emit(stream, degrees)

        emit(stream, dirty[:0])
        self.refresh = refresh
