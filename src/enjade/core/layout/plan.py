"""Runtime material storage and preparation scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from enjade.core.data import IntegrationData

from cutlass import cute
from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import assembly_setup_kernels
from enjade.core import prepare as device
from enjade.core.state import Lifetime, StateRecord

TensorT = TypeVar("TensorT", gpu.Tensor, cute.Tensor)
SizeT = TypeVar("SizeT", int, cute.SymInt)


@dataclass(eq=False)
class MaterialReferenceData[TensorT: (gpu.Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER, conditional="scales"
):
    scales: TensorT = field(init=False)
    edge_angles: TensorT


@dataclass(eq=False)
class MaterialTopologyData[
    TensorT: (gpu.Tensor, cute.Tensor),
    SizeT: (int, cute.SymInt),
](StateRecord, lifetime=Lifetime.SOLVER):
    elements: TensorT
    tri_count: SizeT


@dataclass(eq=False)
class MaterialConnectivityData[TensorT: (gpu.Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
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
    MaterialReferenceData[TensorT],
    MaterialTopologyData[TensorT, SizeT],
    lifetime=Lifetime.SOLVER,
    conditional=("material_error"),
):
    material_error: TensorT = field(init=False)

    @staticmethod
    def prepare(
        integration: IntegrationData[gpu.Tensor],
        *,
        worlds: int,
        tri_count: int,
        edge_count: int,
        valid_edges: int,
        tetrahedra: int,
    ) -> CompactMaterialData[gpu.Tensor, int]:
        data: CompactMaterialData[gpu.Tensor, int] = CompactMaterialData(
            tri_count=tri_count,
            edge_angles=gpu.empty((edge_count, worlds), dtype=gpu.float32),
            elements=gpu.empty(
                (tri_count + valid_edges + tetrahedra, 17), dtype=gpu.uint32
            ),
        )

        kernels = assembly_setup_kernels().kernel
        stream = gpu.current_stream().native_handle
        integers = integration.integers.as_cute(1)
        elements = data.elements.as_cute(1)
        if data.tri_count or edge_count:
            data.material_error = gpu.empty((1,), dtype=gpu.int32).zero_()
            data.scales = gpu.empty((16,), dtype=gpu.float32)
            material = (
                integers,
                integration.scalars.as_cute(1),
                data.scales.as_cute(0),
            )
            reference = (data.edge_angles.as_cute(1), data.material_error.as_cute(0))
            kernels.assembly_preparation_scales(
                *material, data.tri_count, edge_count, stream
            )
            if data.tri_count:
                kernels.assembly_preparation_triangle_elements(
                    *material, *reference, elements, data.tri_count, stream
                )
            if edge_count:
                flags = gpu.empty((edge_count,), dtype=gpu.int32)
                kernels.assembly_preparation_edge_inputs(
                    *material, *reference, flags.as_cute(0), stream
                )
                if valid_edges:
                    device.scan(flags, inplace=True)
                    kernels.assembly_preparation_edge_elements(
                        *material, elements, flags.as_cute(0), data.tri_count, stream
                    )
        if tetrahedra:
            kernels.assembly_preparation_tetrahedron_elements(
                integers, elements, data.tri_count, valid_edges, tetrahedra, stream
            )

        return data


def material_ranges(rows: gpu.Tensor) -> cute.Tensor:
    """Expose adjacent CSR offsets as a zero-copy view of row intervals."""
    return rows.strided_view((len(rows) - 1, 2), (1, 1)).as_cute(1)


class MaterialGeometry(Protocol):
    @property
    def soft_vertex_count(self) -> int: ...
    @property
    def mpm(self) -> object | None: ...


class MaterialPlanInput(Protocol):
    @property
    def model(self) -> MaterialGeometry: ...
    @property
    def material_revision(self) -> int: ...
    @property
    def input_key(self) -> int | None: ...


class MaterialPlanAlgo:
    data: MaterialConnectivityData[gpu.Tensor]

    def __init__(
        self, plan: MaterialTopologyData[gpu.Tensor, int], world: MaterialPlanInput
    ):
        data = self.data = MaterialConnectivityData()
        kernels = assembly_setup_kernels().kernel
        stream = gpu.current_stream().native_handle
        soft = world.model.soft_vertex_count
        membranes = plan.tri_count
        total = len(plan.elements)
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
        elements = plan.elements.as_cute(1)
        data.pair_rows = gpu.empty((soft + 1,), dtype=gpu.int32)
        tiled = world.model.mpm is None and soft > 0
        ends = gpu.empty((soft if tiled else 0,), dtype=gpu.int32)
        if not total:
            data.pairs = keys.view(gpu.int32)
            data.contributions = data.offsets = data.rows
            data.columns = data.incidence
            data.static_capacity = 8 * soft
            kernels.assembly_preparation_topology_keys(
                keys.as_cute(1),
                rows.as_cute(0),
                elements,
                sources.as_cute(0),
                0,
                stream,
            )
            kernels.assembly_preparation_tile_counts(
                rows.as_cute(0),
                sources.as_cute(0),
                data.pair_rows.as_cute(0),
                ends.as_cute(0),
                stream,
            )
            if tiled:
                device.scan(ends, inplace=True)
            segments = soft if tiled else 0
            data.tiles = gpu.empty((2, ((segments + 3) // 4) * 32), dtype=gpu.int32)
            if segments:
                data.tiles.fill_(-1)
                kernels.assembly_preparation_row_tiles(
                    data.pairs.as_cute(1),
                    data.pair_rows.as_cute(0),
                    ends.as_cute(0),
                    data.tiles.as_cute(1),
                    stream,
                )
            return

        data.offsets = row_storage[soft + 2 :]
        metadata = sources[:5]
        order = device.OrderAlgo(keys)
        flags = gpu.empty((2, len(keys)), dtype=gpu.int32)
        topology = (
            keys.as_cute(1),
            order.result.as_cute(0),
            flags.as_cute(1),
            rows.as_cute(0),
        )
        scan_flags = device.ScanAlgo(flags, inplace=True)
        scan_rows = device.ScanAlgo(rows, inplace=True)
        scan_ends = device.ScanAlgo(ends, inplace=True) if tiled else None

        metadata[3:4].zero_()
        kernels.assembly_preparation_topology_keys(
            keys.as_cute(1),
            rows.as_cute(0),
            elements,
            metadata.as_cute(0),
            membranes,
            stream,
        )
        order()
        kernels.assembly_preparation_pair_source_flags(
            *topology, data.offsets.as_cute(0), stream
        )
        scan_flags()
        kernels.assembly_preparation_capacity(
            rows.as_cute(0), flags.as_cute(1), metadata.as_cute(0), stream
        )
        scan_rows()
        kernels.assembly_preparation_tile_counts(
            data.offsets.as_cute(0),
            flags[0].as_cute(0),
            data.pair_rows.as_cute(0),
            ends.as_cute(0),
            stream,
        )
        if scan_ends is not None:
            scan_ends()
        if tiled:
            metadata[4:5].copy_(ends[-1:])
        else:
            metadata[4:5].zero_()
        with allow_host_comm(
            reason="Size the compiled mesh layout from aggregate counts"
        ):
            pairs, columns, data.static_capacity, reinforced, segments = (
                metadata.numpy().tolist()
            )
        data.reinforced = bool(reinforced)
        data.pairs = gpu.empty((pairs, 2), dtype=gpu.int32)
        data.contributions = gpu.empty((pairs + 1,), dtype=gpu.int32)
        data.columns = gpu.empty((columns,), dtype=gpu.int32)
        data.tiles = gpu.empty((2, ((segments + 3) // 4) * 32), dtype=gpu.int32)

        kernels.assembly_preparation_pair_source_publish(
            *topology[:3],
            elements,
            sources.as_cute(0),
            data.offsets.as_cute(0),
            data.contributions.as_cute(0),
            data.pairs.as_cute(1),
            data.columns.as_cute(0),
            topology[3],
            membranes,
            stream,
        )
        if segments:
            data.tiles.fill_(-1)
            kernels.assembly_preparation_row_tiles(
                data.pairs.as_cute(1),
                data.pair_rows.as_cute(0),
                ends.as_cute(0),
                data.tiles.as_cute(1),
                stream,
            )
