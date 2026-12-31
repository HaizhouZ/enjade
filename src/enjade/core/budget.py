# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Cold-path launch policies. Scheduling limits never truncate a queue."""

from __future__ import annotations

from collections.abc import Sequence, Sized
from dataclasses import dataclass
from enum import Enum, auto
from math import ceil, prod
from typing import Protocol


class TopologyParticles(Protocol):
    @property
    def nodes(self) -> int: ...


class TopologyModel(Protocol):
    @property
    def mpm(self) -> TopologyParticles | None: ...


class TopologyWorld(Protocol):
    @property
    def n(self) -> int: ...
    @property
    def model(self) -> TopologyModel: ...
    @property
    def tree_specs(self) -> Sequence[tuple[int, int, tuple[int, ...]]]: ...


class BudgetDeviceProperties(Protocol):
    @property
    def multi_processor_count(self) -> int: ...

    @property
    def max_threads_per_sm(self) -> int: ...


class PackingInput(Protocol):
    @property
    def soft(self) -> int: ...

    @property
    def bodies(self) -> int: ...

    @property
    def static_work(self) -> int: ...

    @property
    def support_bound(self) -> int: ...


class GridStorageInput(Protocol):
    @property
    def nodes(self) -> int: ...
    @property
    def split_grid(self) -> bool: ...


class TransferSettings(Protocol):
    @property
    def nodes(self) -> int: ...


class TransferInput(Protocol):
    @property
    def settings(self) -> TransferSettings: ...
    @property
    def x(self) -> Sized: ...
    @property
    def occupied_bins(self) -> int: ...


class GridLimitSettings(Protocol):
    @property
    def local_dat(self) -> bool: ...


class GridLimitParticles(Protocol):
    @property
    def settings(self) -> GridLimitSettings: ...


class GridLimitContact(Protocol):
    @property
    def self_contact(self) -> bool: ...


class GridLimitModel(Protocol):
    @property
    def mpm(self) -> GridLimitParticles | None: ...
    @property
    def mpm_point_pairs(self) -> bool: ...
    @property
    def soft_vertex_count(self) -> int: ...
    @property
    def contact(self) -> GridLimitContact: ...
    @property
    def analytic_collision(self) -> bool: ...
    @property
    def planes(self) -> Sized: ...
    @property
    def bodies(self) -> Sized: ...
    def collision_surfaces(self) -> tuple[Sized, Sized]: ...


class FluidStorageSettings(Protocol):
    @property
    def box(self) -> tuple[float, float, float]: ...
    @property
    def spacing(self) -> float: ...
    @property
    def link_capacity(self) -> int: ...
    @property
    def sparse(self) -> bool: ...
    @property
    def air_density(self) -> float: ...
    @property
    def sort_particles(self) -> bool: ...


class RigidBatchOptions(Protocol):
    @property
    def outer_speed(self) -> float | None: ...
    @property
    def inner_rtol(self) -> float | None: ...
    @property
    def joint_dat(self) -> bool: ...
    @property
    def affine_bodies(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class MeshBudget:
    sms: int
    threads_per_sm: int
    concurrent: int

    @classmethod
    def device(cls, props: BudgetDeviceProperties, concurrent: int) -> MeshBudget:
        return cls(props.multi_processor_count, props.max_threads_per_sm, concurrent)

    @property
    def blocks(self) -> int:
        """One device wave of 128-thread grid-stride workers."""
        return self.sms * (self.threads_per_sm // 128)

    @property
    def share(self) -> int:
        return max(1, self.blocks // self.concurrent)

    def capture_span(self, connections: int) -> int:
        """Group worlds sharing submission queues into the same step graph.

        pre: self.concurrent >= 1 and connections >= 1
        post: 1 <= _ <= self.concurrent
        post: 2 * self.concurrent > connections or _ == 1
        """
        # Independent launches need headroom for internal graph parallelism.
        # Pair adjacent worlds at saturation. Beyond one wave, keep each
        # wave together so that launches do not contend for the same queues.
        if self.concurrent <= connections // 2:
            return 1
        if self.concurrent <= connections:
            return min(2, self.concurrent)
        return connections

    @staticmethod
    def grid_nodes(particles: int, available: int, capacity: int | None) -> int:
        """Two cell centers along each axis share three grid nodes.

        pre: particles > 0 and available > 0 and (capacity is None or capacity > 0)
        post: 0 < _ <= available and _ <= 27 * particles
        post: capacity is None or _ <= capacity
        post: _ == available or _ == capacity or _ == 27 * particles
        """
        limit = min(available, 27 * particles)
        return limit if capacity is None else min(limit, capacity)

    @staticmethod
    def topology_blocks(world: TopologyWorld) -> int:
        # Model.add_mpm masks out the whole grid prefix. Growing the grid
        # reserve adds solver rows, never vertices to the VT/EE frontier.
        m = world.model.mpm
        vertices = world.n - (m.nodes if m is not None else 0)
        entries = vertices + sum(
            (3 if kind == 0 else 2) * levels[0] for kind, _, levels in world.tree_specs
        )
        return max(1, (entries + 127) // 128)

    def contact_grid(self, world: TopologyWorld) -> int:
        return min(self.share, self.topology_blocks(world))

    def trial_grid(
        self,
        vectors: int,
        planes: int,
        vertices: int,
        adaptive: bool,
        split: bool,
        tiles: int,
    ) -> int:
        """Budget contact workers at the same granularity as plane work.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: vectors >= 0 and planes >= 0 and vertices >= 0 and tiles > 0
        post: vectors + (3 if split else 1) * (planes + 1) <= _ <= vectors + (3 if split else 1) * (planes + tiles)
        """
        groups = 3 if split else 1
        workers = tiles
        if adaptive:
            workers = min(workers, self.share, max(1, (vertices + 31) // 32))
        return vectors + groups * (planes + workers)

    def response_grid(self, contact_grid: int) -> int:
        """Bound grid-stride contact rows by topology, fair share and latency hiding.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: contact_grid > 0
        post: 1 <= _ <= min(contact_grid, 2 * self.sms) and _ in (contact_grid, 2 * self.sms)
        """
        # Two 128-thread blocks per SM cover the independent response rows.
        # contact_grid already accounts for concurrency and mesh incidence.
        return min(contact_grid, 2 * self.sms)

    def workers(self, items: int, lanes: int = 1, *, threads: int = 128) -> int:
        """Grid-stride blocks. The share limits occupancy, never coverage.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: items >= 0 and lanes > 0 and threads > 0
        post: 1 <= _ <= self.share
        """
        return min(self.share, max(1, (items * lanes + threads - 1) // threads))

    def warp_grid(self, rows: int) -> int:
        return self.workers(rows, 32)

    def query_grid(self, warps: int) -> int:
        """Let hardware balance irregular mesh queries when no other world shares the GPU.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: warps > 0
        post: _ == ((warps + 3) // 4 if self.concurrent == 1 else min(self.share, (warps + 3) // 4))
        """
        if self.concurrent == 1:
            return (warps + 3) // 4
        return self.warp_grid(warps)

    def resident_workers(self, demand: int) -> int:
        """Share a cooperative wave across worlds without truncating the queue.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: demand > 0
        post: 1 <= _ <= min(demand, self.share)
        """
        # At batch saturation the ordinary 128-thread share already scales
        # with world count. Dividing the cooperative wave again starves long rows.
        width = min(self.concurrent, _MIN_CONCURRENT)
        return min(demand, self.share, (self.sms + width - 1) // width)

    def mesh_partitions(self, threads: int) -> int:
        return min(3, self.threads_per_sm // threads)

    def resident_rows(
        self, nodes: int, grid_nodes: int, static_work: int
    ) -> tuple[int, int]:
        """Return lanes per sparse row and worker demand before PCR splitting."""
        if grid_nodes == nodes:
            return 0, self.workers(nodes)
        if grid_nodes:
            # Independent cell products occupy the first ceil(grid / 32) warps.
            return 32, self.warp_grid(nodes + (grid_nodes + 31) // 32)
        lanes = 32 if static_work >= 32 * nodes else 1
        return lanes, self.workers(nodes, lanes)

    def parallel_jacobi(self, pcr_workers: int) -> int:
        """Reserve the PCR wave first. Zero keeps the fused residual update.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: pcr_workers >= 0
        post: _ >= 0 and (_ == 0 or _ + pcr_workers == self.share)
        post: self.overlap_bulk or _ == 0
        """
        if not self.overlap_bulk:
            return 0
        return max(0, self.share - pcr_workers)

    def joint_workers(self, rows: int) -> int:
        """pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: rows >= 0
        post: 1 <= _ <= min(128, self.share)
        """
        return min(
            128, max(1, self.sms // self.concurrent), max(1, (rows + 1023) // 1024)
        )

    def joint_resident(
        self, passes: int, primal: bool, max_threads: int, worlds: int
    ) -> int:
        """pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: passes >= 0 and worlds > 0
        post: 0 <= _ <= 8
        post: _ == 0 or _ + 1 <= self.sms // self.concurrent
        post: _ == 0 or (not primal and passes > 0 and passes % 2 == 0 and worlds == 1)
        """
        # Each cooperative grid handles one world and reserves one block for propagation.
        if primal or worlds != 1 or passes <= 0 or passes % 2 or max_threads < 1024:
            return 0
        return min(8, max(0, self.sms // self.concurrent - 1))

    def fluid_grids(self, cells: int, particles: int, air: bool) -> tuple[int, int]:
        """pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: cells > 0 and particles >= 0
        post: 1 <= _[1] <= _[0] <= self.share
        """
        # The MAC grid and pressure iterations visit different work queues.
        # With air enabled every cell can contribute a pressure unknown.
        grid = min(1024, self.workers(cells))
        pressure = min(256, grid if air else min(grid, self.workers(particles)))
        return grid, self.resident_workers(pressure)

    def local_rows(
        self, grid: int, samples: int, independent: int, columns: int, shared_bytes: int
    ) -> tuple[int, bool]:
        """Plan a four-endpoint contact queue and two Jacobi vectors.

        Queue length remains device-owned. Only small topologies that fit
        one 256-thread block can relax in shared memory. The device share
        limits parallel workers, never the size of the shared allocation.
        """
        work = 4 * samples + independent
        blocks = self.response_grid(min(grid, max(1, (work + 127) // 128)))
        return blocks, work <= 256 and 2 * columns * 4 <= shared_bytes

    @staticmethod
    def grid_pairs(particles: int, capacity: int | None) -> int:
        # A pair is stored once, with at most three factored PCG rows.
        return min(particles * (particles - 1) // 2, capacity or 8 * particles)

    @staticmethod
    def grid_storage(
        m: GridStorageInput,
        fem_count: int,
        bodies: int,
        columns: int,
        contacts: int,
        planes: int,
        parts: int = 2,
    ) -> tuple[int, tuple[int, int], int]:
        """BSR capacity, adjacency bit shape and packed words per MPM grid row."""
        size = m.nodes
        tail = fem_count + parts * bodies
        split = m.split_grid
        if not tail and not (planes and split):
            return (14 * size if planes else 1), (1, 1), 0
        nodes = size + tail
        # A cell couples a 3x3x3 neighbourhood. A VT/EE row has at most
        # four samples, each lifting to at most four independent nodes.
        # Count both directions since the lower half stores transpose refs.
        per_contact = 16 if parts == 4 else (10 if bodies else 7)
        capacity = min(
            nodes * nodes,
            27 * size
            + fem_count
            + columns
            + (parts * bodies) ** 2
            + per_contact**2 * contacts,
        )
        words = (nodes + 31) // 32
        # One 27-node stencil per field, then all non-grid columns.
        # Bound both halves of the symmetric BSR.
        span = (64 if split else 27) + tail
        grid_words = (span + 31) // 32
        capacity = min(capacity, span * size + tail * nodes)
        return capacity, (1, size * grid_words + tail * words), grid_words

    @staticmethod
    def requires_local_grid_contact(model: GridLimitModel) -> bool:
        """Mesh topologies that require independent grid contact inequalities."""
        m = model.mpm
        return (
            m is not None
            and model.soft_vertex_count > 0
            and model.contact.self_contact
            and not model.analytic_collision
            and any(len(rows) for rows in model.collision_surfaces())
        )

    @staticmethod
    def needs_grid_preclip(model: GridLimitModel) -> bool:
        """Clip swept particle pairs and analytic contacts before mesh DAT."""
        m = model.mpm
        return m is not None and (
            model.mpm_point_pairs
            or (m.settings.local_dat and bool(len(model.planes) or model.bodies))
        )

    @classmethod
    def standalone_grid_limits(cls, model: GridLimitModel) -> bool:
        return cls.needs_grid_preclip(model) and (
            bool(model.bodies)
            or getattr(model, "rod_sections", None) is None
            or model.mpm_point_pairs
        )

    @staticmethod
    def section_storage(sections: int, longest: int, coupled: bool) -> tuple[int, bool]:
        # The cached PCR application stores two banks of 128 six-vectors
        # in a CTA. Longer systems alternate between two full factor arrays.
        cache = coupled and sections <= 128
        return (1 + (longest - 1).bit_length() if cache else 2), cache

    @staticmethod
    def fluid_storage(
        settings: FluidStorageSettings, particles: int, faces: int
    ) -> tuple[tuple[int, ...], int, int, int, int]:
        """MAC cells, swept triangle links, packed tile queue and particle order.

        Even a moving face visits each cell at most once per binning pass.
        Keep the requested ceiling and the native overflow diagnostic.
        """
        grid = tuple(
            ceil(length / settings.spacing - 1e-7) + 2 for length in settings.box
        )
        cells = prod(grid)
        links = max(1, min(settings.link_capacity, faces * cells))
        tiles = 0
        if settings.sparse and not settings.air_density:
            tiles = 1 + 2 * prod((n + d - 1) // d for n, d in zip(grid, (8, 4, 4)))
        order = particles + 1024 if settings.sort_particles and particles >= 8192 else 0
        # MAC face state uses 27 scalars per cell, triangle links use two
        # indices, and xyz arrays use three scalars per element.
        if (
            max(
                27 * cells,
                cells + particles,
                3 * particles,
                2 * links,
                tiles,
                order,
                3 * faces,
            )
            >= 2**31
        ):
            raise ValueError("ST-FLIP storage exceeds native int32 indexing")
        return grid, cells, links, tiles, order

    @staticmethod
    def bin_transfer(m: TransferInput) -> bool:
        """Amortize the sort and cell scan only for dense particle grids."""
        cfg = m.settings
        particles = len(m.x)
        cells = (cfg.nodes - 1) ** 3
        return particles >= 4 * m.occupied_bins and cells <= 4 * particles

    @property
    def overlap_bulk(self) -> bool:
        # At batch saturation, fork across worlds instead of nesting a
        # fork/join around every contact index and material update.
        return self.concurrent < _MIN_CONCURRENT

    def batch_rigid(self, options: RigidBatchOptions, *, dynamic: bool) -> bool:
        # Plane-only adaptive solves retain the original assembly order.
        # Cached pairs already support both fixed and adaptive assembly.
        adaptive = options.outer_speed is not None or options.inner_rtol is not None
        return (
            self.concurrent >= _MIN_CONCURRENT
            and options.joint_dat
            and options.affine_bodies
            and (dynamic or not adaptive)
        )

    def filter_grid(self, default: int) -> int:
        # Empirical floor for stacked meshes, where one vertex can
        # generate many pairs. The filter kernel caps its grid at 512.
        return max(default, min(512, 3 * self.sms // self.concurrent))

    def direct_search(self, world: TopologyWorld) -> bool:
        # When a full batch fits one block per SM, the guard and page
        # selection cost more launches than a direct BVH pass saves.
        return (
            self.concurrent >= _MIN_CONCURRENT
            and self.topology_blocks(world) * _MIN_CONCURRENT <= self.sms
        )

    def page_grids(self, world: TopologyWorld) -> tuple[int, int] | None:
        # Scale the work estimate before imposing the device limit. When
        # both tiers fill the available share, capture only one launch.
        demand = self.topology_blocks(world)
        low = min(self.share, (demand + 1) // 2)
        high = min(self.share, demand)
        if self.concurrent == 1 or low == high or self.direct_search(world):
            return None
        return low, high

    @staticmethod
    def particle_frontier(mpm: object | None) -> bool:
        return mpm is not None

    def supports_grid(self, queries: int, capacity: int) -> bool:
        # The 128-thread search CTA carries four independent query warps.
        return 4 * self.sms <= queries <= capacity

    def cell_frontier(self, faces: int, shape: tuple[int, int, int]) -> tuple[int, int]:
        # One warp per 4x4x4 tile. Use the sparse search crossover since
        # every tile is queried, including those far from all walls.
        tiles = prod((n + 3) // 4 for n in shape)
        return self.frontier(faces, tiles, None, cells=True)[0], self.warp_grid(tiles)

    def frontier(
        self, leaves: int, queries: int, pairs: int | None, *, cells: bool = False
    ) -> tuple[int, int]:
        """Return the number of bins and query warps. Zero bins uses Morton groups."""
        # A compact frontier fits one 32-leaf Morton group per SM. Dense
        # rows (more than a page per query) favor bins unless all their
        # work fits with the maximum query parallelism.
        if queries <= 0:
            raise ValueError("A grid frontier requires at least one query")
        dense = not cells and (pairs is None or pairs > 16 * queries)
        spare = (self.share * 4) // queries
        warps = 1 << min(3, max(0, spare.bit_length() - 1))
        if not dense and leaves <= 32 * self.sms:
            return 0, 1
        if dense and leaves <= 16 * self.sms and warps == 8:
            return 0, warps
        # One warp probes up to 32 cells per stripe. Two warps cover
        # even a 4x4x4 window in one probe round for inexpensive rows.
        return max(64, 1 << (leaves - 1).bit_length()), warps if dense else min(
            warps, 2
        )


# These are launch cost crossovers, independent of model identity.
_MIN_CONCURRENT = 8
_MAX_INLINE_SWEEPS = 4
_MAX_PROXY_FACES = 40


class RigidSchedule(Enum):
    """Separate shared solver scheduling from contact queue ownership."""

    GENERAL = auto()
    PLANES = auto()
    FLAT_PAIRS = auto()

    @property
    def flat_pairs(self) -> bool:
        return self is RigidSchedule.FLAT_PAIRS

    @property
    def parallel(self) -> bool:
        return self is not RigidSchedule.GENERAL

    @classmethod
    def select(
        cls,
        *,
        eligible: bool,
        dynamic: bool,
        faces: int,
        capacity: int,
        proxy_tree: bool,
        predict: bool,
    ) -> RigidSchedule:
        if not eligible:
            return cls.GENERAL
        if not dynamic:
            return cls.PLANES
        # Flat storage must cover even the all-overlap case. Mixed VT/EE
        # producers and predicted searches retain their native traversal.
        flat = (
            proxy_tree
            and not predict
            and 1 < faces <= _MAX_PROXY_FACES
            and faces * (faces - 1) // 2 <= capacity
        )
        return cls.FLAT_PAIRS if flat else cls.GENERAL

    def inline(self, count: int, adaptive: bool) -> bool:
        return self.parallel and not adaptive and count <= _MAX_INLINE_SWEEPS


def packing_work(data: PackingInput, blocks: int, concurrent: int, sms: int) -> int:
    """Choose the PCG admission estimate without changing allocated support."""
    if (
        data.soft == 0
        and data.bodies
        and blocks <= concurrent
        and concurrent * blocks <= sms
    ):
        return data.static_work
    return data.support_bound
