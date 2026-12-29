# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Cold-path launch policies. Scheduling limits never truncate a queue."""

from dataclasses import dataclass
from enum import Enum, auto
from math import ceil, prod


TRIAL_CONTACT_TILES = 128
PARTITION_THREADS = 288


@dataclass(frozen=True, slots=True)
class MeshBudget:
    sms: int
    threads_per_sm: int
    concurrent: int

    @classmethod
    def device(cls, props, concurrent):
        return cls(props.multi_processor_count, props.max_threads_per_sm, concurrent)

    @property
    def blocks(self):
        """One device wave of 128-thread grid-stride workers."""
        return self.sms * (self.threads_per_sm // 128)

    @property
    def share(self):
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
    def topology_capacity(used: int, capacity: int = 0) -> int:
        """Retain a live allocation, otherwise reserve a warp-aligned growth span.

        pre: used >= 0 and capacity >= 0
        post: _ >= used and _ >= capacity
        post: used > capacity or _ == capacity
        post: used <= capacity or _ % 32 == 0
        """
        if used <= capacity:
            return capacity
        return ((used + min(65536, max(32, used // 4)) + 31) // 32) * 32

    @staticmethod
    def fem_slots(vertices: int, corners: int) -> int:
        """At complete separation each corner owns exactly one vertex.

        pre: 0 <= vertices <= corners
        post: _ >= 0 and _ + vertices == corners
        """
        return corners - vertices

    @staticmethod
    def fem_surface(cells: int, solid: bool) -> tuple[int, int]:
        """Maximum exposed faces and edges when all elements separate."""
        return (4*cells, 6*cells) if solid else (cells, 3*cells)

    @staticmethod
    def material_capacity(nodes: int, corners: int) -> int:
        """Every corner has at most four peers. Isolated nodes need a diagonal."""
        return nodes + 4*corners

    @staticmethod
    def fractured_features(dofs: int, corners: int, faces: int, edges: int, pairs: int, vertices: int) -> int:
        """Exposure of coincident material vertices after a tet split.

        pre: min(dofs, corners, faces, edges) >= 0 and pairs >= vertices > 0
        post: _ >= max(dofs, corners, dofs // 3 + faces + edges)
        """
        return max(dofs, corners, (dofs // 3 + faces + edges) * pairs // vertices)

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
    def topology_blocks(world):
        # Model.add_mpm masks out the whole grid prefix. Growing the grid
        # reserve adds solver rows, never vertices to the VT/EE frontier.
        m = world.model.mpm
        vertices = world.n - (m.nodes if m is not None else 0)
        entries = vertices + sum((3 if kind == 0 else 2) * levels[0] for kind, _, levels in world.tree_specs)
        return max(1, (entries + 127) // 128)

    def contact_grid(self, world):
        return min(self.share, self.topology_blocks(world))

    def trial_grid(self, vectors: int, planes: int, vertices: int, adaptive: bool, split: bool) -> int:
        """Budget contact workers at the same granularity as plane work.

        pre: self.sms > 0 and self.threads_per_sm >= 128 and self.concurrent > 0
        pre: vectors >= 0 and planes >= 0 and vertices >= 0
        post: vectors + (3 if split else 1) * (planes + 1) <= _ <= vectors + (3 if split else 1) * (planes + TRIAL_CONTACT_TILES)
        """
        groups = 3 if split else 1
        workers = TRIAL_CONTACT_TILES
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

    def warp_grid(self, rows):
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

    @property
    def mesh_partitions(self):
        return min(3, self.threads_per_sm // PARTITION_THREADS)

    def resident_rows(self, nodes, grid_nodes, static_work):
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
        return min(128, max(1, self.sms // self.concurrent), max(1, (rows + 1023) // 1024))

    def joint_resident(self, passes: int, primal: bool, max_threads: int, worlds: int) -> int:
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

    def local_rows(self, grid, samples, independent, columns, shared_bytes):
        """Plan a four-endpoint contact queue and two Jacobi vectors.

        Queue length remains device-owned. Only small topologies that fit
        one 256-thread block can relax in shared memory. The device share
        limits parallel workers, never the size of the shared allocation.
        """
        work = 4 * samples + independent
        blocks = self.response_grid(min(grid, max(1, (work + 127) // 128)))
        return blocks, work <= 256 and 2 * columns * 4 <= shared_bytes

    @staticmethod
    def grid_storage(m, fem_count, bodies, columns, contacts, planes, parts=2):
        """BSR capacity, adjacency bit shape and packed words per MPM grid row."""
        size = m.nodes
        tail = fem_count + parts * bodies
        if not tail:
            return (14 * size if planes else 1), (1, 1), 0
        nodes = size + tail
        # A cell couples a 3x3x3 neighbourhood. A VT/EE row has at most
        # four samples, each lifting to at most four independent nodes.
        # Count both directions since the lower half stores transpose refs.
        per_contact = 16 if parts == 4 or m.skin_count else (10 if bodies else 7)
        capacity = min(
            nodes * nodes,
            27 * size + fem_count + columns
            + (parts * bodies) ** 2 + per_contact**2 * contacts,
        )
        words = (nodes + 31) // 32
        if m.skin_count:
            return capacity, (nodes, words), 0
        # Grid rows see a 27-neighbour stencil plus all non-grid columns.
        # Bound both halves of the symmetric BSR.
        span = 27 + tail
        grid_words = (span + 31) // 32
        capacity = min(capacity, span * size + tail * nodes)
        return capacity, (1, size * grid_words + tail * words), grid_words

    @staticmethod
    def requires_local_grid_contact(model):
        """Mesh topologies that require independent grid contact inequalities."""
        m = model.mpm
        return (
            m is not None and model.soft_vertex_count > 0
            and model.contact.self_contact and not model.analytic_collision
            and any(len(rows) for rows in model.collision_surfaces())
        )

    @staticmethod
    def needs_grid_preclip(model):
        """Clip analytic contacts before mesh DAT."""
        m = model.mpm
        return m is not None and m.settings.local_dat and bool(len(model.planes) or model.bodies)

    @classmethod
    def standalone_grid_limits(cls, model):
        return cls.needs_grid_preclip(model) and (
            bool(model.bodies) or getattr(model, "rod_sections", None) is None
        )

    @staticmethod
    def section_storage(sections, longest, coupled):
        # The cached PCR application stores two banks of 128 six-vectors
        # in a CTA. Longer systems alternate between two full factor arrays.
        cache = coupled and sections <= 128
        return (1 + (longest - 1).bit_length() if cache else 2), cache

    @staticmethod
    def fluid_storage(settings, particles, faces):
        """MAC cells, swept triangle links, packed tile queue and particle order.

        Even a moving face visits each cell at most once per binning pass.
        Keep the requested ceiling and the native overflow diagnostic.
        """
        grid = tuple(ceil(length / settings.spacing - 1e-7) + 2 for length in settings.box)
        cells = prod(grid)
        links = max(1, min(settings.link_capacity, faces * cells))
        tiles = 0
        if settings.sparse and not settings.air_density:
            tiles = 1 + 2 * prod((n + d - 1) // d for n, d in zip(grid, (8, 4, 4)))
        order = particles + 1024 if settings.sort_particles and particles >= 8192 else 0
        if max(cells + max(cells, particles), links, tiles, order, faces) >= 2**31:
            raise ValueError("ST-FLIP storage exceeds native int32 indexing")
        return grid, cells, links, tiles, order

    @staticmethod
    def bin_transfer(m):
        """Amortize the sort and cell scan only for dense particle grids."""
        cfg = m.settings
        particles = len(m.x)
        cells = (cfg.nodes - 1) ** 3
        return particles >= 4 * m.occupied_bins and cells <= 4 * particles

    @property
    def overlap_bulk(self):
        # At batch saturation, fork across worlds instead of nesting a
        # fork/join around every contact index and material update.
        return self.concurrent < _MIN_CONCURRENT

    def batch_rigid(self, options, *, dynamic):
        # Plane-only adaptive solves retain the original assembly order.
        # Cached pairs already support both fixed and adaptive assembly.
        adaptive = options.outer_speed is not None or options.inner_rtol is not None
        return (self.concurrent >= _MIN_CONCURRENT and options.joint_dat
                and options.affine_bodies and (dynamic or not adaptive))

    def filter_grid(self, default):
        # Empirical floor for stacked meshes, where one vertex can
        # generate many pairs. The filter kernel caps its grid at 512.
        return max(default, min(512, 3 * self.sms // self.concurrent))

    def direct_search(self, world):
        # When a full batch fits one block per SM, the guard and page
        # selection cost more launches than a direct BVH pass saves.
        return (self.concurrent >= _MIN_CONCURRENT
                and self.topology_blocks(world) * _MIN_CONCURRENT <= self.sms)

    def page_grids(self, world):
        # Scale the work estimate before imposing the device limit. When
        # both tiers fill the available share, capture only one launch.
        demand = self.topology_blocks(world)
        low = min(self.share, (demand + 1) // 2)
        high = min(self.share, demand)
        if self.concurrent == 1 or low == high or self.direct_search(world):
            return None
        return low, high

    @staticmethod
    def particle_frontier(mpm):
        # An embedded skin already excludes interior samples.
        return mpm is not None and not mpm.skin_count

    def supports_grid(self, queries, capacity):
        # The 128-thread search CTA carries four independent query warps.
        return 4 * self.sms <= queries <= capacity

    def cell_frontier(self, faces, shape):
        # One warp per 4x4x4 tile. Use the sparse search crossover since
        # every tile is queried, including those far from all walls.
        tiles = prod((n + 3) // 4 for n in shape)
        return self.frontier(faces, tiles, None, cells=True)[0], self.warp_grid(tiles)

    def frontier(self, leaves, queries, pairs, *, cells=False):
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
        return max(64, 1 << (leaves - 1).bit_length()), warps if dense else min(warps, 2)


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
    def flat_pairs(self):
        return self is RigidSchedule.FLAT_PAIRS

    @property
    def parallel(self):
        return self is not RigidSchedule.GENERAL

    @classmethod
    def select(cls, *, eligible, dynamic, faces, capacity, proxy_tree, predict):
        if not eligible:
            return cls.GENERAL
        if not dynamic:
            return cls.PLANES
        # Flat storage must cover even the all-overlap case. Mixed VT/EE
        # producers and predicted searches retain their native traversal.
        flat = (proxy_tree and not predict and 1 < faces <= _MAX_PROXY_FACES
                and faces * (faces - 1) // 2 <= capacity)
        return cls.FLAT_PAIRS if flat else cls.GENERAL

    def inline(self, count, adaptive):
        return self.parallel and not adaptive and count <= _MAX_INLINE_SWEEPS


def packing_work(data, blocks, concurrent, sms):
    """Choose the PCG admission estimate without changing allocated support."""
    if (data.soft == 0 and data.bodies and blocks <= concurrent
            and concurrent * blocks <= sms):
        return data.static_work
    return data.support_bound
