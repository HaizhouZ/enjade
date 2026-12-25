# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Cold-path launch policies. Scheduling limits never truncate a queue."""

from dataclasses import dataclass
from enum import Enum, auto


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

    def response_grid(self, contact_grid):
        """Bound grid-stride contact rows by topology, fair share and latency hiding."""
        # Two 128-thread blocks per SM cover the independent response rows.
        # contact_grid already accounts for concurrency and mesh incidence.
        return min(contact_grid, 2 * self.sms)

    def warp_grid(self, rows):
        """One warp per row, with a grid-stride loop over excess work."""
        return min(self.share, max(1, (rows + 3) // 4))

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
    def grid_storage(m, bodies, columns, contacts, planes):
        """BSR capacity, adjacency bit shape and packed words per MPM grid row."""
        size = m.nodes
        tail = m.fem_count + 2 * bodies
        if not tail:
            return (14 * size if planes else 1), (1, 1), 0
        nodes = size + tail
        # A cell couples a 3x3x3 neighbourhood. A VT/EE row has at most
        # four samples, each lifting to at most four independent nodes.
        # Count both directions since the lower half stores transpose refs.
        per_contact = 16 if not m.particle_contacts else (10 if bodies else 7)
        capacity = min(
            nodes * nodes,
            27 * size + m.fem_count + columns
            + (2 * bodies) ** 2 + per_contact**2 * contacts,
        )
        words = (nodes + 31) // 32
        if not m.particle_contacts:
            return capacity, (nodes, words), 0
        # Grid rows see a 27-neighbour stencil plus all non-grid columns.
        # Bound both halves of the symmetric BSR.
        grid_words = (27 + tail + 31) // 32
        capacity = min(capacity, (27 + tail) * size + tail * nodes)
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
        """Velocity-field separation and analytic contact precede mesh DAT."""
        m = model.mpm
        return m is not None and (
            m.fields > 1 or (m.settings.local_dat and bool(len(model.planes) or model.bodies))
        )

    @classmethod
    def standalone_grid_limits(cls, model):
        # SectionMotion indexes the full world. Compact grid rows omit the
        # sample prefix, so section worlds bind preclip in MeshSpatial itself.
        return cls.needs_grid_preclip(model) and getattr(model, "rod_sections", None) is None

    @staticmethod
    def bin_transfer(m):
        """Amortize the sort and cell scan only for dense particle grids."""
        cfg = m.settings
        if cfg.sorted_transfer is not None:
            return cfg.sorted_transfer
        particles = len(m.x)
        cells = m.fields * (cfg.nodes - 1) ** 3
        return particles >= 4 * m.nodes and cells <= 4 * particles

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

    def page_grids(self, world):
        # Scale the work estimate before imposing the device limit. When
        # both tiers fill the available share, capture only one launch.
        demand = self.topology_blocks(world)
        low = min(self.share, (demand + 1) // 2)
        high = min(self.share, demand)
        if self.concurrent == 1 or low == high:
            return None
        return low, high

    def supports_grid(self, queries, capacity):
        # The 128-thread search CTA carries four independent query warps.
        return 4 * self.sms <= queries <= capacity

    def frontier(self, leaves, queries, pairs):
        """Return the number of bins and query warps. Zero bins uses Morton groups."""
        # A compact frontier fits one 32-leaf Morton group per SM. Dense
        # rows (more than a page per query) favor bins unless all their
        # work fits with the maximum query parallelism.
        if queries <= 0:
            raise ValueError("A grid frontier requires at least one query")
        dense = pairs is None or pairs > 16 * queries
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
