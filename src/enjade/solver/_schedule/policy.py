# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Cold-path launch policies. Scheduling limits never truncate a queue."""

from dataclasses import dataclass
from enum import Enum, auto


TRIAL_CONTACT_TILES = 128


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
        entries = world.n + sum((3 if kind == 0 else 2) * levels[0] for kind, _, levels in world.tree_specs)
        return max(1, (entries + 127) // 128)

    def contact_grid(self, world):
        return min(self.share, self.topology_blocks(world))

    def trial_grid(self, vectors, planes, vertices, adaptive, split):
        """Budget contact workers at the same granularity as plane work."""
        groups = 3 if split else 1
        workers = TRIAL_CONTACT_TILES
        if adaptive:
            workers = min(workers, self.share, max(1, (vertices + 31) // 32))
        return vectors + groups * (planes + workers)

    def response_grid(self, contact_grid):
        """Bound grid-stride contact rows by topology, fair share and latency hiding."""
        # Two 128-thread blocks per SM cover the independent response rows.
        # contact_grid already accounts for concurrency and mesh incidence.
        return min(contact_grid, 2 * self.sms)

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
