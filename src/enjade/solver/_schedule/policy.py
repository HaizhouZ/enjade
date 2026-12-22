# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Launch budgets for mesh work. These limits never truncate a queue."""

from dataclasses import dataclass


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

    def response_grid(self, contact_grid):
        """Bound grid-stride contact rows by topology, fair share and latency hiding."""
        # Two 128-thread blocks per SM cover the independent response rows.
        # contact_grid already accounts for concurrency and mesh incidence.
        return min(contact_grid, 2 * self.sms)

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
