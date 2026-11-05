"""Bounded row allocation, non-power-of-two capacity and capture restoration."""

# ruff: noqa: E402
import json
import sys

import numpy as np

sys.path[:0] = ["src", "tests/grasp"]
from state_snapshot import restore, snapshot

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.assembly.bsr.step import AssemblyAlgo
from vertex_lab.model.scene import cloth
from vertex_lab.solver.data import AssemblyData
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def check_arena_initialization():
    # Prefix-reserved buddy tree: lazy children are -1; an exposed node stores
    # log2 of its largest free aligned block, not the total free length.
    for pool in (8, 16, 128, 1024, 16384):
        unit = 8
        for occupied in sorted({0, unit, pool // 2, pool - unit, pool}):
            expected = np.full(2 * pool // unit, -1, np.int8)
            for node in range(1, len(expected)):
                span = pool >> (node.bit_length() - 1)
                base = (node - (1 << (node.bit_length() - 1))) * span
                parent_base = base // (2 * span) * (2 * span)
                if node == 1 or parent_base < occupied < parent_base + 2 * span:
                    free = min(span, max(0, base + span - occupied)) // unit
                    expected[node] = free.bit_length() - 1
            tree = gpu.empty(len(expected), dtype=gpu.int8)
            owner = AssemblyAlgo.__new__(AssemblyAlgo)
            owner.data = AssemblyData(contact_pool=pool, arena=tree)
            programs().assembly.bsr.runtime.bind_kernel_arena(owner, False)(occupied)
            np.testing.assert_array_equal(tree.numpy(), expected)
    print("PASS buddy arena empty/partial/full initialization", flush=True)


def main():
    check_arena_initialization()
    results = []
    for grid, capacity in [(32, 3), (5, 300)]:
        model = cloth(grid, height=2, ground=False)
        model.contact.capacity = capacity
        # Isolate material/allocator behavior: cap=3 cannot cover cloth contacts.
        model.data.collision_vertex_mask = np.zeros(len(model.rest), np.int32)
        sim = Simulation([model], sweeps=2, cache_capacity=8192)
        sim.install_pcg(SolverSettings(inner=5, residual_forwarding=True))
        owner = sim.solvers[0].pcg
        assembly = sim.solvers[0].assembly
        batch = sim.runtime_batches[0]
        saved = snapshot(sim)
        sim.step()
        expected = sim.worlds[0].positions()
        restore(sim, saved)
        sim.enable_graph()
        sim.step()
        np.testing.assert_array_equal(sim.worlds[0].positions(), expected)
        assert not assembly.data.diagnostic.numpy().any()
        assert not batch.integration.status[0, 2].item()
        results.append(
            dict(
                n=grid * grid,
                cap=capacity,
                bsr_capacity=assembly.data.capacity,
                bsr_pool=assembly.data.row_pool,
                contact_pool=assembly.data.contact_pool,
                graph_equal=True,
            )
        )

        # An impossible row request must latch failure before solve writes output.
        batch.contact_history.control[0, 3] = 1
        batch.degrees[0, 1] = 8 * capacity + 1
        for call in assembly.refresh:
            call()
        assert batch.integration.status[0, 2].item() != 0
        owner.initialize()
        assembly()
        assert assembly.data.diagnostic.numpy().any()
        assembly.data.displacement.fill_(42)
        owner.solve()
        assert (assembly.data.displacement.numpy() == 42).all()
    print(json.dumps(results))


if __name__ == "__main__":
    main()
