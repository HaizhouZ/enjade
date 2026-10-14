"""Bounded row allocation, non-power-of-two capacity and capture restoration."""

# ruff: noqa: E402
import json
import sys

import numpy as np

sys.path[:0] = ["src", "tests/grasp"]
from vertex_lab.model.model import cloth
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from state_snapshot import snapshot, restore


def main():
    results = []
    for grid, capacity in [(32, 3), (5, 300)]:
        model = cloth(grid, height=2, ground=False)
        model.contact.capacity = capacity
        # Isolate material/allocator behavior: cap=3 cannot cover cloth contacts.
        model.data["collision_vertex_mask"] = np.zeros(len(model.rest), np.int32)
        sim = Simulation([model], sweeps=2, cache_capacity=8192)
        install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
        owner = sim.runtime_batches[0].compact_local.pcg
        saved = snapshot(sim)
        sim.step()
        expected = sim.worlds[0].positions()
        restore(sim, saved)
        sim.enable_graph()
        sim.step()
        np.testing.assert_array_equal(sim.worlds[0].positions(), expected)
        assert not np.asarray(owner.diagnostic).any()
        assert not owner.batch.storage["count"][0, 2].item()
        results.append(
            dict(
                n=grid * grid,
                cap=capacity,
                bsr_capacity=owner.capacity,
                bsr_pool=owner.row_pool,
                contact_pool=owner.contact_pool,
                graph_equal=True,
            )
        )

        # An impossible row request must latch failure before solve writes output.
        owner.batch.contact_slots.tensors["control"][0, 3] = 1
        owner.batch.storage["degrees"][0, 1] = 8 * capacity + 1
        owner.refresh_contacts()
        assert owner.batch.storage["count"][0, 2].item() != 0
        owner.initialize()
        assert np.asarray(owner.diagnostic).any()
        owner.displacement.fill_(42)
        owner.solve()
        assert (owner.displacement.numpy() == 42).all()
    print(json.dumps(results))


if __name__ == "__main__":
    main()
