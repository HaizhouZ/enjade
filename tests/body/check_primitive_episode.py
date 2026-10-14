"""Primitive pair identity uses the original distance/episode lifetime rule."""

# ruff: noqa: E402
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from vertex_lab.model.primitive import Primitive
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    bodies = [box(center=(0, 0, 0.041)), box("static", center=(0, 0, 0))]
    for body in bodies:
        body.primitives = [Primitive.sphere(0.02)]
    model = Model.mesh([], bodies=bodies)
    model.contact.capacity = 256
    sim = Simulation(
        [model.clone() for _ in range(8)],
        dt=1 / 120,
        sweeps=1,
        gravity=(0, 0, 0),
        cache_capacity=4096,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.step()

    def check(source):
        owner = source.nonlocal_step.retained_dat
        batch, dedup = owner.batch, owner.response_dedup
        slots = batch.contact_slots
        # These isolated retain probes do not run their publisher. Restore the
        # scratch snapshot from a completed refresh before starting another.
        empty_heads, empty_geometry = dedup.heads.clone(), dedup.geometry.clone()

        def prepare_probe():
            dedup.heads.copy_(empty_heads)
            dedup.geometry.copy_(empty_geometry)
            slots.run("clear", False)

        expected = sim.worlds[0].contact_snapshot()["keys"]
        assert len(expected) == 1
        slots.tensors["state"][:, :, 7].fill_(1)
        batch.body_pose.zero_()
        batch.body_pose[:, :, 3] = 1
        batch.body_pose[:, 0, 2] = 0.081
        prepare_probe()
        slots.run("retain", False)
        gap = batch.body_pose.numpy()[:, 0, 2] - batch.body_pose.numpy()[:, 1, 2] - 0.04
        counts = dedup.heads[:, 4 * slots.cap].cpu().tolist()
        for world, count in enumerate(counts):
            assert count == 1, ("premature pair retirement", world, count)
            positions = (
                dedup.heads[world, 3 * slots.cap : 3 * slots.cap + count]
                .numpy()
                .astype(np.int64)
            )
            got = (
                dedup.heads[world, : 2 * slots.cap]
                .numpy()
                .reshape(slots.cap, 2)[positions]
            )
            got = got[np.lexsort(got.T[::-1])]
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_allclose(
                dedup.geometry.numpy()[world, positions, 7], gap[world], atol=1e-6
            )
        # Move the analytic witness while retaining the same physical pair.
        batch.body_pose[:, 0, 0] = batch.body_pose.numpy()[:, 0, 0] + np.float32(0.06)
        prepare_probe()
        slots.run("retain", False)
        edge_gap = np.sqrt((gap + 0.04) ** 2 + 0.06**2) - 0.04
        for world in range(batch.size):
            assert int(dedup.heads[world, 4 * slots.cap]) == 1
            position = int(dedup.heads[world, 3 * slots.cap])
            np.testing.assert_array_equal(
                dedup.heads[world, : 2 * slots.cap]
                .reshape(slots.cap, 2)[position : position + 1]
                .cpu(),
                expected,
            )
            np.testing.assert_allclose(
                dedup.geometry[world, position, 7].cpu(), edge_gap[world], atol=1e-6
            )
        # Shared publication must preserve force history across the feature change.
        for world in range(batch.size):
            slot = int(slots.tensors["previous"][world, 0])
            slots.tensors["state"][world, slot, :3] = (
                2 * slots.tensors["state"].numpy()[world, slot, 4:7]
            )
        prepare_probe()
        dedup.refresh(False)
        assert (dedup.heads.numpy()[:, 4 * slots.cap] == 1).all(), (
            "candidate duplicated a retained pair"
        )
        assert (slots.tensors["control"].numpy()[:, 2] == 0).all(), (
            "feature change rebirthed a pair"
        )
        for world in range(batch.size):
            slot = int(slots.tensors["previous"][world, 0])
            normal = slots.tensors["state"][world, slot, 4:7]
            force = slots.tensors["state"][world, slot, :3]
            assert float(np.dot(normal.numpy(), force.numpy())) > 1, (
                "retained force history was reset"
            )
        # The existing episode rule still retires separated expired contacts.
        slots.tensors["state"][:, :, 7].fill_(0.005)
        prepare_probe()
        slots.run("retain", False)
        assert (dedup.heads.numpy()[:, 4 * slots.cap] == 0).all()
        return counts

    counts = [count for source in sim.runtime_batches for count in check(source)]
    result = dict(
        status="pass",
        worlds=8,
        retained_per_world=counts,
        separation_m=0.041,
        moving_witness_preserves_identity=True,
        force_history_preserved=True,
        duplicate_births=0,
        expired_contacts_retired=True,
    )
    p = Path(
        sys.argv[1] if len(sys.argv) > 1 else "build/checks/primitive-episode.json"
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
