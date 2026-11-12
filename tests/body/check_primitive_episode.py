"""Primitive pair persists within a timestep and reassesses at step entry."""

# ruff: noqa: E402
import json
import sys
from pathlib import Path


sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box

from vertex_lab.model.scene import Model
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def main():
    bodies = [box(center=(0, 0, 0.0404)), box("static", center=(0, 0, 0))]
    for body in bodies:
        body.primitives = [Primitive.sphere(0.02)]
    model = Model.mesh([], bodies=bodies)
    model.contact.capacity = 256
    model.contact.radius = model.contact.margin = 0.0005
    sim = Simulation(
        [model.clone() for _ in range(8)],
        dt=1 / 120,
        sweeps=1,
        gravity=(0, 0, 0),
        cache_capacity=4096,
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    for b in sim.solvers:
        b.advance(0)
        b.prepare_outer(1)
        b.contact.finish()

    def check(source):
        batch = source
        publication = slots = source.contact
        cap = slots.history.ids.shape[2]
        pose = slots.body.anchor
        # These isolated retain probes do not run their publisher. Restore the
        # scratch snapshot from a completed refresh before starting another.
        empty_heads, empty_geometry = (
            vars(publication.history)["response_heads"].clone(),
            vars(publication.history)["response_geometry"].clone(),
        )

        def prepare_probe():
            vars(publication.history)["response_heads"].copy_(empty_heads)
            vars(publication.history)["response_geometry"].copy_(empty_geometry)
            slots.refresh_calls[0][0]()

        expected = sim.worlds[0].contact_snapshot()["keys"]
        assert len(expected) == 1
        vars(slots.history)["state"][:, :, 7].fill_(1)
        pose.zero_()
        pose[:, :, 3] = 1
        pose[:, 0, 2] = 0.0404
        prepare_probe()
        slots.refresh_calls[0][1]()
        gap = pose.numpy()[:, 0, 2] - pose.numpy()[:, 1, 2] - 0.04
        counts = vars(publication.history)["response_heads"][:, 4 * cap].numpy().tolist()
        for world, count in enumerate(counts):
            assert count == 1, ("premature pair retirement", world, count)
            positions = (
                vars(publication.history)["response_heads"][
                    world, 3 * cap : 3 * cap + count
                ]
                .numpy()
                .astype(np.int64)
            )
            got = (
                vars(publication.history)["response_heads"][world, : 2 * cap]
                .numpy()
                .reshape(cap, 2)[positions]
            )
            got = got[np.lexsort(got.T[::-1])]
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_allclose(
                vars(publication.history)["response_geometry"].numpy()[world, positions, 7],
                gap[world],
                atol=1e-6,
            )
        # Move the analytic witness while retaining the same physical pair.
        pose[:, 0, 0] = pose.numpy()[:, 0, 0] + np.float32(0.001)
        prepare_probe()
        slots.refresh_calls[0][1]()
        edge_gap = np.sqrt((gap + 0.04) ** 2 + 0.001**2) - 0.04
        for world in range(batch.integration.positions.shape[0]):
            assert int(vars(publication.history)["response_heads"][world, 4 * cap]) == 1
            position = int(vars(publication.history)["response_heads"][world, 3 * cap])
            np.testing.assert_array_equal(
                vars(publication.history)["response_heads"][world, : 2 * cap]
                .reshape(cap, 2)[position : position + 1]
                .numpy(),
                expected,
            )
            np.testing.assert_allclose(
                vars(publication.history)["response_geometry"][world, position, 7].numpy(),
                edge_gap[world],
                atol=1e-6,
            )
        # Shared publication must preserve force history across the feature change.
        for world in range(batch.integration.positions.shape[0]):
            slot = int(vars(slots.history)["previous"][world, 0])
            vars(slots.history)["state"][world, slot, :3] = (
                2 * vars(slots.history)["state"].numpy()[world, slot, 4:7]
            )
        prepare_probe()
        for call in publication.refresh_calls[0][1:4]:
            call()
        assert (
            vars(publication.history)["response_heads"].numpy()[:, 4 * cap] == 1
        ).all(), "candidate duplicated a retained pair"
        assert (vars(slots.history)["control"].numpy()[:, 2] == 0).all(), (
            "feature change rebirthed a pair"
        )
        for world in range(batch.integration.positions.shape[0]):
            slot = int(vars(slots.history)["previous"][world, 0])
            normal = vars(slots.history)["state"][world, slot, 4:7]
            force = vars(slots.history)["state"][world, slot, :3]
            assert float(np.dot(normal.numpy(), force.numpy())) > 1, (
                "retained force history was reset"
            )
        # Trial separation alone must preserve candidate and physical history.
        saved_trial = slots.trial_pose.numpy().copy()
        slots.trial_pose[:,0,2] = .081
        prepare_probe()
        slots.refresh_calls[0][1]()
        assert (slots.history.response_heads.numpy()[:,4*cap] == 1).all()
        for world in range(batch.integration.positions.shape[0]):
            slot=int(slots.history.previous[world,0])
            assert np.linalg.norm(slots.history.state[world,slot,:3].numpy()) > 1
        slots.trial_pose.copy_(saved_trial)
        # Step-local retention extends beyond the search margin; next step reassesses.
        pose[:, 0, 2] = 0.081
        vars(slots.history)["state"][:, :, 7].fill_(1)
        prepare_probe()
        slots.refresh_calls[0][1]()
        assert (slots.history.response_heads.numpy()[:, 4 * cap] == 1).all()
        prepare_probe()
        slots.refresh_calls[1][1]()
        assert (
            vars(publication.history)["response_heads"].numpy()[:, 4 * cap] == 0
        ).all()
        return counts

    counts = [count for source in sim.solvers for count in check(source)]
    result = dict(
        status="pass",
        worlds=8,
        retained_per_world=counts,
        inside_separation_m=0.0004,
        retired_separation_m=0.041,
        moving_witness_preserves_identity=True,
        force_history_preserved=True,
        duplicate_births=0,
        loaded_out_of_range_contacts_retired=True,
    )
    p = Path(
        sys.argv[1] if len(sys.argv) > 1 else "build/checks/primitive-episode.json"
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
