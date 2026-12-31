"""A geometry template may exclude only sites that can never contribute."""

import numpy as np
import pytest
from test_rigid_geometry import scene_model

from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.core.layout.contact_data import ContactSites


@pytest.mark.parametrize("affine", [False, True])
def test_contact_sites_match_full_replay(monkeypatch: pytest.MonkeyPatch, affine: bool):
    # Exercise both ordinary collision vertices and a shape proxy.
    model = scene_model(mixed=True)
    cfg = SimulationCfg(
        dt=0.01,
        sweeps=5,
        solver=SolverSettings(
            affine_bodies=affine, joint_dat=False, inner=10, dat_max_passes=8
        ),
    )

    def simulate(sparse: bool):
        sim = Simulation(model, num_envs=2, cfg=cfg)
        first, other = sim.worlds
        assert first.contact_grid is None  # Mixed mesh and analytic surface.
        assert first.contact_sites is other.contact_sites
        if sparse:
            sites = first.contact_sites
            assert sites is not None
            assert 0 < len(sites.slots) < len(model.rest)
            np.testing.assert_array_equal(sites.ranges.numpy(), [0, 1, 6, 8])
            assert set(
                (model.bodies[0].slot_count + model.bodies[1].triangles[0]).tolist()
            ) <= set(sites.vertices.numpy())
        run = sim.capture_run(record=80)
        status = run.launch(80).result()
        assert not status["error"] and status["completed"] == 80
        return [
            (
                r.positions.numpy(expected=np.float32),
                r.poses.numpy(expected=np.float32),
                r.reactions.numpy(expected=np.float32),
            )
            for r in run.records
        ]

    actual = simulate(True)

    def no_sites(*args: object) -> None:
        return None

    monkeypatch.setattr(ContactSites, "build", no_sites)
    reference = simulate(False)
    for world, control in zip(actual, reference, strict=True):
        assert np.any(control[2][..., 4] > 0)
        for a, b in zip(world, control, strict=True):
            np.testing.assert_array_equal(a, b)


def test_static_columns_match_repeated_rebuild(monkeypatch: pytest.MonkeyPatch):
    from solver_helpers import cloth

    from enjade.solver.assembly.bsr.step import AssemblyAlgo

    model = cloth(9, pinned=True, height=0.015)
    model.contact.self_contact = False
    cfg = SimulationCfg(dt=1 / 300, sweeps=5, solver=SolverSettings(inner=10))

    def simulate():
        sim = Simulation(model, cfg=cfg)
        run = sim.capture_run(record=36)
        status = run.launch(36).result()
        assert not status["error"] and status["completed"] == 36
        record = run.records[0]
        return record.positions.numpy(expected=np.float32), record.plane_load.numpy(
            expected=np.float32
        )

    actual = simulate()
    original = AssemblyAlgo.bind

    def rebuild(
        self: AssemblyAlgo, indices_only: bool = False, *, dynamic_pattern: bool = True
    ) -> None:
        assert not dynamic_pattern
        original(self, indices_only, dynamic_pattern=True)

    monkeypatch.setattr(AssemblyAlgo, "bind", rebuild)
    control = simulate()
    assert np.any(control[1] > 0)
    for a, b in zip(actual, control, strict=True):
        np.testing.assert_array_equal(a, b)
