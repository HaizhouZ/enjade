import numpy as np
import pytest

import enjade as ej
from enjade import Plasticity, Simulation, SimulationCfg

Q = np.vstack((np.zeros(3), np.eye(3) * 0.1))
CFG = SimulationCfg(gravity=(0, 0, 0))


def solid(H: int = 3000):
    return ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=Q,
            tets=[[0, 1, 2, 3]],
            pinned=range(4),
            solid=(100000.0, 0.3, 0),
            plasticity=Plasticity(yield_stress=1000, hardening=H),
        )
    ).to_model()


@pytest.mark.parametrize("H", [0, 3000])
def test_j2_objective_and_isochoric(H: int):
    m = solid(H)
    sim = Simulation(m, cfg=CFG, num_envs=3)
    sim.enable_graph()
    S = np.array([[1, 0.32, 0.05], [0, 1, 0.07], [0, 0, 1]])
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for w, F in zip(sim.worlds, [S, R @ S, 1.2 * np.eye(3)]):
        w.set_targets(Q @ F.T)
    sim.step()
    a, b, c = [w.reference_snapshot() for w in sim.worlds]
    field = "equivalent_plastic_strain"
    assert c[field][0] == 0
    np.testing.assert_allclose(a["tet_poses"], b["tet_poses"], atol=2e-5)
    alpha = a[field][0]
    assert alpha > 0
    inv_fp = 0.1 * a["tet_poses"][0]
    assert np.linalg.det(inv_fp) == pytest.approx(1, abs=2e-5)
    Fe = S @ inv_fp
    B = Fe @ Fe.T
    tau = (1e5 / 2.6) * (B - np.trace(B) / 3 * np.eye(3))
    assert np.linalg.norm(tau) * np.sqrt(1.5) == pytest.approx(
        1000 + H * alpha, abs=0.2
    )
    sim.reset([1])
    assert sim.worlds[1].reference_snapshot()[field][0] == 0
    assert sim.worlds[0].reference_snapshot()[field][0] == alpha


def test_j2_compressed_tet_preserves_rest_volume():
    sim = Simulation(solid(0), cfg=CFG)
    w = sim.world
    w.set_targets(Q @ np.diag([1.0, 1.0, 2.0e-5]))
    sim.step()
    state = w.reference_snapshot()
    assert state["equivalent_plastic_strain"][0] > 0
    assert np.linalg.det(0.1 * state["tet_poses"][0]) == pytest.approx(1, abs=2.0e-5)


def test_component_labels_use_local_vertices():
    from enjade.core.layout.mesh import component_ids, offset_indices

    cells = np.array([[4, 6, 7], [2, 1, 0], [5, 7, 6], [3, 2, 0]], np.int32)
    local = offset_indices(cells + 1000000, -1000000)
    roots = component_ids(local, 8).numpy()
    np.testing.assert_array_equal(roots, [0, 0, 0, 0, 4, 4, 4, 4])
