"""Independent checks of rod strain, section response and coupled contact."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from solver_helpers import seed_section

from enjade import CosseratMaterial, CosseratRod, CudaRod


def line():
    return np.linspace([0, 0, 0], [0, 0, 0.2], 11)


def test_curved_rest_and_objectivity():
    x = line()
    x[:, 0] = 0.02 * np.sin(x[:, 2] * 12)
    rod = CosseratRod(x)
    assert rod.energy() < 1e-24
    rod.x[4, 0] += 0.01
    rod.R[3] = Rotation.from_rotvec([0.01, 0.04, 0.5]).as_matrix() @ rod.R[3]
    strain = rod.strain()
    Q = Rotation.from_rotvec([0.6, -0.3, 1.7]).as_matrix()
    rod.x = rod.x @ Q.T + [0.25, 0.75, -0.3]
    rod.R = Q @ rod.R
    np.testing.assert_allclose(rod.strain(), strain, atol=2e-12)


def test_analytic_torsion_and_clamp():
    rod = CosseratRod(line(), pinned=[0])
    torques = np.zeros_like(rod.x)
    torques[-1, 2] = rod.stiffness[5] * 2.5
    system = CudaRod(rod, 0.004)
    system.set_load(gravity=0, torques=torques)
    for _ in range(48):
        system.step()
    system.download()
    np.testing.assert_allclose(rod.x, line(), atol=2e-12)
    np.testing.assert_allclose(rod.strain()[:, 5], 2.5, atol=1e-6)
    np.testing.assert_allclose(rod.R[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(
        rod.R[-1], Rotation.from_rotvec([0, 0, 0.5]).as_matrix(), atol=1e-6
    )
    assert rod.energy() == pytest.approx(0.5 * torques[-1, 2] * 0.5, rel=1e-6)


@pytest.mark.parametrize("mode", [0, 2, 3, 5])
def test_uniform_mode_energy(mode):
    rod = CosseratRod(line())
    s = 0.05
    if mode < 3:
        rod.x[:, mode] += line()[:, 2] * s
    else:
        phi = np.zeros_like(rod.x)
        phi[:, mode - 3] = line()[:, 2] * s
        rod.R = Rotation.from_rotvec(phi).as_matrix()
        mid = Rotation.from_rotvec((phi[:-1] + phi[1:]) / 2).as_matrix()
        rod.x[1:] = np.cumsum(mid[:, :, 2] * rod.length[:, None], axis=0)
    assert rod.energy() == pytest.approx(
        0.5 * 0.2 * rod.stiffness[mode] * s**2, rel=1e-9
    )


def test_helical_load_and_reset():
    m = CosseratMaterial(yield_twist=0.7, yield_curvature=0.4, yield_strain=0.005)
    rod = m.create_rod(line(), pinned=[0])
    torque = np.zeros_like(rod.x)
    torque[-1, 2] = rod.stiffness[5] * 1.8
    torque[-1, 1] = rod.stiffness[4] * 1.2
    force = np.zeros_like(rod.x)
    force[-1] = [0.02, 0, 1.0]
    initial = rod.rest.copy()
    system = CudaRod(rod, 0.002)
    system.set_load(gravity=0, forces=force, torques=torque)
    for _ in range(8):
        system.step()
    system.download()
    strain = rod.strain()
    assert np.max(abs(strain[:, 2])) <= 0.00500001
    assert np.max(np.linalg.norm(strain[:, 3:5], axis=1)) <= 0.400001
    assert np.max(abs(strain[:, 5])) <= 0.700001
    plastic = rod.rest.copy() - initial
    assert np.max(abs(plastic[:, 2])) > 0.001
    assert np.max(abs(plastic[:, 5])) > 0.01
    assert np.max(abs(plastic[:, 3:5])) > 0.01
    system.set_load(gravity=0)
    for _ in range(15):
        system.step()
    system.download()
    assert np.linalg.norm(rod.rest - initial) > 0.01
    system.reset()
    system.download()
    np.testing.assert_array_equal(rod.rest, initial)
    assert rod.energy() == 0 and not np.any(rod.omega)


def test_free_fall_and_torque_free():
    rod = CosseratRod(line())
    system = CudaRod(rod, 0.008)
    for _ in range(10):
        system.step()
    system.download()
    np.testing.assert_allclose(rod.v[:, 2], -9.81 * 0.08, atol=1e-9)
    assert rod.energy() < 1e-19
    assert np.max(abs(rod.omega)) < 1e-10


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Repeated"):
        CosseratRod(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="proper"):
        CosseratRod(line(), frames=np.tile(-np.eye(3), (11, 1, 1)))
    with pytest.raises(ValueError, match="positive"):
        CosseratMaterial(shear=-1)
    with pytest.raises(ValueError, match="reverse"):
        CosseratRod([[0, 0, 0], [1, 0, 0], [0, 0, 0]])


def test_mixed_precision_matches_double():
    m = CosseratMaterial(yield_strain=0.005, yield_curvature=0.7, yield_twist=0.7)
    ref = m.create_rod(line(), pinned=[0])
    r = m.create_rod(line(), pinned=[0])
    tor = np.zeros_like(r.x)
    tor[-1] = [0, r.stiffness[4] * 1.2, r.stiffness[5] * 1.8]
    force = np.zeros_like(r.x)
    force[-1] = [0.02, 0, 1.0]
    sim = CudaRod(r, 0.002, iterations=8, mixed_precision=True)
    reference = CudaRod(ref, 0.002, iterations=8)
    reference.set_load(gravity=0, forces=force, torques=tor)
    sim.set_load(gravity=0, forces=force, torques=tor)
    for _ in range(8):
        sim.step()
        reference.step()
    reference.download()
    sim.download()
    for a, b in [(r.x, ref.x), (r.R, ref.R), (r.rest, ref.rest)]:
        np.testing.assert_allclose(a, b, atol=2e-7)
    assert abs(r.rest[:, 5]).max() > 0.01
    sim.reset()
    sim.download()
    assert r.energy() == 0


def test_contact_mesh_transmits_torque_and_commits_plastic_twist():
    r = CosseratMaterial(yield_twist=0.7).create_rod(line()[:5], pinned=[0])
    system = CudaRod(r, 0.002, contact=True)
    torque = np.zeros_like(r.x)
    torque[-1, 2] = r.stiffness[5] * 1.8
    system.set_load(gravity=0, torques=torque)
    for _ in range(8):
        system.step()
    system.download()
    assert np.all(r.rest[:, 5] > 0)
    np.testing.assert_allclose(r.strain()[:, 5], 0.7, atol=1e-6)
    np.testing.assert_allclose(r.x, line()[:5], atol=1e-6)


def test_gpu_section_ground():
    r = CosseratRod(np.linspace([0, 0, 0.035], [0.2, 0, 0.035], 11))
    c = CudaRod(r, 0.004, ground=True)
    for _ in range(60):
        c.step()
        c.download()
        assert c.fit_error < 1.0e-6
        assert c.vertices[:, 2].min() >= 0.000079
    contact = c.world.model.contact
    np.testing.assert_allclose(r.x[:, 2], r.material.radius + contact.effective_plane_radius,
                               rtol=0, atol=contact.soft_contact_width)
    c.reset()
    c.download()
    np.testing.assert_allclose(r.x[:, 2], 0.035)


def test_rod_mesh_contact():
    from enjade import ShellMaterial
    q = [[0.04, 0.04, 0.12], [0.24, 0.04, 0.12], [0.04, 0.24, 0.12], [0.24, 0.24, 0.12]]
    plate = ShellMaterial().create_model(q, [[0, 1, 2], [2, 1, 3]])
    r = CosseratRod(np.linspace([0.08, 0.14, 0.15], [0.2, 0.14, 0.15], 9))
    c = CudaRod(r, 0.004, mesh=plate)
    for _ in range(30):
        c.step()
    c.download()
    floor = c.simulation.worlds[0].positions()[-4:, 2]
    assert floor.mean() < 0.1195
    assert c.vertices[:, 2].min() > floor.min()
    assert c.fit_error < 1e-5


@pytest.mark.parametrize("kind", ["mesh", "floating", "box", "free"])
def test_rod_articulated_contact(kind):
    from contracts.scenes import slider

    b, j = slider()
    r = CosseratRod(np.linspace([0.14, 0.09, 0.16], [0.14, 0.19, 0.16], 9))
    if kind in ("box", "free"):
        from enjade.model.primitive import Primitive
        b[1].primitives = (Primitive.box([.02]*3),)
    c = CudaRod(r, 0.004, obstacles=b, joints=[] if kind == "free" else [j], ground=kind == "mesh")
    for _ in range(21):
        c.step()
        c.download()
        assert c.fit_error < 1.0e-5
    assert c.simulation.worlds[0].body_pose.numpy()[1, 2] < 0.11995


def test_fracture_preserves_strain_and_momentum():
    r = CosseratRod(line(), pinned=[0])
    r.v = np.linspace([0, 0, 0], [0.1, 0, 0], len(r.x))
    assert r.fracture(0.04) is None
    r.x[5:, 2] += 0.002
    r.rest[4, 2] += 0.02
    pieces = r.fracture(0.04, gap=0.0015)
    a, b = pieces
    assert a.pinned[0] and not b.pinned.any()
    assert a.mass.sum() + b.mass.sum() == pytest.approx(r.mass.sum())
    np.testing.assert_allclose(a.mass @ a.v + b.mass @ b.v, r.mass @ r.v)
    assert a.energy() + b.energy() == pytest.approx(r.energy())
    c = CudaRod(pieces, 0.002, contact=True)
    c.set_load(gravity=0)
    c.step()
    c.download()
    assert a.x[-1, 2] < b.x[0, 2]
    assert np.isfinite(c.vertices).all()


def test_long_and_disconnected_cuda_strands():
    x = np.linspace([0, 0, 0], [0, 0, 0.3], 23)
    ref = CosseratRod(x, pinned=[0])
    a = CosseratRod(x, pinned=[0])
    b = CosseratRod(x[:8] + [0.3, 0, 0])
    c = CudaRod((a, b), 0.002, iterations=8)
    f = np.zeros((31, 3))
    f[22] = [0.09, 0, 0.1]
    c.set_load(forces=f, gravity=0)
    single = CudaRod(ref, 0.002, iterations=8)
    single.set_load(forces=f[:23], gravity=0)
    for _ in range(8):
        c.step()
        single.step()
    single.download()
    c.download()
    np.testing.assert_allclose(a.x, ref.x, atol=2e-8)
    np.testing.assert_allclose(a.R, ref.R, atol=2e-7)
    np.testing.assert_allclose(b.x, x[:8] + [0.3, 0, 0], atol=1e-12)


def test_crossed_strands():
    a = CosseratRod(np.linspace([0, 0, 0.07], [0.16, 0, 0.07], 9))
    b = CosseratRod(
        np.linspace([0.08, -0.08, 0.04], [0.08, 0.08, 0.04], 9), pinned=range(9)
    )
    c = CudaRod((a, b), 0.004, contact=True)
    for _ in range(25):
        c.step()
        c.download()
        assert a.x[4, 2] >= 0.047999
        assert c.fit_error < 5.0e-6
    assert a.x[0, 2] < 0.04
    np.testing.assert_array_equal(b.x, b._initial[0])


def rod_integrals(r):
    momentum = r.mass[:, None] * r.v
    # Independent evaluation in the material principal axes.
    spin = np.einsum("nji,nj->ni", r.R, r.omega)
    internal = np.einsum("nij,nj->ni", r.R, r.inertia * spin)
    angular = np.cross(r.x, momentum) + internal
    return np.r_[r.mass.sum(), r.mass @ r.x, momentum.sum(0), angular.sum(0)]


@pytest.mark.parametrize("pins", [[], [0, 10]])
@pytest.mark.parametrize("fraction,gap", [(0.27, 0), (0.27, 0.002), (1.0, 0.002)])
def test_off_center_rod_cut_conserves_orbital_and_section_momentum(pins, fraction, gap):
    q = line()
    q[:, 0] = np.sin(q[:, 2] * 15) * 0.03
    r = CosseratRod(q, pinned=pins)
    r.v = np.cross([1.0, 2.0, 0.5], q) + [0.4, 0.1, -0.2]
    r.omega = np.column_stack([np.arange(11), np.ones(11), np.linspace(7, 14, 11)])
    r.v[r.pinned] = r.omega[r.pinned] = 0.0
    r.rest[2, 5] += 0.4
    before = rod_integrals(r)
    a, b = r._split(2, fraction, gap=gap)
    np.testing.assert_allclose(rod_integrals(a) + rod_integrals(b), before,
                               rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(b.x[0] - a.x[-1], gap * a.R[-1, :, 2], atol=1e-16)
    assert a.energy() + b.energy() == pytest.approx(r.energy(), abs=1e-16)
    if pins:
        for field in ("x", "v", "omega"):
            np.testing.assert_array_equal(
                [getattr(a, field)[0], getattr(b, field)[-1]],
                getattr(r, field)[pins],
            )


def test_rod_opening_at_clamp_is_rejected():
    r = CosseratRod(line(), pinned=[4])
    with pytest.raises(ValueError, match="pinned"):
        r._split(3, 1, gap=0.001)
    a, b = r._split(3, 1)
    assert a.pinned[-1] and b.pinned[0]



def test_repeated_cuts_on_deformed_clamped_strand():
    rng = np.random.default_rng(142)
    # Irregular reference intervals, elastic twist and nonuniform velocities.
    q = np.cumsum(rng.uniform(-0.001, 0.001, (26, 3)) + [0.01, 0, 0], axis=0)
    r = CosseratRod(q, pinned=[0, len(q) - 1])
    r.R = Rotation.from_rotvec(rng.normal(0, 0.12, q.shape)).as_matrix() @ r.R
    r.v[1:-1] = rng.normal(0, 0.5, (len(q) - 2, 3))
    r.omega[1:-1] = rng.normal(0, 8, (len(q) - 2, 3))
    r.rest[:, 5] += rng.normal(0, 0.35, len(q) - 1)
    conserved, energy = rod_integrals(r), r.energy()
    pieces = [r]
    for fraction in (0.37, 0.72, 0.28, 0.43):
        parent = max(pieces, key=lambda p: len(p.x))
        pieces.remove(parent)
        prior = rod_integrals(parent)
        a, b = parent._split(len(parent.length) // 2, fraction, gap=0.0015)
        np.testing.assert_allclose(rod_integrals(a) + rod_integrals(b), prior,
                                   rtol=1e-12, atol=1e-18)
        pieces.extend((a, b))
    np.testing.assert_allclose(sum(map(rod_integrals, pieces)), conserved,
                               rtol=1e-12, atol=1e-18)
    assert sum(p.energy() for p in pieces) == pytest.approx(energy, rel=1e-12)


def test_opening_reversing_clamped_segment_does_not_mutate_parent():
    r = CosseratRod(line(), pinned=[0])
    x = r.x.copy()
    with pytest.raises(ValueError, match="reverses"):
        r._split(0, 0.1, gap=0.005)
    np.testing.assert_array_equal(r.x, x)
    assert r.energy() == 0


def test_rejected_load_does_not_reappear_after_cut():
    rod = CudaRod(CosseratMaterial().create_rod(line()), 0.002)
    rod.set_load(gravity=0)
    with pytest.raises(ValueError, match="Nonfinite"):
        rod.set_load(forces=0.001, torques=np.nan)
    seed_section(rod, 4)
    np.testing.assert_array_equal(rod.load.numpy(), 0)


def test_heterogeneous_sections_match_independent_elements():
    laws = (CosseratMaterial(), CosseratMaterial(radius=.002, young=5e6, shear=1.8e6,
                                               density=1250, yield_twist=.5))

    def solve(materials):
        rods = [law.create_rod(line(), pinned=[0]) for law in materials]
        system = CudaRod(rods, .004)
        torques = np.zeros((system.n, 3))
        torques[10::11, 2] = 8e-5
        system.set_load(gravity=0, torques=torques)
        for _ in range(6):
            system.step()
        system.download()
        return rods

    bundle = solve(laws)
    for law, strand in zip(laws, bundle, strict=True):
        single, = solve([law])
        np.testing.assert_allclose(strand.R, single.R, atol=1e-10)
        np.testing.assert_allclose(strand.rest, single.rest, atol=1e-10)
    assert np.max(np.abs(bundle[1].rest[:, 5])) > 0


@pytest.mark.parametrize("n,contact", [(41, True), (129, False), (129, True)])
def test_first_twist_step_matches_implicit_chain(n, contact):
    length = 1.28 if n > 128 else .2
    r = CosseratRod(np.linspace([0, 0, 0], [0, 0, length], n), pinned=[0])
    c = CudaRod(r, .004, contact=contact, mixed_precision=False, **({"inner": 5} if contact else {}))
    torque = np.zeros_like(r.x)
    torque[-1, 2] = r.stiffness[5] * (.25 if n > 128 else 2.5)
    c.set_load(gravity=0, torques=torque)
    c.step()
    c.download()
    d = np.diff(np.eye(n), axis=0)
    a = d.T @ np.diag(r.stiffness[5] / r.length) @ d + np.diag(r.inertia[:, 2] / .004**2)
    expected = np.linalg.solve(a[1:, 1:], torque[1:, 2])
    twist = np.arctan2(r.R[1:, 1, 0], r.R[1:, 0, 0])
    assert np.linalg.norm(twist - expected) < 1e-5 * np.linalg.norm(expected)


def test_end_cap_does_not_collide_with_own_rim():
    r = CosseratRod(line(), pinned=[0])
    c = CudaRod(r, .004, contact=True, sides=12)
    torque = np.zeros_like(r.x)
    torque[-1, 2] = r.stiffness[5] * 2.5
    c.set_load(gravity=0, torques=torque)
    for _ in range(48):
        c.step()
    c.download()
    assert np.arctan2(r.R[-1, 1, 0], r.R[-1, 0, 0]) == pytest.approx(.5, abs=1e-5)


def test_section_solver_budgets():
    r = CosseratRod(line())
    with pytest.raises(ValueError, match="Standalone PCR"):
        CudaRod(r, .004, inner=2)
    with pytest.raises(ValueError, match="one outer"):
        CudaRod(r, .004, contact=True, iterations=3, sweeps=4)
    c = CudaRod(r, .004, contact=True, iterations=3, inner=7, mixed_precision=True)
    assert c.simulation.sweeps == 3 and c.simulation._solvers[0].pcg.inner == 7
    assert c.chain.mixed and c.work.numpy().dtype == np.float32
    c.step()
    c.download()


@pytest.mark.parametrize("geometry", ["mesh", "sphere"])
@pytest.mark.parametrize("coordinates", ["auto", "unit"])
def test_rod_body_model(geometry, coordinates):
    from contracts.scenes import strand
    from solver_helpers import dat_pair

    from enjade import SceneCfg, Simulation, SimulationCfg, SolverSettings

    scene = SceneCfg(rods={"rope": strand()}, obstacles=(dat_pair(geometry, "mesh")[0],))
    options = SolverSettings(affine_bodies=False, hybrid_dat_coordinates=coordinates)
    with pytest.raises(ValueError, match="mesh_hybrid"):
        Simulation(scene, cfg=SimulationCfg(solver=options))
    sim = Simulation(scene, cfg=SimulationCfg(solver=SolverSettings.mesh_hybrid()))
    assert sim.world.body_dofs == 12
