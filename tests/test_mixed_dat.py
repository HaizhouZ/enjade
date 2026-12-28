"""Affine articulation contact with deformable surfaces."""
import numpy as np
import pytest
from solver_helpers import box

from enjade.model.joints import JointModel
from enjade.model.primitive import Primitive
from enjade.model.scene import cloth, tetrahedron
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def mixed_model(shape=None, *, shell=False):
    palm = box(center=(0., 0., .1))
    palm.primitives = (shape if shape is not None else Primitive.box([.12, .12, .02]),)
    finger = box(center=(.16, 0., .1))
    finger.primitives = (Primitive.capsule(.01, .025),)
    joints = [
        JointModel(-1, 0, "prismatic", parent_position=[0., 0., .1], kp=1000., kd=20.),
        JointModel(0, 1, parent_position=[.16, 0., 0.]),
    ]
    soft = cloth(5, size=.12, height=.14, pinned=False) if shell else tetrahedron(height=.14)
    model = soft.with_bodies([palm, finger]).with_joints(joints)
    model.contact.capacity = 256
    return model


def test_tet_on_finite_box_with_prismatic_gripper():
    """Issue #2. Both fingers enter the floor's swept candidates during impact."""
    from enjade.model.body_model import BodyModel
    from enjade.model.scene import Model

    lift = (0., 0., .06)
    bodies = [BodyModel((), (), .15, .0002 * np.eye(3), translation=lift)]
    joints = [JointModel(-1, 0, "prismatic", parent_position=lift, kp=80., kd=4.)]
    size = np.array([.015, .04, .04])
    inertia = .08 / 3 * np.diag(size @ size - size**2)
    for side in (-1, 1):
        x = side * .075
        frame = np.array([1., 0., -side, 0.]) / np.sqrt(2)
        joints.append(JointModel(0, len(bodies), "prismatic", parent_position=(x, 0., 0.),
                                 parent_quaternion=frame, child_quaternion=frame, kp=40., kd=2.))
        bodies.append(BodyModel((), (), .08, inertia, translation=(x, 0., .06),
                                primitives=(Primitive.box(size),)))
    bodies.append(BodyModel((), (), 1., np.eye(3), mode="static", translation=(0., 0., -.025),
                            primitives=(Primitive.box([1., 1., .025]),)))
    q = [[-.03, -.03, .01], [.03, -.03, .01], [0., .03, .01], [0., 0., .07]]
    model = Model.mesh(q, tets=[[0, 1, 2, 3]], mass=.0045, solid=(1e4, .3, 0.),
                       bodies=bodies, joints=joints)
    model.data.excluded_body_pairs = np.array([[0, 1], [0, 2], [1, 2]], np.int32)
    sim = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=.005))
    run = sim.capture_run(joint_io="position", record=256)
    for _ in range(64):
        status = run.launch(4).result()
        assert status["error"] == 0, status
    assert status["completed"] == 256
    for record in run.records:
        xyz = record.positions.numpy()[:, :4]
        assert np.isfinite(xyz).all() and np.isfinite(record.poses.numpy()).all()
        assert xyz[:, :, 2].min() >= -8e-7
        assert xyz[-1, :3, 2].max() < .001


def test_affine_palm_history_uses_previous_material_point():
    """Slip must compare the same palm and mesh witnesses in both frames."""
    model = mixed_model()
    sim = Simulation(model, cfg=SimulationCfg(dt=.005, sweeps=8, solver=SolverSettings.mesh_hybrid()))
    run = sim.capture_run(record=64)
    world = sim.worlds[0]
    history = world.contact_history
    assert history is not None
    for _ in range(64):
        pose = world.body_pose.numpy().astype(float)
        points = world.positions().astype(float)
        assert run.launch(1).result()["error"] == 0
        slots = history.rows[:int(history.control[1].item())].numpy()
        for slot in slots[slots >= 0]:
            data = history.data.numpy()[:, slot]
            if data[16] != 1 or np.any(data[17:20]):
                continue
            ids = history.ids.numpy()[:, slot]
            weights = history.weights.numpy()[:, slot]
            soft = (ids >= 0) & (ids < model.soft_vertex_count)
            if not soft.any():
                continue
            palm = pose[0, :3] + data[20:23] @ pose[0, 3:].reshape(3, 3)
            expected = weights[0] * palm + weights[soft] @ points[ids[soft]]
            np.testing.assert_allclose(data[:3], expected, atol=1e-7, rtol=0)
            return
    pytest.fail("Missing analytic palm to soft mesh contact")


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("shell", [False, True])
def test_mixed_impact_and_reset(hybrid, shell):
    model = mixed_model(shell=shell)
    ns = model.soft_vertex_count
    settings = (SolverSettings.mesh_hybrid(inner=5, record_dat_stats=True) if hybrid
                else SolverSettings(affine_bodies=True, joint_dat=True))
    sim = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=.005, sweeps=8, solver=settings))
    run = sim.capture_run(record=64)
    seen = []
    final_rows = []
    for frame in range(64):
        if frame == 32:
            run.reset([0])
        result = run.launch(1).result()
        assert result["error"] == 0, (frame, result)
        seen.append(bool(np.any(sim.worlds[1].contact_snapshot(forces_only=True)["lam"])))
        if hybrid:
            report = sim.dat_report(1)
            assert report["final_columns"] == 2 + ns
            final_rows.append(report["final_rows"])
    assert not seen[0] and any(seen)
    if hybrid:
        assert any(final_rows[seen.index(True):])
    poses = run.records[1].poses.numpy().astype(float)
    points = run.records[1].positions.numpy()[:, :ns].astype(float)
    palm = poses[:, 0]
    axes = palm[:, 3:].reshape(-1, 3, 3).swapaxes(1, 2)
    local = np.linalg.solve(axes, (points - palm[:, None, :3]).swapaxes(1, 2))
    assert local[:, 2].min() >= .02 - 8e-7
    np.testing.assert_allclose(run.records[0].positions[:33].numpy()[:, :ns], points[:33], atol=1e-6)


@pytest.mark.parametrize("unit", ["m", "cm"])
def test_coupled_fraction_lp(unit):
    """A single palm support limits three independent moving face vertices."""
    from enjade.common.fields import Field

    model = mixed_model().to_length_unit(unit)
    sim = Simulation(model, cfg=SimulationCfg(solver=SolverSettings.mesh_hybrid()))
    solver = sim._solvers[0]
    final = solver.final_accept.__self__.joint_acceptance
    headers = final.candidates.I
    base = int(headers[0, Field.dat_candidates].numpy())
    offset = int(headers[0, Field.vertex_body].numpy())
    owners = headers[0, offset:offset + final.integration.positions.shape[1]].numpy()
    proxy = int(np.flatnonzero(owners == 0)[0])
    headers[0, Field.candidate_count] = 1
    headers[0, base:base + 5] = np.array([0, proxy, 0, 1, 2], np.int32)
    # Each row is palm + vertex <= 1.2. The fourth VT slot is padding.
    gap = (1.2 + model.contact.dat_bound_push) / model.contact.dat_gamma
    final.candidates.Coefficients[0, 0] = (
        np.array([gap, gap, gap, 0, -1, -1, -1, -1], np.float32) * model.units_per_meter
    )
    final.iteration.Caps.fill_(1.)
    final.iteration.Caps[0, 3] = .25
    final.iteration.Caps[0, -1] = .75
    final.rigid.trial.copy_(final.rigid.anchor)
    # Equal closing coefficients split the intermediate budget evenly.
    # The terminal pass must recover the unsplit bound from the same inputs.
    local = solver.joint_acceptance
    local.call_path()
    local.rows_kernel()
    local.solve()
    assert local.integration.status.numpy()[0, 2] == 0
    np.testing.assert_allclose(local.JointPrevious.numpy()[0], [.6, .75], atol=2e-6)
    np.testing.assert_allclose(local.integration.factors.numpy()[0, :4], [.6, .6, .6, .25], atol=2e-6)
    final.call_path()
    final.rows_kernel()
    final.solve()
    assert final.integration.status.numpy()[0, 2] == 0
    assert final.Rows.numpy()[0] == 4
    np.testing.assert_allclose(final.JointPrevious.numpy()[0], [.2, .75], atol=2e-6)
    np.testing.assert_allclose(final.integration.factors.numpy()[0, :4], [1, 1, 1, .25], atol=2e-6)


@pytest.mark.parametrize("hybrid", [False, True])
def test_box_plane_without_soft_points(hybrid):
    from enjade.model.scene import Model

    bodies = [box(center=(x, 0., .025)) for x in (-.04, .04)]
    for body in bodies:
        body.primitives = (Primitive.box([.02, .02, .02]),)
    joint = JointModel(0, 1, parent_position=[.04, 0., 0.], child_position=[-.04, 0., 0.])
    model = Model.mesh([], bodies=bodies, planes=[(0, 0, 1, 0)]).with_joints([joint])
    model.contact.self_contact = False
    model.contact.capacity = 256
    settings = SolverSettings(affine_bodies=True, joint_dat=True,
                              hybrid_dat_coordinates="unit" if hybrid else None)
    sim = Simulation(model, cfg=SimulationCfg(solver=settings))
    run = sim.capture_run(record=32)
    assert run.launch(32).result()["error"] == 0
    poses = run.records[0].poses.numpy().astype(float)
    gap = poses[..., 2] - .02 * abs(poses[..., 5::3]).sum(axis=-1)
    assert -8e-7 <= gap.min() < .001


def test_mixed_edge_and_rigid_pair_rows():
    """Retain all four EE inequalities but only one duplicated rigid support pair."""
    from enjade.common.fields import Field

    model = mixed_model()
    sim = Simulation(model, cfg=SimulationCfg(solver=SolverSettings.mesh_hybrid()))
    final = sim._solvers[0].final_accept.__self__.joint_acceptance
    headers = final.candidates.I
    base = int(headers[0, Field.dat_candidates].numpy())
    offset = int(headers[0, Field.vertex_body].numpy())
    owners = headers[0, offset:offset + final.integration.positions.shape[1]].numpy()
    a, b = (int(np.flatnonzero(owners == i)[0]) for i in (0, 1))
    headers[0, Field.candidate_count] = 2
    headers[0, base:base + 10] = np.array([1, 0, 1, 2, 3, 1, a, a, b, b], np.int32)
    gap = (1 + model.contact.dat_bound_push) / model.contact.dat_gamma
    final.candidates.Coefficients[0, :2] = np.array([[gap] * 4 + [-1] * 4] * 2, np.float32)
    final.iteration.Caps.fill_(1.)
    final.rigid.trial.copy_(final.rigid.anchor)
    final.call_path()
    final.rows_kernel()
    final.solve()
    assert final.integration.status.numpy()[0, 2] == 0
    assert final.Rows.numpy()[0] == 5
    np.testing.assert_allclose(final.JointPrevious.numpy().sum(), 1., atol=2e-6)
    points = final.integration.factors.numpy()[0, :4]
    np.testing.assert_allclose(points[:2, None] + points[None, 2:], 1., atol=2e-6)


@pytest.mark.parametrize("shape", [Primitive.sphere(.02), Primitive.capsule(.01, .01)])
def test_round_support_tet_contact(shape):
    model = mixed_model(shape)
    sim = Simulation(model, cfg=SimulationCfg(dt=.005, sweeps=8, solver=SolverSettings.mesh_hybrid()))
    run = sim.capture_run(record=20)
    contacts = []
    for _ in range(20):
        assert run.launch(1).result()["error"] == 0
        contacts.append(bool(np.any(sim.worlds[0].contact_snapshot(forces_only=True)["lam"])))
    assert not contacts[0] and any(contacts)
    assert np.isfinite(run.records[0].positions.numpy()).all()


@pytest.mark.parametrize("hybrid", [False, True])
def test_mixed_compact_matches_split(hybrid, monkeypatch):
    """Compare the fused anchor with independent launches through an impact."""
    from enjade.solver import dual_state_step

    settings = (SolverSettings.mesh_hybrid(inner=5) if hybrid
                else SolverSettings(affine_bodies=True, joint_dat=True))
    cfg = SimulationCfg(dt=.005, sweeps=8, solver=settings)
    records = []
    for enabled in (True, False):
        if not enabled:
            monkeypatch.setattr(dual_state_step, "_compact_affine", lambda model, threads: False)
        sim = Simulation(mixed_model(), cfg=cfg)
        assert sim._solvers[0]._fused_anchor is enabled
        run = sim.capture_run(record=32)
        assert run.launch(32).result()["error"] == 0
        record = run.records[0]
        records.append([t.numpy() for t in (record.poses, record.positions, record.joint_states)])
    for fused, split in zip(*records, strict=True):
        np.testing.assert_array_equal(fused, split)


def test_affine_capsule_mesh_near_contact():
    """A supporting vertex approaches the capsule side under affine shear."""
    import cuda.bindings.driver as cuda
    from solver_helpers import probe_library

    from enjade.common import runtime as gpu

    radius, half = .008, .012
    a = np.array([[1.01, .02, .01], [.01, .99, .03], [.001, .01, 1.]])
    pose = np.r_[[0., 0., 0.], a.T.ravel()]
    # Construct mesh vertices from exact affine supports. The nearest point
    # is strictly inside the axial segment, away from both spherical caps.
    gap = 2e-6
    triangles = []
    for phi in np.linspace(.1, 6., 32):
        normal = np.cross(a[:, 2], [np.cos(phi), np.sin(phi), 0])
        normal /= np.linalg.norm(normal)
        local = a.T @ normal
        vertex = a @ (radius * local / np.linalg.norm(local) + [0, 0, .003]) + gap * normal
        tangent = np.cross(normal, a[:, 2])
        triangles.append([vertex, vertex + .004 * (normal + tangent),
                          vertex + .003 * (normal - a[:, 2])])
    n = len(triangles)
    args = [
        gpu.tensor(np.tile(pose, (n, 1, 1)).astype(np.float32)),
        gpu.tensor(np.array([[2, 0, 0, 0]], np.int32)),
        gpu.tensor(np.r_[np.zeros(3), np.eye(3).ravel(), radius, half, 0][None].astype(np.float32)),
        gpu.tensor(np.asarray(triangles, np.float32)),
        gpu.tensor(np.array([[0, 1, 2]], np.int32)),
        gpu.zeros((n, 1, 7)), gpu.zeros((n, 1, 2), dtype=gpu.int32), gpu.zeros((n, 1, 3)),
    ]
    probe_library()["box_mesh"](
        *(v.as_cute() for v in args), cuda.CUstream(gpu.current_stream().cuda_stream)
    )
    result, status, normals = (v.numpy()[:, 0] for v in args[-3:])
    np.testing.assert_array_equal(status[:, 0], 1)
    np.testing.assert_allclose(result[:, 0], gap, atol=1e-7)
    for triangle, normal in zip(triangles, normals, strict=True):
        axis = a.T @ normal
        lower = -radius * np.linalg.norm(axis) - half * abs(axis[2]) - max(triangle @ normal)
        assert gap - 1e-7 <= lower <= gap + 1e-8


@pytest.mark.parametrize("pairs", [1, 33, 1025])
@pytest.mark.parametrize("split", [False, True])
def test_mixed_jacobi_endpoint_tiles(pairs, split):
    """A reversed edge uses columns 2 and 0, including the large-row fallback."""
    from enjade.common.fields import Field

    bodies = [box(center=(i * .1, 0., .3)) for i in range(3)]
    for body in bodies:
        body.primitives = (Primitive.box([.02, .02, .02]),)
    joints = [JointModel(i, i - 1, parent_position=[-.1, 0., 0.]) for i in (1, 2)]
    model = tetrahedron(height=.6).with_bodies(bodies).with_joints(joints)
    model.contact.capacity = 2048
    sim = Simulation(model, cfg=SimulationCfg(solver=SolverSettings.mesh_hybrid()))
    block = sim._solvers[0].joint_acceptance
    if split:
        block.initialize_propagation(block.rounds)
    assert block.row_shape[1] == 3
    assert block.Local.shape[-1] == block.Raw.shape[-1] == 2 * 32
    headers = block.candidates.I
    base = int(headers[0, Field.dat_candidates].numpy())
    offset = int(headers[0, Field.vertex_body].numpy())
    owners = headers[0, offset:offset + block.integration.positions.shape[1]].numpy()
    a, b = (int(np.flatnonzero(owners == i)[0]) for i in (2, 0))
    headers[0, Field.candidate_count] = pairs
    headers[0, base:base + 5 * pairs] = np.tile(np.array([1, a, a, b, b], np.int32), pairs)
    gap = (.5 + model.contact.dat_bound_push) / model.contact.dat_gamma
    row = np.array([gap] * 4 + [-2, -2, 1, 1], np.float32)
    block.candidates.Coefficients[0, :pairs] = np.tile(row, (pairs, 1))
    block.iteration.Caps.fill_(1.)
    block.rigid.trial.copy_(block.rigid.anchor)
    block.call_path()
    block.rows_kernel()
    assert block.Rows.numpy()[0] == pairs
    np.testing.assert_array_equal(block.SoftId.numpy()[0, :pairs], np.tile([0, 2], (pairs, 1)))
    for data, expected in ((block.Raw, [-1, 2]), (block.Local, [-.5, 1])):
        rows = data.numpy().reshape(-1, 2, 32).transpose(0, 2, 1).reshape(-1, 2)
        np.testing.assert_array_equal(rows[:pairs], np.tile(expected, (pairs, 1)))
    block.solve()
    assert block.integration.status.numpy()[0, 2] == 0
    np.testing.assert_allclose(block.JointPrevious.numpy()[0], [1., 1., .75], atol=2e-6)


def test_scalar_lp_common_spans():
    """Both row sources must fully overwrite identical LP spans across grid strides."""
    import cutlass

    from enjade.common import runtime as gpu
    from enjade.contact.dat_joint import bind_program, pack_scalar_rows

    n, rows = 21, 131
    i = np.arange(rows, dtype=np.int32)
    ids = np.column_stack([i % 8, 8 + i % 13])
    tiled = np.zeros(((rows + 31) // 32, 2, 32), np.float32)
    tiled[i // 32, 0, i % 32] = -.5
    tiled[i // 32, 1, i % 32] = 1.
    keys = np.column_stack([np.zeros_like(i), i])
    endpoints = np.tile(np.array([-2., 4.], np.float32), (rows, 1))
    results = []
    for columns, data, bound in ((n, tiled, .75), (0, endpoints, 3.)):
        owners = gpu.empty(2 * rows, dtype="int32")
        values = gpu.empty(14 * rows, dtype="float64")
        rhs = gpu.empty(rows, dtype="float64")
        values.fill_(9.)
        pack = bind_program(
            pack_scalar_rows, gpu.tensor(data), gpu.tensor(np.full(rows, bound, np.float32)),
            gpu.tensor(np.array([rows], np.int32)), owners, values, rhs, cutlass.Int32(columns),
            gpu.tensor(ids), gpu.tensor(keys), blocks=1,
        )
        pack()
        results.append((owners.numpy(), values.numpy(), rhs.numpy()))
    for ordered, compact in zip(*results, strict=True):
        np.testing.assert_array_equal(ordered, compact)
    starts, spans, bounds = results[1]
    np.testing.assert_array_equal(bounds, .75)
    np.testing.assert_array_equal(starts.reshape(-1, 2), np.maximum(ids - 6, 0))
    assert np.count_nonzero(spans) == 2 * rows


@pytest.mark.parametrize("count", [0, 1, 9, 32, 33, 129, 1025])
def test_mixed_terminal_row_order(count):
    """Permuted scalar rows, including duplicate endpoints, must pack identically."""
    import cutlass

    from enjade.aot.dispatch import programs
    from enjade.common import runtime as gpu

    capacity = count + 7
    rng = np.random.default_rng(17)
    keys = rng.integers(0, 4, (capacity, 2), dtype=np.int32)
    values = rng.integers(-2, 3, (capacity, 2)).astype(np.float32)
    bounds = rng.integers(0, 3, capacity).astype(np.float32)
    keys[:2], values[:2], bounds[:2] = keys[0], values[0], bounds[0]
    bits = np.column_stack((keys, values.view(np.int32), bounds.view(np.int32)))
    index = np.lexsort(bits[:count, ::-1].T)
    expected = np.concatenate((bits[index], bits[count:]))
    order = np.r_[rng.permutation(count), np.arange(count, capacity)]
    ids, soft, rhs = (gpu.tensor(a[order].reshape(-1)) for a in (keys, values, bounds))
    dummy = gpu.zeros(1)
    integer = gpu.zeros(1, dtype="int32")
    tiles = ((capacity + 31) // 32, 64)
    args = (dummy, dummy, integer, gpu.empty(tiles), gpu.empty(2 * capacity),
            gpu.empty(capacity), gpu.zeros(1, dtype="float64"), integer, gpu.empty(tiles),
            rhs, soft, ids, gpu.tensor(np.array([count], np.int32)), gpu.zeros(3, dtype="int32"))
    # Zero joints isolates the final ordering of previously appended contact rows.
    gpu.BoundLaunch(
        programs().solver._hybrid_dat.local_jacobi.append_scalar,
        *(a.as_cute(1 if i in (3, 8) else 0) for i, a in enumerate(args)),
        *map(cutlass.Int32, (0, capacity, 1)),
    )()
    actual = np.column_stack((ids.numpy().reshape(-1, 2),
                              soft.numpy().view(np.int32).reshape(-1, 2),
                              rhs.numpy().view(np.int32)))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["static", "dynamic", "kinematic"])
@pytest.mark.parametrize("analytic", [False, True])
def test_single_obstacle_dat(mode, analytic):
    """No articulation is needed to clip motion against an obstacle."""
    obstacle = box(mode=mode, center=(.0, .0, .10))
    if analytic:
        obstacle.primitives = (Primitive.box([.02]*3),)
    model = cloth(5, size=.06, height=.121, pinned=False).with_bodies([obstacle])
    cfg = SimulationCfg(dt=.005, sweeps=5, solver=SolverSettings.mesh_hybrid())
    sim = Simulation(model, cfg=cfg)
    sim.world.velocity[:25, 2].fill_(-1.)
    result = sim.capture_run().launch(2).result()
    assert result["error"] == 0 and result["completed"] == 2
    assert sim.world.contact_snapshot()["ids"].size


@pytest.mark.parametrize("joint", ["fixed", "ball", "revolute", "prismatic"])
@pytest.mark.parametrize("surface", ["mesh", "box"])
def test_joint_pair_impact(joint, surface):
    """Compare attachment positions during contact with a separate incoming body."""
    from enjade.model.scene import Model

    bodies = [box(center=(x, 0., .2)) for x in (-.06, 0., .042)]
    if surface == "box":
        for body in bodies:
            body.primitives = (Primitive.box([.02]*3),)
    bodies[2].velocity[0] = -.6
    link = JointModel(0, 1, joint, parent_position=(.03, 0, 0), child_position=(-.03, 0, 0))
    model = Model.mesh([], bodies=bodies, joints=[link], planes=[(0, 0, 1, 0)])
    cfg = SimulationCfg(dt=.002, sweeps=6, gravity=(0., 0., 0.), solver=SolverSettings.mesh_hybrid())
    sim = Simulation(model, cfg=cfg)
    run = sim.capture_run()
    hit = False
    for _ in range(6):
        assert run.launch(1).result()["error"] == 0
        hit |= bool(np.any(sim.world.contact_snapshot()["lam"]))
        a, b, c = sim.world.body_pose.numpy()
        assert c[0] - b[0] >= .04 - 1e-5
        error = (a[:3] + .03*a[3:6]) - (b[:3] - .03*b[3:6])
        if joint == "prismatic":
            # Slide along the parent frame's local z axis is unconstrained.
            error = np.linalg.solve(a[3:].reshape(3, 3).T, error)[:2]
        assert abs(error).max() <= 1e-4 / np.sqrt(len(error)) + 8e-7
        if joint in ("fixed", "prismatic"):
            assert abs(a[3:] - b[3:]).max() <= .01 / np.sqrt(3) + 8e-7
    assert hit and b[0] < 0


def pytest_generate_tests(metafunc):
    if "connected_pair" not in metafunc.fixturenames:
        return
    if metafunc.config.getoption("--long"):
        from contact_matrix import contacts

        cases = [row[1:-1] for row in contacts() if row[0] == "joint" and row[-1] != "prescribed"]
    else:
        cases = [(shape, "static", shape, "dynamic", "fixed", collide)
                 for shape in ("mesh", "capsule") for collide in (False, True)]
        cases.append(("cylinder", "dynamic", "capsule", "dynamic", "ball", True))
    metafunc.parametrize("connected_pair", cases, ids=lambda row: "-".join(map(str, row)))


def test_only_connected_pair(connected_pair):
    """An excluded pair has no BVH. A live pair must survive near-parallel support queries."""
    from solver_helpers import dat_pair
    from enjade.model.scene import Model

    a, left, b, right, kind, collide = connected_pair
    bodies = dat_pair(a, b, (left, right))
    link = JointModel(0, 1, kind, parent_position=(.0201, 0, 0),
                      child_position=(-.0201, 0, 0), collide_connected=collide)
    model = Model.mesh([], bodies=bodies, joints=[link], planes=[(0, 0, 1, 0)])
    model.contact.capacity = 512
    cfg = SimulationCfg(dt=.002, sweeps=3, gravity=(0., 0., 0.), solver=SolverSettings.mesh_hybrid())
    sim = Simulation(model, cfg=cfg)
    status = sim.capture_run().launch(1).result()
    assert status["completed"] == 1 and status["error"] == 0
    assert np.isfinite(sim.world.body_pose.numpy()).all()
    if "dynamic" in (left, right):
        assert bool(sim.world.contact_snapshot()["ids"].size) == collide


@pytest.mark.parametrize("joint", [False, True])
def test_cloth_body_impact_reacts_on_both_sides(joint):
    bodies = [box(center=(x, 0, .222)) for x in (0, .06)]
    for body in bodies:
        body.velocity[2] = -.45
    model = cloth(9, ground=False, pinned=False).with_bodies(bodies)
    if joint:
        model = model.with_joints([JointModel(0, 1, "revolute", parent_position=(.03, 0, 0),
                                              child_position=(-.03, 0, 0))])
        solver = SolverSettings.mesh_hybrid(inner=6)
    else:
        solver = SolverSettings(linesearch=False, inner=6)
    sim = Simulation(model, cfg=SimulationCfg(dt=.002, gravity=(0, 0, 0), sweeps=5, solver=solver))
    sim.enable_graph()
    sim.step()
    sim.step()
    assert sim.world.velocity.numpy()[:81, 2].min() < -.3
    assert np.all(sim.world.body_velocity.numpy()[:, 2] > -.449)
