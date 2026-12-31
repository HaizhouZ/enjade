"""Signed solid increments, repaired histories and local contact acceptance."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import mpm_scenes
import numpy as np
import pytest
from negative_helpers import expect_failure
from rotation_types import quaternion_matrix, rotation_matrix
from scipy.spatial.transform import Rotation
from solver_helpers import assert_surface, shape_distance

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.api import _compile
from enjade.backend.runtime import Tensor
from enjade.core.layout.primitive import ConvexPolyhedron
from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSand, MPMSettings, MPMSnow

if TYPE_CHECKING:
    from enjade.api.world import World
    from enjade.execution.runtime_dat import DATRefinementAlgo


def test_resting_grid_preserves_reference():
    from dataclasses import replace

    from contracts.scenes import fluid_scene

    from enjade import SceneCfg

    clay = fluid_scene("mixed").mpm["clay"]
    assert clay.settings is not None
    clay = replace(clay, settings=replace(clay.settings, gravity=(0, 0, 0)))
    sim = Simulation(SceneCfg(mpm={"block": clay}))
    assert sim.mpm is not None
    for _ in range(3):
        sim.step()
        np.testing.assert_allclose(sim.mpm.G.numpy(expected=np.float32), 0, atol=1e-6)
        np.testing.assert_allclose(sim.mpm.v.numpy(expected=np.float32), 0, atol=1e-6)


def test_inverted_cell_stress_and_psd():
    m, s = mpm_scenes.block(False, side=8)
    a = mpm_scenes.grid_assembly(s)
    # Mix two histories so that sum(V J^2) cannot be replaced with mean(J)^2.
    history = m.F.numpy(expected=np.float32).reshape(-1, 3, 3)
    history[::2, 0, 0] = 0.8
    history[::2, 1, 0] = 0.13
    m.F.copy_(history.reshape(-1, 9))
    # Prediction stores the exact grid reference used by incremental F.
    for stage in (*a.transfer_in, *s.execution.solvers[0].complete.prediction):
        stage()
    centers = m.centers.numpy(expected=np.float32)
    i = centers[:, 1].argmax()
    vol = centers[i, 1]
    mu, lam = m.parameters.numpy(expected=np.float32)[:2]
    bulk = mu + lam
    # Isolate a single occupied cell and subtract its inertial load.
    op = a.solid_grid
    count = int(a.grid.layout.numpy(expected=np.int32)[0])
    cells = op.cells.numpy(expected=np.int32)
    row = np.flatnonzero(cells[:count, 0] == i)[0]
    corners = cells[row, 1:]
    cells[:, 0] = -1
    scale = 0.25 / m.settings.spacing
    signs = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
    x = s.world.position_data[:count].numpy(expected=np.float32).copy()
    gradients = [
        np.diag([1.0, 1.0, -0.3]),
        np.diag([1.0, 1.0, 0.0]),
        np.zeros((3, 3)),
        rotation_matrix(Rotation, [0.2, 0.3, -0.1]),
    ]
    rng = np.random.default_rng(904)
    for _ in range(25):
        left, right = Rotation.random(2, random_state=rng).as_matrix()
        gradients.append(left @ np.diag(np.exp(rng.uniform(-1.5, 1.2, 3))) @ right.T)
    for L in gradients:
        s.world.position_data[:count].copy_((x @ L.T).astype(np.float32))
        cells[row, 0] = -1
        op.cells.copy_(cells)
        op.prepare()
        inertia = a.data.rhs.numpy(expected=np.float32).reshape(-1, 3)[corners]
        cells[row, 0] = i
        op.cells.copy_(cells)
        op.prepare()
        forces = a.data.rhs.numpy(expected=np.float32).reshape(-1, 3)[corners] - inertia
        P = -forces.T @ signs / (8 * scale * vol)
        tangent = (
            op.tangent.numpy(expected=np.float32)[row].astype(float).reshape(2, 3, 3)
        )
        shear, volume = tangent[0], tangent[1]
        hessian = np.outer(volume, volume)
        for axis in range(3):
            hessian[3 * axis : 3 * axis + 3, 3 * axis : 3 * axis + 3] += shear
        hessian /= scale**2 * vol
        cof = np.cross(np.roll(L, -1, axis=0), np.roll(L, -2, axis=0))
        f = history[:2].astype(float)
        j = np.linalg.det(f)
        B = (f @ f.transpose(0, 2, 1)).mean(axis=0)
        pressure = bulk * np.linalg.det(L) * np.mean(j**2) - (mu + bulk) * j.mean()
        np.testing.assert_allclose(P, mu * L @ B + pressure * cof, atol=0.6, rtol=2e-5)
        np.testing.assert_allclose(
            hessian,
            mu * np.kron(np.eye(3), B) + bulk * np.mean(j**2) * np.outer(cof, cof),
            atol=0.6,
            rtol=2e-5,
        )
        assert np.linalg.eigvalsh(hessian).min() >= 0
        if L[2, 2] <= 0 and np.array_equal(L[:2], np.eye(3)[:2]):
            assert P[2, 2] < 0
    assert not m.status.item()


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("sand", [False, True])
def test_recovered_trajectory(sand: bool):
    m, sim = mpm_scenes.block(sand, side=8)
    m.F.copy_(np.tile(np.diag([1, 0.9, -0.4]).astype("f").reshape(1, 9), (len(m.x), 1)))
    if sand:
        m.plastic_volume.fill_(1.25)
    sim.enable_graph()
    for step in range(24):
        sim.step()
        j = np.linalg.det(m.F.numpy(expected=np.float32).reshape(-1, 3, 3))
        assert j.min() > 0.5 and j.max() < 2
        if sand and step == 0:
            assert m.plastic_volume.numpy(expected=np.float32).mean() == 1.25
    if sand:
        assert abs(m.plastic_volume.numpy(expected=np.float32).mean() - 1.25) > 0.001


def test_signed_repair_and_sand_return():
    r = rotation_matrix(Rotation, [0.4, -0.2, 0.3])
    q = rotation_matrix(Rotation, [0.25, 0.55, -0.3])
    data = np.array(
        [
            [1.02, 0.8, -0.3],
            [0.95, 0, 1],
            [0.0, 0.0, 1.2],
            [0.0, 0.0, 0.0],
            [1.5, 0.65, 0.8],
            [1.4, 1.1, 1.1],
            [0.97, 0.97, 0.97],
        ]
    )
    f = (r @ (data[:, :, None] * np.eye(3)) @ q).astype(np.float32)
    m = MPMAlgo(
        np.tile([0.3] * 3, (len(f), 1)),
        0.0001,
        settings=MPMSettings(nodes=8, spacing=0.1),
        material=MPMSand(),
    )
    m.F.copy_(f.reshape(-1, 9))
    assert m.bulk is not None
    for apply in m.bulk.bind(m.budget, prepare=False):
        apply()
    out = m.F.numpy(expected=np.float32).reshape(-1, 3, 3)
    j = np.linalg.det(out)
    jp = m.plastic_volume.numpy(expected=np.float32)
    mu, lam, alpha = m.parameters.numpy(expected=np.float32)[:3]
    K = mu + lam
    assert m.status.item() == 0 and np.all(j > 0)
    np.testing.assert_allclose(jp[:4], 1.0)
    area = 1.02 * 0.8
    np.testing.assert_allclose(
        r.T @ out[0] @ q.T,
        np.diag([1.02, 0.8, (K + mu) * area / (mu + K * area**2)]),
        atol=2e-6,
    )
    np.testing.assert_allclose(j[4:] * jp[4:], np.linalg.det(f[4:]), atol=2e-6)
    np.testing.assert_allclose(out[6], f[6], atol=1e-6)
    assert jp[5] > 1 and jp[4] == 1
    tau = (
        mu * np.linalg.svd(out[4:], compute_uv=False) ** 2
        + (j[4:] * (K * (j[4:] - 1) - mu))[:, None]
    )
    deviator = tau - tau.mean(axis=1, keepdims=True)
    yield_f = np.sqrt(np.sum(deviator**2, axis=1)) + alpha * tau.sum(axis=1)
    assert yield_f.max() < 0.1 and abs(yield_f[0]) < 0.1


@pytest.mark.parametrize("n,elastic", [(1, False), (4, False), (6, False), (1, True)])
@pytest.mark.usefixtures("both_transfers")
def test_two_patches(n: int, elastic: bool):
    frames, _, _ = mpm_scenes.mixed_trial(None, n=n, elastic=elastic)
    assert frames[0]["rows"] is not None
    assert frames[0]["rows"] >= (1 if elastic else 3) and frames[0]["dz"] < 0
    np.testing.assert_allclose([f["free_vz"] for f in frames], -10.0, atol=2e-5)


def local_projection(mixed: bool):
    m, s = mpm_scenes.local_scene(True, obstacle="tet" if mixed else None)
    solver = s.execution.solvers[0]
    for stage in mpm_scenes.grid_assembly(s).transfer_in:
        stage()
    from types import MethodType

    from enjade.solver.hybrid_dat.grid import LocalGridDAT

    op = next(
        stage.__self__
        for stage in solver.local_grid_accept
        if isinstance(stage, MethodType) and stage.__name__ == "intermediate"
    )
    assert isinstance(op, LocalGridDAT)
    return m, s, op


@pytest.mark.parametrize("edge", [0, 1])
@pytest.mark.parametrize("mixed", [False, True])
def test_cancelling_chord(edge: int, mixed: bool):
    m, _s, op = local_projection(mixed)
    mapped, weights, coverage, delta, pairs, live, normal, coeff = op.buffers[:8]
    count, cols, vals, bounds = op.buffers[11:15]
    a, b = mapped.numpy(expected=np.int32)[0, :2]
    w = weights.numpy(expected=np.float32)[0]
    dx = np.zeros(delta.shape, np.float32)
    dx[0, a, 2] = -0.01 / w[0]
    dx[0, b, 2] = 0.01 / w[1]
    delta.copy_(dx)
    op.cover()
    assert coverage.numpy(expected=np.float32)[0, m.nodes, 3] >= 0.07999
    pairs_np = np.zeros(pairs.shape, np.int32)
    pairs_np[:5] = [
        edge,
        m.nodes,
        m.nodes if edge else m.fem_offset,
        m.fem_offset,
        m.fem_offset,
    ]
    pairs.copy_(pairs_np)
    normals = np.zeros(normal.shape, np.float32)
    normals[0, 0, 2] = 1
    normal.copy_(normals)
    projections = np.zeros(coeff.shape, np.float32)
    projections.reshape(-1, 8)[:, :4] = 0.003
    coeff.copy_(projections)
    live.fill_(1)
    op.rows()
    n = int(count.item())
    assert n == 3 + edge
    stride = 1 if mixed else 3
    np.testing.assert_equal(cols.numpy()[2 * n : 2 * n + 2], [stride * a, stride * b])
    np.testing.assert_allclose(
        vals.numpy(expected=np.float64)[[0, n]], [1, -1], atol=1e-6
    )
    assert 0 < bounds.numpy(expected=np.float64)[0] < 0.31
    # Both endpoints now share the same four grid nodes. Merge their
    # contributions before screening so a zero row cannot block motion.
    aliases = mapped.numpy(expected=np.int32)
    aliases[1] = aliases[0]
    mapped.copy_(aliases)
    copied = weights.numpy(expected=np.float32)
    copied[1] = copied[0]
    weights.copy_(copied)
    pairs_np[1:5] = [
        m.nodes,
        m.nodes if edge else m.nodes + 1,
        m.nodes + 1,
        m.nodes + 1,
    ]
    pairs.copy_(pairs_np)
    op.rows()
    assert count.item() == 0


@pytest.mark.parametrize(
    "removed",
    ["matrix_free", "sparse_transfer", "sorted_transfer", "stable_neo_hookean"],
)
def test_removed_mpm_routes(removed: str):
    expect_failure(MPMSettings, TypeError, removed, **{removed: False})


@pytest.mark.parametrize("snow", [False, True])
@pytest.mark.usefixtures("both_transfers")
def test_cohesive_return_and_recovery(snow: bool):
    material = MPMSnow() if snow else MPMClay()
    cfg = MPMSettings(nodes=12, spacing=0.05, gravity=(0, 0, 0), sweeps=3)
    x = np.indices((3, 3, 3)).reshape(3, -1).T * 0.015 + 0.25
    m = MPMAlgo(x, 0.015**3, settings=cfg, material=material)
    R = rotation_matrix(Rotation, [0.2, 0.1, -0.5])
    F = np.tile(R @ np.diag([1.08, 0.7, 1.0]), (len(x), 1, 1))
    F[0, 2] *= -1
    m.F.copy_(F.reshape(-1, 9))
    assert m.bulk is not None
    for apply in m.bulk.bind(m.budget, prepare=False):
        apply()
    out = m.F.numpy(expected=np.float32).reshape(-1, 3, 3)
    jp = m.plastic_volume.numpy(expected=np.float32)
    assert np.all(np.linalg.det(out) > 0)
    assert jp[0] == 1
    np.testing.assert_allclose(np.linalg.det(out)[1:] * jp[1:], 1.08 * 0.7, atol=2e-6)
    s = np.linalg.svd(out[1], compute_uv=False)
    if snow:
        np.testing.assert_allclose(s, [1.0075, 1, 0.975], atol=1.0e-6)
        assert jp[1] < 0.8
    else:
        assert jp[1] == 1
        assert np.linalg.norm(np.log(s) - np.log(s).mean()) == pytest.approx(
            0.04, abs=1e-6
        )
    model = _compile.mesh([], planes=[(0, 0, 1, 0.2)], mpm=m)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps)
    )
    m = sim.mpm
    assert m is not None
    sim.enable_graph()
    for _ in range(5):
        sim.step()
    assert m.status.item() == 0
    assert np.all(np.linalg.det(m.F.numpy(expected=np.float32).reshape(-1, 3, 3)) > 0)
    sim.reset([0])
    np.testing.assert_allclose(m.plastic_volume.numpy(expected=np.float32), 1.0)


@pytest.mark.parametrize(
    "obstacle", ["tet", "static", "dynamic", "kinematic", "rotating"]
)
@pytest.mark.parametrize("graph,elastic", [(True, False), (False, True)])
def test_mixed_unit_impact(obstacle: str, graph: bool, elastic: bool):
    frames, _, shape = mpm_scenes.mixed_trial(obstacle, graph=graph, elastic=elastic)
    assert frames[0]["rows"] is not None
    assert frames[0]["rows"] > 0
    np.testing.assert_allclose([f["free_vz"] for f in frames], -10.0, atol=3e-5)
    assert frames[0]["near_vz"] > -9.9
    if obstacle in ("dynamic", "tet"):
        assert frames[0]["dz"] < 0
    elif obstacle == "rotating":
        assert np.ptp(shape[-1, 1::2, 2]) > 1e-4
        if not elastic:
            edge = shape[-1, 4] - shape[-1, 0]
            angle = np.arctan2(-edge[2], edge[0])
            assert 0.56 < angle <= 0.6 + 1e-6
    elif obstacle == "kinematic":
        assert frames[-1]["dz"] > 0
    else:
        np.testing.assert_array_equal(shape[0], shape[-1])


def test_mixed_inclined_plane():
    result, q, _ = mpm_scenes.mixed_trial("rotating", incline=True)
    assert np.min((q[:, :, 2] - q[:, :, 0] + 0.56) * 2**-0.5) >= 0.005 - 1e-6
    assert result[-1]["free_vz"] > -9


def test_mixed_motion_groups():
    from solver_helpers import box

    from enjade.core.layout.joints import JointModel
    from enjade.solver.hybrid_dat.grid import motion_groups

    model = _compile.mesh(
        [],
        bodies=[box(mode="static"), *[box(mode="dynamic") for _ in range(4)]],
        joints=[
            JointModel(parent=i, child=j)
            for i, j in [(-1, 0), (0, 1), (1, 3), (0, 2), (3, 4)]
        ],
    )
    assert motion_groups(model) == ([0, 1, 2, 1, 1], [0, 1, 4, 5], [0, 1, 3, 4, 2])


def test_mixed_large_graph():
    # A large grid uses a graph conditional around all intermediate passes.
    # Contact opens again on the last step. No old cap may survive it.
    _, x, verts = mpm_scenes.mixed_trial("dynamic", cap=8192, graph=False)
    captured, y, actual = mpm_scenes.mixed_trial("dynamic", cap=8192)
    assert captured[0]["rows"] is not None
    assert captured[0]["rows"] > 0
    assert captured[-1]["rows"] == 0
    np.testing.assert_allclose(x, y, atol=2e-5)
    np.testing.assert_allclose(verts, actual, atol=2e-5)


@pytest.mark.parametrize("steps,speed", [(3, 10.0), (24, 1.25)])
@pytest.mark.parametrize("spatial", ["auto", True], ids=["default", "unit"])
def test_mixed_rotating_face(steps: int, speed: float, spatial: bool | str):
    """The default route and explicit nodal solve must meet the same physical limits."""
    assert SolverSettings().hybrid_dat_coordinates == "auto"
    result, q, shape = mpm_scenes.mixed_trial(
        "rotating", spatial, steps=steps, speed=speed
    )
    assert "local mixed grid DAT" in result[0]["solver"]
    np.testing.assert_allclose([f["free_vz"] for f in result], -speed, atol=3e-5)
    axis = shape[-1, 4] - shape[-1, 0]
    assert np.arctan2(-axis[2], axis[0]) == pytest.approx(0.60, abs=2e-5)
    np.testing.assert_allclose(q[0, 16:, 2] - q[-1, 16:, 2], 0.125, atol=1e-5)


@pytest.mark.parametrize("mixed", [True, False])
def test_grid_sweep_diagonals(mixed: bool):
    # With equal positive x and y displacement the full chord has zero
    # projection on (1,-1,0), yet a single accepted node can move along it.
    m, _s, op = local_projection(mixed)
    mapped, weights, coverage, delta = op.buffers[:4]
    w = weights.numpy(expected=np.float32)[0]
    ids = mapped.numpy(expected=np.int32)[0, :4]
    assert np.min(w) > 0 and np.min(ids) >= 0
    axes = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, -1, 0],
            [1, 0, 1],
            [1, 0, -1],
            [0, 1, 1],
            [0, 1, -1],
        ]
    )
    corners = np.indices((2,) * 4).reshape(4, -1).T
    rng = np.random.default_rng(5973)
    for trial in range(12):
        x = np.zeros(delta.shape, dtype=np.float32)
        q = rng.normal(0, 0.005, (4, 3))
        if trial == 0:
            q = np.zeros((4, 3))
            q[0, 0] = q[1, 1] = 0.01
        x[0, ids, :3] = q / w[:, None]
        x[0, m.nodes, :3] = q.sum(axis=0)
        delta.copy_(x)
        op.cover()
        bend, radius = coverage.numpy(expected=np.float32)[0, m.nodes, 3:5]
        partial = corners @ q
        assert np.linalg.norm(partial, axis=1).max() <= radius + 1e-8
        high = np.maximum(q.sum(0) @ axes.T, 0)
        low = np.minimum(q.sum(0) @ axes.T, 0)
        pad = np.abs(axes).sum(1) * bend / 8
        assert np.all(partial @ axes.T <= high + pad + 1e-8)
        assert np.all(partial @ axes.T >= low - pad - 1e-8)


def test_mesh_budget_strides_mixed_rows(monkeypatch: pytest.MonkeyPatch):
    """One worker block still sees all candidates and PCG rows."""
    from enjade.core.budget import MeshBudget

    def run():
        m, sim = mpm_scenes.local_scene(True, obstacle="static", n=14, cap=2048)
        sim.enable_graph()
        sim.step()
        (report,) = sim.execution_report()
        dat = sim.dat_report()
        assert "final_rows" in dat
        rows = dat["final_rows"]
        assert rows > 128
        m.check()
        return (
            report,
            rows,
            m.x.numpy(expected=np.float32),
            sim.world.contact_snapshot(forces_only=True),
        )

    ref, rows, x, contacts = run()
    assert "mpm" in ref
    width = ref["mpm"]["row_grid"]
    assert isinstance(width, int) and width > 1
    with monkeypatch.context() as patch:
        patch.setattr(MeshBudget, "share", property(lambda self: 1))
        actual, count, q, bound = run()
    assert "grid" in actual and "mpm" in actual
    assert actual["grid"] == 1
    for key in ("share", "row_grid", "response_grid", "support_grid", "product_grid"):
        assert actual["mpm"][key] == 1
    assert not actual["mpm"]["shared_relaxation"]
    assert count == rows
    np.testing.assert_allclose(q, x, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(bound["keys"], contacts["keys"])


@pytest.mark.parametrize("obstacle", [None, "tet", "rotating"])
@pytest.mark.parametrize(
    "local,spatial", [(False, "auto"), (False, True), (True, False)]
)
def test_mpm_mesh_rejects_nonlocal_contact(
    obstacle: str | None, local: bool, spatial: bool | str
):
    with pytest.raises(ValueError, match="requires local grid DAT"):
        mpm_scenes.local_scene(local, obstacle=obstacle, spatial=spatial)


def test_grid_dat_rejects_solver_downgrade():
    _, sim = mpm_scenes.local_scene(True, obstacle="rotating", spatial="auto")
    with pytest.raises(ValueError, match="requires local grid DAT"):
        sim.solver_options.hybrid_dat_coordinates = None
    assert sim.solver_options.hybrid_dat_coordinates == "auto"
    report = sim.execution_report()[0]
    assert "mpm" in report
    assert report["mpm"]["dat_coordinates"] == "unit"
    sim.enable_graph()
    sim.step()
    assert sim.world.model.mpm is not None
    sim.world.model.mpm.check()


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize(
    "kind", ["mesh", "box", "cylinder", "sphere", "capsule", "convex"]
)
@pytest.mark.parametrize("affine", [False, True])
def test_grid_shape_impact(
    elastic: bool, kind: str, affine: bool, monkeypatch: pytest.MonkeyPatch
):
    from enjade.core.layout.primitive import Primitive

    shape: dict[str, Primitive | Literal["convex"] | None] = {
        "mesh": None,
        "box": Primitive.box([0.18, 0.18, 0.03]),
        "cylinder": Primitive.cylinder(0.18, 0.03),
        "sphere": Primitive.sphere(0.03),
        "capsule": Primitive.capsule(0.025, 0.005),
        "convex": "convex",
    }
    m, sim = mpm_scenes.local_scene(
        True,
        spatial="auto",
        obstacle="dynamic",
        elastic=elastic,
        affine=affine,
        primitive=shape[kind],
    )
    assert sim.capture_run().launch(1).result()["error"] == 0
    m.check()
    z = m.x.numpy(expected=np.float32)[:, 2]
    # Only the near patch is blocked. The dynamic obstacle must receive the reaction.
    assert z[: len(z) // 2].min() > z[len(z) // 2 :].min() + 0.001
    assert sim.world.body_pose.numpy(expected=np.float32)[0, 2] < 0.169999

    if elastic and kind != "mesh":
        # Replay the same step eagerly so the contract sees intermediate
        # accepted anchors, including the deformed body and moving particles.
        sim.reset()
        solver = sim.execution.solvers[0]
        finish = solver.finish_outer
        seen = 0

        def checked(
            accept: Callable[[bool], object] | None = None,
            *,
            mesh_recovered: bool = False,
        ):
            nonlocal seen
            finish(accept, mesh_recovered=mesh_recovered)
            _check_particle_separation(sim.world, solver.dat)
            seen += 1

        monkeypatch.setattr(solver, "finish_outer", checked)
        sim.step()
        assert seen == sim.sweeps


def _check_particle_separation(world: World[Tensor], dat: DATRefinementAlgo):
    points = dat.integration.positions.numpy(expected=np.float32)[
        0, world.model.material_slice("mpm")
    ]
    pose = dat.body.anchor.numpy()
    n = len(points)
    ids = np.tile([0, -1, 0, -1, -1], (n, 1)).astype(np.int32)
    query = np.repeat(points[:, None], 3, axis=1)
    result, status, normal = shape_distance(world, np.repeat(pose, n, 0), query, ids)
    np.testing.assert_array_equal(status[:, 0], 1)
    q = pose[0, 0].astype(float)
    A = (
        quaternion_matrix(Rotation, np.roll(q[3:], -1))
        if len(q) == 7
        else q[3:].reshape(3, 3).T
    )
    (shape,) = world.model.bodies[0].collision_shapes
    support = np.array([shape.support(-A.T @ d) for d in normal])
    if support.ndim == 1:
        assert isinstance(shape, ConvexPolyhedron)
        support = shape.vertices[support]
    lower = np.einsum("ij,ij->i", support @ A.T + q[:3] - points, normal)
    assert isinstance(world.model.data.collision_thickness, Tensor)
    radii = world.model.data.collision_thickness[
        world.model.material_slice("mpm")
    ].numpy(expected=np.float32)
    assert (lower >= radii - 2.0e-6).all()
    left, right = result[:, 1:4], result[:, 4:]
    assert_surface(shape, (left - q[:3]) @ np.linalg.inv(A.T))
    np.testing.assert_allclose(points, right, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        np.linalg.norm(left - right, axis=1), result[:, 0], atol=2e-7
    )
