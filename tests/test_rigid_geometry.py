from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations_with_replacement
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import numpy.typing as npt
import pytest
from contact_matrix import DISTANCE_PAIRS, SIMPLEX
from hypothesis import example, given, settings
from hypothesis import strategies as st
from rotation_types import (
    RotationApply,
    RotationQuaternionFactory,
    RotationValue,
    RotationVectorFactory,
)
from scipy.spatial.transform import Rotation
from solver_helpers import (
    assert_surface,
    box,
    cloth,
    make_scene,
    probe_library,
    shape_distance,
)

from enjade import PlaneCfg, SceneCfg
from enjade.api import _compile
from enjade.api.model import Model
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.core.layout.body_model import rotation
from enjade.core.layout.data import BodyPhase
from enjade.core.layout.joints import JointModel
from enjade.core.layout.primitive import Primitive

if TYPE_CHECKING:
    from enjade.api.world import World
    from enjade.backend.runtime import Tensor
    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import RigidStages
    from enjade.core.layout.body_model import BodyModel
    from enjade.execution.dual_state_step import DualStateSolve
    from enjade.execution.scheduler.execution import ExecutionReport
    from enjade.solver.hybrid_dat.bounded_admission import AdmissionGraph
    from enjade.solver.hybrid_dat.dat_rows import Solve
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep


def _rotvec(factory: RotationVectorFactory, value: list[float]) -> RotationValue:
    return factory.from_rotvec(np.asarray(value, dtype=np.float64).reshape(1, 3))


def _from_quat(
    factory: RotationQuaternionFactory, value: npt.NDArray[np.float64]
) -> RotationValue:
    return factory.from_quat(value.reshape(-1, 4))


def _apply(rotation: RotationApply, value: Sequence[float]) -> npt.NDArray[np.float64]:
    return rotation.apply(np.asarray(value, dtype=np.float64).reshape(1, 3))


def _body(solver: DualStateSolve) -> RigidStages:
    if solver.body_transition is None:
        raise ValueError("Expected rigid transition")
    return solver.body_transition


def _cache(report: ExecutionReport) -> list[int]:
    if "cache" not in report:
        raise KeyError("Expected contact cache counters")
    return report["cache"]


@pytest.mark.parametrize("affine", [False, True])
def test_box_mesh_witnesses(affine: bool):
    import cuda.bindings.driver as cuda

    from enjade.backend import runtime as gpu

    rotation_body = _rotvec(Rotation, [0.3, -0.4, 0.1])
    frame = np.take(rotation_body.as_matrix(), 0, axis=0)
    position = np.array([0.1, -0.23, 0.02])
    if affine:
        frame = np.matmul(frame, np.array([[1.2, 0.3, 0], [0, 0.9, 0.1], [0, 0, 0.8]]))
        pose = np.r_[position, frame.T.ravel()]
    else:
        pose = np.r_[position, np.roll(rotation_body.as_quat()[0], 1)]
    offset = np.array([0.02, 0.01, -0.005])
    local = np.take(_rotvec(Rotation, [0.2, 0.4, -0.3]).as_matrix(), 0, axis=0)
    axes = np.asarray(np.matmul(frame, local), dtype=np.float64)
    center = position + np.matmul(frame, offset)
    extents = np.array([0.04, 0.025, 0.015])
    rng = np.random.default_rng(12)
    # Each triangle lies beyond one of the six faces. Include triangles
    # extending beyond the other faces to exercise edge and corner witnesses.
    triangles = rng.uniform(-2, 2, (96, 3, 3))
    for i, tri in enumerate(triangles):
        tri[:, i % 3] = (1 if i % 2 else -1) * rng.uniform(1.02, 3, 3)
    # A micron-scale face gap must still yield a separating plane over the
    # entire box, including the corners far from the closest mesh vertex.
    triangles[:2] = [
        [[0.65, 0.47, 1.0004], [0.7, 0.42, 1.4], [0.4, 0.65, 1.6]],
        [[-0.7, -1.0002, 0.6], [-0.4, -1.2, 0.45], [-0.6, -1.5, 0.8]],
    ]
    # A skew triangle edge passes within microns of a box edge. Subtracting
    # rounded witnesses can yield a positive distance but a negative support
    # gap when the resulting normal is projected across the whole box.
    normal = np.linalg.solve(axes.T, np.array([1.0, 1.0, 0.0], dtype=np.float64))
    normal /= np.linalg.norm(normal)
    for i, angle in enumerate(np.geomspace(1e-4, 1.0, 24), start=2):
        point = np.matmul(axes, extents * [1.0, 1.0, 0.2]) + normal * 6e-6
        tangent = np.matmul(axes, [angle, -angle, 1.0]) * 0.005
        tri = np.array([point - tangent, point + tangent, point + normal * 0.007])
        triangles[i] = np.linalg.solve(axes, tri.T).T / extents
    # Contained face, edge crossing two faces, and face slicing four box edges.
    penetrating = np.array(
        [
            [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]],
            [[-2, 0, 0], [2, 0, 0], [2, 0.5, 0]],
            [[-5, -5, 0], [5, -5, 0], [0, 5, 0]],
        ]
    )
    points = np.concatenate([triangles, penetrating]) * extents @ axes.T + center
    n = len(points)
    args = [
        gpu.tensor(np.tile(pose, (n, 1, 1)).astype(np.float32)),
        gpu.tensor(np.array([[1, 0, 0, 0]], np.int32)),
        gpu.tensor(np.r_[offset, local.ravel(), extents][None].astype(np.float32)),
        gpu.tensor(points.astype(np.float32)),
        gpu.tensor(np.array([[0, 1, 2]], np.int32)),
        gpu.zeros((n, 1, 7)),
        gpu.zeros((n, 1, 2), dtype=gpu.int32),
        gpu.zeros((n, 1, 3)),
    ]
    probe_library()["box_mesh"](
        *(v.as_cute() for v in args), cuda.CUstream(gpu.current_stream().cuda_stream)
    )
    result = args[-3].numpy(expected=np.float32)[:, 0]
    status = args[-2].numpy(expected=np.int32)[:, 0]
    normals = args[-1].numpy(expected=np.float32)[:, 0]
    assert np.all(status[: len(triangles), 0] == 1)
    assert np.all(status[len(triangles) :, 0] == 2)
    for i, _ in enumerate(zip(points[: len(triangles)], result, normals)):
        tri = np.take(points, i, axis=0)
        row = np.take(result, i, axis=0)
        normal = np.take(normals, i, axis=0)
        gap, left, right = row[0], row[1:4], row[4:]
        assert gap > 0
        np.testing.assert_allclose(np.linalg.norm(normal), 1, atol=2e-6)
        np.testing.assert_allclose(left - right, normal * gap, atol=1e-7)
        assert np.all(
            np.abs(np.linalg.solve(axes, np.asarray(left - center, dtype=np.float64)))
            <= extents + 1e-7
        )
        bary = np.linalg.lstsq(
            np.vstack([tri.T, np.ones(3)]), np.r_[right, 1], rcond=None
        )[0]
        assert min(bary) >= -1e-5
        np.testing.assert_allclose(bary @ tri, right, atol=1e-7)
        # A supporting plane on each object certifies global minimality.
        lower = center @ normal - extents @ abs(axes.T @ normal) - max(tri @ normal)
        assert abs(lower - gap) <= 8e-7


def scene_model(*, mixed: bool = False):
    bodies = [box(center=(0.2 * i, 0, 0.3)) for i in range(3)]
    for i, body in enumerate(bodies):
        body.collision_faces = np.empty(0, np.int32)
        shape = (
            Primitive.sphere(0.03)
            if i == 0
            else Primitive.capsule(
                0.025,
                0.06,
                translation=[0.01, 0.02, -0.01],
                rotation=np.take(
                    _rotvec(Rotation, [0.4, 0.8, -0.2]).as_matrix(), 0, axis=0
                ),
            )
        )
        body.primitives = (shape,)
    if mixed:
        bodies[1].collision_faces = np.array([0], np.int32)
    joints = [
        JointModel(
            i,
            i + 1,
            "revolute",
            parent_position=[0.1, 0, 0],
            child_position=[-0.1, 0, 0],
        )
        for i in range(2)
    ]
    model = SceneCfg(obstacles=tuple(bodies), joints=tuple(joints)).to_model()
    model.planes = np.array([[0, 0, 1, 0], [0, 1, 0, -0.2]], np.float32)
    model.contact.self_contact = False
    model.contact.capacity = 256
    return model


def test_affine_primitive():
    model = scene_model()
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            sweeps=5,
            solver=SolverSettings(
                affine_bodies=True,
                inner=10,
                residual_forwarding=True,
                joint_dat=True,
                linesearch=True,
                dat_max_passes=8,
            ),
        ),
    )
    run = sim.capture_run(record=120)
    run.launch(120)
    status = run.result()
    assert status["completed"] == 120 and status["error"] == 0, status
    poses = run.records[0].poses.numpy(expected=np.float32)
    minimum = float("inf")
    for frame in poses:
        for body, q in zip(model.bodies, frame):
            A = q[3:].astype(np.float64).reshape(3, 3).T
            for shape in body.primitives:
                for plane in np.asarray(model.planes, dtype=np.float64):
                    normal = plane[:3]
                    # Independent exact affine support; no quaternion conversion.
                    point = q[:3] + A @ shape.support(-A.T @ normal)
                    minimum = min(minimum, float(normal @ point - plane[3]))
    assert minimum >= -8e-7, minimum


def quat(theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    angle = np.linalg.norm(theta)
    return np.r_[
        np.cos(angle * 0.5), theta * (np.sin(angle * 0.5) / angle if angle else 0.5)
    ]


def test_curve():
    sim = make_scene(planes=True)
    p = sim.execution.solvers[0]
    owner = _body(p)
    rigid = owner.data
    for stage in p.complete.prediction:
        stage()
    owner.states[BodyPhase.BEGIN.value]()
    rigid.anchor.copy_(rigid.committed)
    for stage in owner.anchor_calls:
        stage()
    w = sim.worlds[0]
    acceptance = p.dat
    detection = acceptance
    kernel = detection.initializers[-1]
    table = p.plane_table
    rng = np.random.default_rng(87)
    points = np.asarray(w.model.bodies[0].points, dtype=np.float64)
    origin = np.asarray(w.model.bodies[0].translation, dtype=np.float64)
    max_escape = 0.0
    max_pad_error = 0.0
    min_alpha = 1.0
    for _ in range(48):
        theta = rng.normal(size=3)
        theta *= rng.uniform(0.01, np.pi) / np.linalg.norm(theta)
        delta = rng.normal(size=3) * 0.03
        trial = rigid.committed.numpy()
        trial[0, 0, :3] = origin + delta
        trial[0, 0, 3:] = quat(theta)
        rigid.trial.copy_(np.asarray(trial))
        owner.states[BodyPhase.MOTION.value]()
        for stage in owner.curve_calls:
            stage()
        curve = rigid.curve[
            0, w.model.soft_vertex_count : w.model.soft_vertex_count + 8
        ].numpy(expected=np.float32)
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        offset = np.min(
            np.asarray(np.matmul(points + origin, n), dtype=np.float64)
        ) - rng.uniform(0.0, 0.01)
        table[0, 0, :3] = np.asarray(n.astype(np.float32))
        table[0, 0, 7] = offset
        acceptance.iteration.Caps.fill_(1)
        acceptance.iteration.Next.fill_(1)
        kernel()
        alpha = float(acceptance.iteration.Caps[0, w.n])
        min_alpha = min(min_alpha, alpha)
        end = np.matmul(points, rotation(quat(theta)).T) + origin + delta
        for t in np.linspace(0, 1, 201):
            x = np.matmul(points, rotation(quat(t * theta)).T) + origin + t * delta
            chord = (1 - t) * (points + origin) + t * end
            max_pad_error = max(
                max_pad_error,
                float(np.max(np.linalg.norm(x - chord, axis=1) - curve[:, 3] / 8)),
            )
            assert np.all(
                np.linalg.norm(x - (points + origin), axis=1) <= curve[:, 4] + 2e-7
            )
            s = t * alpha
            accepted = (
                np.asarray(
                    np.matmul(points, rotation(quat(s * theta)).T), dtype=np.float64
                )
                + origin
                + s * delta
            )
            max_escape = max(
                max_escape,
                float(
                    np.max(
                        offset - np.asarray(np.matmul(accepted, n), dtype=np.float64)
                    )
                ),
            )
        assert max_escape < 2e-7, max_escape
        assert max_pad_error < 2e-7, max_pad_error


def model(scale: int = 1):
    body = box()
    body.points *= scale
    scene = cloth(3, height=2, ground=False)
    scene.data.particle_flags[:] = 0
    return _compile.attach_bodies(scene, [body])


def test_rigid_geometry_cache():
    options = SolverSettings(inner=5)
    sim = Simulation(
        model(), num_envs=3, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
    )
    bodies = [_body(solver).data for solver in sim.execution.solvers]
    assert sum(map(len, sim.rigid_geometry_cache.values())) == 1
    assert bodies[0].points is bodies[1].points
    assert bodies[0].ranges is bodies[1].ranges
    assert bodies[0].points is bodies[2].points
    assert bodies[0].ranges is bodies[2].ranges
    assert bodies[0].committed is not bodies[1].committed
    shared = bodies[0].points
    sim.solver_options = SolverSettings(inner=6)
    assert _body(sim.execution.solvers[0]).data.points is shared
    sim.solver_options = options
    assert _body(sim.execution.solvers[0]).data.points is shared
    for _ in range(3):
        sim.step()
    poses = [world.body_pose.numpy() for world in sim.worlds]
    positions = [world.position_data.numpy() for world in sim.worlds]
    velocities = [world.velocity.numpy() for world in sim.worlds]
    for index in range(3):
        independent = Simulation(
            model(), cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
        )
        for _ in range(3):
            independent.step()
        np.testing.assert_array_equal(
            poses[index], independent.worlds[0].body_pose.numpy()
        )
        np.testing.assert_array_equal(
            positions[index], independent.worlds[0].position_data.numpy()
        )
        np.testing.assert_array_equal(
            velocities[index], independent.worlds[0].velocity.numpy()
        )
    sim.reset()
    bodies = [_body(solver).data for solver in sim.execution.solvers]
    assert bodies[0].points is bodies[1].points
    assert bodies[0].points is bodies[2].points

    changed = Simulation(
        model(), num_envs=2, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
    )
    changed.worlds[1].model.bodies[0].points[0, 0] += 0.001
    # Switch the body layout to exercise geometry caching across a real rebind.
    changed.solver_options = SolverSettings(affine_bodies=True)
    bodies = [_body(solver).data for solver in changed.execution.solvers]
    assert bodies[0].points is not bodies[1].points
    np.testing.assert_array_equal(
        bodies[1].points.numpy()[:, :, 0], changed.worlds[1].model.bodies[0].points
    )


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("plane", [False, True])
def test_contact_witness_and_tangential_work(affine: bool, plane: bool):
    """Recover both ends of a sliding contact independently from the poses."""
    bodies = [box(center=(0, 0, 0.0202 if plane else 0.5))]
    if not plane:
        bodies.append(box(center=(0.0402, 0, 0.5)))
    for i, body in enumerate(bodies):
        body.primitives = (Primitive.sphere(0.02),)
        body.collision_faces = np.empty(0, np.int32)
        body.quaternion = np.array([0.8, 0.0, 0.0, 0.6], np.float32)
        if not isinstance(body.velocity, np.ndarray):
            raise TypeError("Expected mutable body velocity")
        body.velocity[:] = (
            (0, 0.5, -0.1) if plane else ((0.1, 0.5, 0) if i == 0 else (-0.1, 0, 0))
        )
    model = SceneCfg(
        obstacles=tuple(bodies),
        planes={"floor": PlaneCfg(normal=(0, 0, 1), offset=0)} if plane else {},
    ).to_model()
    model.contact.friction = 0.5
    model.contact.plane_friction = 0.5
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=affine),
    )
    sim = Simulation(model, cfg=cfg)
    world = sim.worlds[0]
    previous = world.body_pose.numpy().astype(np.float64)
    assert sim.capture_run().launch(1).result()["error"] == 0
    current = world.body_pose.numpy().astype(np.float64)
    snap = world.contact_snapshot()
    assert len(snap["lam"]) == 1
    n = snap["normals"][0]
    force = snap["lam"][0]
    fn = force @ n
    assert fn > 0
    assert np.linalg.norm(force - fn * n) <= 0.5 * fn + 1e-6
    data: npt.NDArray[np.float32] | None = None
    if plane:
        if world.plane_history is None:
            raise ValueError("Expected plane history")
        local = world.plane_history.state.numpy(expected=np.float32)[
            0, snap["ids"][0, 0], 4:7
        ][None]
        owners = [0]
    else:
        history = world.contact_history
        if history is None:
            raise ValueError("Expected contact history")
        slot = int(history.rows[0].item())
        data = history.data.numpy(expected=np.float32)[:, slot]
        owners = data[16:18].astype(int) - 1
        local = data[20:26].reshape(2, 3)
        assert sorted(owners) == [0, 1]

    def points(poses: np.ndarray):
        return np.array(
            [
                p[:3] + (p[3:].reshape(3, 3).T if affine else rotation(p[3:])) @ x
                for p, x in zip(poses[owners], local, strict=True)
            ]
        )

    old, new = points(previous), points(current)
    if not plane:
        if data is None:
            raise ValueError("Expected contact witness")
        np.testing.assert_allclose(data[:3], old[0] - old[1], atol=1e-7)
    delta = snap["weights"][0, : len(local)] @ (new - old)
    slip = delta - n * (n @ delta)
    np.testing.assert_allclose(snap["position"][0], new[0], atol=1e-7)
    np.testing.assert_allclose(snap["slip"][0], slip, atol=1e-7)
    assert force @ slip < 0


def _round_pair(distance: float):
    bodies = [box(center=(x, 0, 0.5)) for x in (0, distance)]
    for body, name, shape in zip(
        bodies,
        ("base", "tool"),
        (Primitive.sphere(0.0625), Primitive.capsule(0.0625, 0.125)),
        strict=True,
    ):
        body.name = name
        body.primitives = (shape,)
        body.collision_faces = np.empty(0, np.int32)
    return SceneCfg(obstacles=tuple(bodies)).to_model()


@pytest.mark.parametrize("unit", ["m", "cm"])
def test_affine_round_pair_small_positive_gap(unit: str):
    # The positive support gap is smaller than the distance solver tolerance.
    # The first step must keep the separating normal for DAT.
    model = _round_pair(0.125 + 6e-7).to_length_unit(unit)
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=True),
    )
    sim = Simulation(model, cfg=cfg)
    result = sim.capture_run().launch(1).result()
    assert result["completed"] == 1 and result["error"] == 0


def test_initial_penetration_filters_and_units():
    model = _round_pair(0.1)
    for unit in ("m", "cm"):
        with pytest.raises(ValueError, match=r"Initial .*base.*tool.*25 mm"):
            Simulation(model.to_length_unit(unit), num_envs=2)
    # Exactly touching is admissible, including an interior capsule witness.
    Simulation(_round_pair(0.125))
    joint = JointModel(0, 1, parent_position=(0.1, 0, 0))
    Simulation(_compile.attach_joints(model, [joint]))
    joint.collide_connected = True
    with pytest.raises(ValueError, match="penetration"):
        Simulation(_compile.attach_joints(model, [joint]))
    model.data.excluded_body_pairs = np.array([[1, 0]], np.int32)
    Simulation(model)
    model.data.excluded_body_pairs = None
    model.contact.self_contact = False
    Simulation(model)


def _filtered_g1(cfg: SimulationCfg):
    fixture = (
        Path(__file__).resolve().parents[1]
        / "experiments/contact/fixtures/throughput/g1.npz"
    )
    model = Model.load(fixture)
    model.contact.self_contact = True
    with pytest.raises(ValueError, match="penetration in 4") as caught:
        Simulation(model, cfg=cfg)
    pairs: list[tuple[int, int]] = []
    for side in ("left", "right"):
        for a, b, depth in (
            ("pelvis", side + "_hip_roll_link", "1.869"),
            (side + "_elbow_link", side + "_wrist_pitch_link", "21.96"),
        ):
            assert any(
                a in row and b in row and depth in row
                for row in str(caught.value).split(";")
            )
            pairs.append((model.body_id(a), model.body_id(b)))
    model.data.excluded_body_pairs = np.array(pairs, dtype=np.int32)
    return model


@pytest.mark.parametrize("affine", [False, True])
def test_initial_penetration_g1(affine: bool):
    cfg = SimulationCfg(
        dt=1 / 50 if affine else 1 / 240,
        sweeps=5,
        solver=SolverSettings(inner=10, affine_bodies=affine),
    )
    model = _filtered_g1(cfg)
    sim = Simulation(model, cfg=cfg)
    # The affine drop exercises close capsule pairs after the first impact.
    frames = 100 if affine else 24
    reference = sim.capture_run(joint_io="position", record=frames)
    result = reference.launch(frames).result()
    assert result["error"] == 0 and result["completed"] == frames
    if affine:
        batched = Simulation(model, cfg=cfg, num_envs=2)
        run = batched.capture_run(joint_io="position", record=frames)
        assert run.launch(frames).result()["error"] == 0
        for record in run.records:
            for field in ("poses", "positions"):
                np.testing.assert_array_equal(
                    getattr(record, field).numpy(),
                    getattr(reference.records[0], field).numpy(),
                )
        assert all(_cache(w)[0] > 0 for w in batched.execution_report())


def test_self_contact_reprices_before_reporting_no_blocker():
    """The full and compact final LPs must both survive the frame 397 pivot."""
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        solver=SolverSettings(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            hybrid_dat_coordinates="unit",
            record_dat_stats=True,
        ),
    )
    model = _filtered_g1(cfg)
    reference = None
    for worlds in (1, 8):
        sim = Simulation(model, cfg=cfg, num_envs=worlds, cache_capacity=4096)
        assert sim.execution.solvers[0].linesearch is not None
        run = sim.capture_run(joint_io="position", record=420)
        status = run.launch(420).result()
        assert status["completed"] == 420 and status["error"] == 0, status
        report = sim.dat_report(0)
        if "final_dual" not in report:
            raise KeyError("Expected final dual statistics")
        assert report["final_dual"][0] == 0
        for record in run.records:
            poses = record.poses.numpy(expected=np.float32)
            assert np.isfinite(poses).all()
            if reference is None:
                reference = poses.copy()
            np.testing.assert_array_equal(poses, reference)


def test_g1_self_contact_prior_frames():
    """Validate both analytic witnesses against the preceding committed G1 pose."""
    cfg = SimulationCfg(
        dt=0.02,
        sweeps=5,
        solver=SolverSettings(
            inner=10, affine_bodies=True, joint_dat=True, hybrid_dat_coordinates="unit"
        ),
    )
    sim = Simulation(_filtered_g1(cfg), cfg=cfg, cache_capacity=4096)
    run = sim.capture_run(joint_io="position")
    world = sim.worlds[0]
    history = world.contact_history
    if history is None:
        raise ValueError("Expected contact history")
    seen = 0
    for _ in range(128):
        prev = world.body_pose.numpy().astype(np.float64)
        assert run.launch(1).result()["error"] == 0
        slots = history.rows[: int(history.control[1].item())].numpy(expected=np.int32)
        slots = slots[slots >= 0]
        if not len(slots):
            continue
        rows = history.data.numpy(expected=np.float32)[:, slots].T
        owners = rows[:, 16:18].astype(int) - 1
        assert (owners >= 0).all()
        poses = prev[owners]
        local = rows[:, 20:26].reshape(-1, 2, 3)
        points = poses[:, :, :3] + np.einsum(
            "nbi,nbij->nbj", local, poses[:, :, 3:].reshape(-1, 2, 3, 3)
        )
        np.testing.assert_allclose(
            rows[:, :3], points[:, 0] - points[:, 1], atol=5e-7, rtol=0
        )
        seen += len(rows)
    assert seen > 0


def test_dat_rejection_does_not_add_pcg_error():
    from enjade.core.layout.data import TransitionPhase

    sim = Simulation(scene_model(), cfg=SimulationCfg(sweeps=5))
    solver = sim.execution.solvers[0]
    solver.begin_frame()
    status = solver.integration.status
    diagnostic = solver.assembly.data.diagnostic
    for prior, expected in ((32, 32), (0, 16)):
        status[:, 2].fill_(prior)
        diagnostic[:, 0].fill_(1)
        for call in solver.transitions[TransitionPhase.TRIAL]:
            call()
        assert status[0, 2].item() == expected


@pytest.mark.parametrize("affine", [False, True])
def test_runtime_penetration_only_rejects_affected_world(affine: bool):
    cfg = SimulationCfg(
        dt=1 / 240, sweeps=5, solver=SolverSettings(affine_bodies=affine)
    )
    sim = Simulation(_round_pair(0.25), num_envs=2, cfg=cfg)
    run = sim.capture_run()
    with pytest.raises(ValueError, match="penetration"):
        Simulation(_round_pair(0.1), cfg=cfg)
    # Inject an overlap after initialization, so this exercises the device
    # path and the real assembly guard independently of input validation.
    if affine:
        # Keep both centers fixed. Stretching the sphere along x alone
        # must invalidate the separation inferred from its rest radius.
        sim.worlds[1].body_pose[0, 3].fill_(3.1)
    else:
        sim.worlds[1].body_pose[1, 0].fill_(0.1)
    result = run.launch(1).result()
    if "worlds" not in result:
        raise ValueError("Expected independent world clocks")
    first, second = result["worlds"]
    assert first["completed"] == 1 and first["error"] == 0
    assert second["completed"] == 0 and second["failed_frame"] == 1
    assert second["error"] == 32


@pytest.mark.parametrize("worlds", [1, 2])
def test_affine_proxy_covers_stretched_sphere(worlds: int):
    # A stationary center does not bound the motion of the sphere surface.
    # Its deformed radius is .375, so the capsule at .4 overlaps at t=0.
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=True),
    )
    sim = Simulation(_round_pair(0.4), num_envs=worlds, cfg=cfg)
    run = sim.capture_run()
    sim.worlds[0].body_pose[0, 3].fill_(6.0)
    result = run.launch(1).result()
    if worlds == 1:
        affected = result
    else:
        if "worlds" not in result:
            raise ValueError("Expected independent world clocks")
        affected = result["worlds"][0]
    if "failed_frame" not in affected:
        raise KeyError("Expected per-world failure clock")
    assert affected["error"] == 32 and affected["failed_frame"] == 1
    if worlds == 2:
        if "worlds" not in result:
            raise ValueError("Expected independent world clocks")
        assert result["worlds"][1]["completed"] == 1


@pytest.mark.parametrize("worlds", [2, 8])
@pytest.mark.parametrize("hybrid", [False, True])
def test_affine_joint_round_pair_impact_and_reset(hybrid: bool, worlds: int):
    from enjade.core.fields.spec import Field

    # The linked pair moves toward a separate capsule, then rebounds.
    bodies = [box(center=(x, 0.0, 0.5)) for x in (-0.11, -0.05, 0.05)]
    for i, body in enumerate(bodies):
        body.collision_faces = np.empty(0, np.int32)
        body.primitives = (
            Primitive.capsule(0.02, 0.03) if i == 2 else Primitive.sphere(0.02),
        )
        if not isinstance(body.velocity, np.ndarray):
            raise TypeError("Expected mutable body velocity")
        body.velocity[0] = -1.5 if i == 2 else 1.5
    joint = JointModel(
        0, 1, parent_position=(0.03, 0.0, 0.0), child_position=(-0.03, 0.0, 0.0)
    )
    model = SceneCfg(obstacles=tuple(bodies), joints=(joint,)).to_model()
    model.contact.capacity = 256
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            hybrid_dat_coordinates="unit" if hybrid else None,
        ),
    )
    sim = Simulation(model, num_envs=worlds, cfg=cfg)
    assert sim.execution.solvers[0].dat.schedule.flat_pairs == (worlds == 8)
    run = sim.capture_run(record=16)
    seen: list[bool] = []
    for frame in range(16):
        if frame == 8:
            run.reset([0])
        assert run.launch(1).result()["error"] == 0
        # The packed joint header is independent of the integration
        # counter and must also be refreshed on an empty queue.
        for solver in sim.execution.solvers[:2]:
            packed = solver.dat.candidates.I[
                0, Field.candidate_count : Field.candidate_count + 1
            ]
            assert packed.numpy()[0] == solver.integration.status.numpy()[0, 0]
        snap = sim.worlds[1].contact_snapshot(forces_only=True)
        seen.append(bool(np.any(snap["lam"])))
    assert not seen[0] and any(seen)
    q = run.records[1].poses.numpy().astype(np.float64)
    np.testing.assert_array_equal(run.records[0].poses[:9].numpy(), q[:9])
    # Check the full deformed shapes along the impact axis in double precision.
    A = q[:, :, 3:].reshape(len(q), 3, 3, 3).swapaxes(-1, -2)
    radius = 0.02 * np.linalg.norm(A[:, :, 0], axis=-1)
    gap = (
        q[:, 2, 0]
        - q[:, 1, 0]
        - radius[:, 1]
        - radius[:, 2]
        - 0.03 * abs(A[:, 2, 0, 2])
    )
    assert gap.min() >= -8e-7
    error = q[:, 0, :3] - q[:, 1, :3] + 0.03 * (A[:, 0, :, 0] + A[:, 1, :, 0])
    assert np.abs(error).max() <= 1e-4 / np.sqrt(3) + 8e-7


@pytest.mark.parametrize("worlds", [2, 8])
@pytest.mark.parametrize("hz, frames", [(50, 128), (240, 100)])
@pytest.mark.parametrize("linesearch", [False, True])
def test_joint_dat_g1_self_contact(
    hz: int, frames: int, worlds: int, linesearch: bool, monkeypatch: pytest.MonkeyPatch
):
    from enjade.backend import runtime as gpu
    from enjade.solver.hybrid_dat import dat_rows

    settings = SolverSettings(
        affine_bodies=True,
        joint_dat=True,
        inner=10,
        linesearch=linesearch,
        hybrid_dat_coordinates="unit",
        record_dat_stats=True,
    )
    cfg = SimulationCfg(dt=1 / hz, sweeps=5, solver=settings)
    model = _filtered_g1(cfg)
    # The single world uses the full-width propagation kernel. Keep the
    # original subset-first LP as an independent reference as well.
    admission = dat_rows.bind_admission

    bound = False

    def reference(
        owners: gpu.Tensor,
        values: gpu.Tensor,
        rhs: gpu.Tensor,
        live: gpu.Tensor,
        source: gpu.Tensor,
        unit: gpu.Tensor,
        status: gpu.Tensor,
        tolerance: float,
        *,
        budget: MeshBudget | None = None,
        bank: gpu.Tensor | None = None,
        ordered_rigid: bool,
    ) -> tuple[AdmissionGraph, Solve]:
        nonlocal bound
        bound = ordered_rigid
        return admission(
            owners,
            values,
            rhs,
            live,
            source,
            unit,
            status,
            tolerance,
            budget=budget,
            bank=bank,
        )

    with monkeypatch.context() as patch:
        patch.setattr(dat_rows, "bind_admission", reference)
        single = Simulation(model, cfg=cfg, cache_capacity=4096)
        ref = single.capture_run(joint_io="position", record=frames)
    assert bound
    batch = Simulation(model, cfg=cfg, num_envs=worlds, cache_capacity=4096)
    assert (batch.execution.solvers[0].linesearch is not None) == linesearch
    assert batch.execution.solvers[0].dat.schedule.flat_pairs == (worlds == 8)
    run = batch.capture_run(joint_io="position", record=frames)
    for replay in (ref, run):
        result = replay.launch(frames).result()
        assert result["completed"] == frames and result["error"] == 0, result
    for record in run.records:
        np.testing.assert_array_equal(
            record.poses.numpy(), ref.records[0].poses.numpy()
        )
        np.testing.assert_array_equal(
            record.positions.numpy(), ref.records[0].positions.numpy()
        )
    assert all(_cache(w)[0] > 0 for w in batch.execution_report())
    report = batch.dat_report(0)
    if (
        "final_dual" not in report
        or "primitive_pair_rows" not in report
        or "final_motion" not in report
        or "final_columns" not in report
        or "joint_columns" not in report
    ):
        raise KeyError("Expected DAT report fields")
    assert report["final_dual"][0] == 0
    assert report["primitive_pair_rows"] and report["final_motion"] == "body_fraction"
    assert report["final_columns"] == report["joint_columns"] == len(model.bodies)
    q = ref.records[0].poses.numpy().astype(np.float64)
    A = q[:, :, 3:].reshape(len(q), -1, 3, 3).swapaxes(-1, -2)
    assert np.max(abs(np.linalg.det(A) - 1.0)) < 0.01
    for joint in model.joints:
        p, c = joint.parent, joint.child
        left = q[:, p, :3] + A[:, p] @ joint.parent_position
        right = q[:, c, :3] + A[:, c] @ joint.child_position
        assert np.max(abs(left - right)) <= 1e-4 / np.sqrt(3) + 8e-7


def test_compact_affine_transitions_match_split(monkeypatch: pytest.MonkeyPatch):
    from enjade.core.layout.data import TransitionPhase
    from enjade.execution import dual_state_step

    cfg = SimulationCfg(
        dt=1 / 50,
        sweeps=5,
        solver=SolverSettings(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            hybrid_dat_coordinates="unit",
        ),
    )
    model = _filtered_g1(cfg)
    results: list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = []
    for enabled in (True, False):
        if not enabled:

            def disable_compact(
                model: dual_state_step.SearchGeometry, threads: int
            ) -> bool:
                return False

            monkeypatch.setattr(dual_state_step, "compact_affine", disable_compact)
        sim = Simulation(model, cfg=cfg, cache_capacity=4096)
        solver = sim.execution.solvers[0]
        assert solver.fused_anchor is enabled
        for phase in (
            TransitionPhase.TRIAL,
            TransitionPhase.ANCHOR_BIND,
            TransitionPhase.ANCHOR_ACCEPT,
        ):
            assert len(solver.transitions[phase]) == (1 if enabled else 2)
        run = sim.capture_run(record=100)
        assert run.launch(100).result()["error"] == 0
        results.append(
            (
                run.records[0].poses.numpy(expected=np.float32).copy(),
                run.records[0].positions.numpy(expected=np.float32).copy(),
            )
        )
    for fused, split in zip(*results, strict=True):
        np.testing.assert_array_equal(fused, split)


@pytest.mark.parametrize("passes", [7, 8])
def test_plain_joint_dat_schedule_matches_split(
    monkeypatch: pytest.MonkeyPatch, passes: int
):
    """Plain Jacobi shares the resident scheduler only for paired passes."""
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep

    cfg = SimulationCfg(
        dt=1 / 50,
        sweeps=5,
        solver=SolverSettings(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            dat_max_passes=passes,
            hybrid_dat_coordinates=None,
        ),
    )
    model = _filtered_g1(cfg)
    calls: list[int] = []
    resident = JointBlockStep.bind_resident

    def observe(step: JointBlockStep, jobs: int):
        calls.append(step.rounds)
        resident(step, jobs)

    def replay():
        sim = Simulation(model, cfg=cfg, num_envs=2, cache_capacity=4096)
        run = sim.capture_run(record=32)
        status = run.launch(32).result()
        assert status["completed"] == 32 and status["error"] == 0, status
        return [
            (r.positions.numpy().copy(), r.poses.numpy().copy()) for r in run.records
        ]

    monkeypatch.setattr(JointBlockStep, "bind_resident", observe)
    result = replay()
    assert calls == ([passes, passes] if passes % 2 == 0 else [])

    def split(step: JointBlockStep, jobs: int) -> None:
        step.initialize_propagation(step.rounds)

    monkeypatch.setattr(JointBlockStep, "bind_resident", split)
    for observed, expected in zip(result, replay(), strict=True):
        for actual, reference in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("planes_only", [True, False])
def test_rigid_schedule_separates_sweeps_from_search(planes_only: bool):
    from enjade.core.budget import RigidSchedule

    plan = RigidSchedule.select(
        eligible=True,
        dynamic=not planes_only,
        faces=4,
        capacity=6,
        proxy_tree=not planes_only,
        predict=False,
    )
    assert plan.flat_pairs == (not planes_only)
    assert plan.parallel and plan.inline(4, False)
    assert not plan.inline(5, False) and not plan.inline(4, True)


class _RigidScheduleChanges(TypedDict, total=False):
    eligible: bool
    dynamic: bool
    faces: int
    capacity: int
    proxy_tree: bool
    predict: bool


class _RigidScheduleInputs(TypedDict):
    eligible: bool
    dynamic: bool
    faces: int
    capacity: int
    proxy_tree: bool
    predict: bool


@pytest.mark.parametrize(
    "change",
    [
        {"eligible": False},
        {"capacity": 779},
        {"proxy_tree": False},
        {"predict": True},
        {"faces": 41, "capacity": 820},
    ],
)
def test_rigid_schedule_falls_back_as_a_unit(change: _RigidScheduleChanges):
    from enjade.core.budget import RigidSchedule

    inputs: _RigidScheduleInputs = {
        "eligible": True,
        "dynamic": True,
        "faces": 40,
        "capacity": 780,
        "proxy_tree": True,
        "predict": False,
    }
    assert RigidSchedule.select(**inputs).flat_pairs
    modified = inputs.copy()
    modified.update(change)
    plan = RigidSchedule.select(**modified)
    assert not plan.flat_pairs and not plan.parallel and not plan.inline(4, False)


def test_plane_joint_schedule_matches_single_world():
    bodies = [box(center=(x, 0.0, 0.2)) for x in (0.0, 0.06)]
    for body in bodies:
        body.collision_faces = np.empty(0, np.int32)
        body.primitives = (Primitive.sphere(0.02),)
    joint = JointModel(
        0, 1, parent_position=(0.03, 0.0, 0.0), child_position=(-0.03, 0.0, 0.0)
    )
    model = SceneCfg(obstacles=tuple(bodies), joints=(joint,)).to_model()
    model.contact.self_contact = False
    cfg = SimulationCfg(
        dt=1 / 120,
        sweeps=5,
        solver=SolverSettings(
            inner=10, affine_bodies=True, joint_dat=True, hybrid_dat_coordinates="unit"
        ),
    )
    ref = Simulation(model, cfg=cfg)
    batch = Simulation(model, num_envs=8, cfg=cfg)
    assert not ref.execution.solvers[0].dat.schedule.parallel
    for solver in batch.execution.solvers:
        assert solver.dat.schedule.parallel and not solver.dat.schedule.flat_pairs
    a, b = (sim.capture_run(record=40) for sim in (ref, batch))
    for run in (a, b):
        assert run.launch(40).result()["error"] == 0
    for record in b.records:
        np.testing.assert_array_equal(record.poses.numpy(), a.records[0].poses.numpy())


def test_rigid_budget_preserves_plane_early_exit():
    from enjade.core.budget import MeshBudget

    fixed = SolverSettings(affine_bodies=True, joint_dat=True)
    adaptive = SolverSettings(affine_bodies=True, joint_dat=True, inner_rtol=1e-4)
    assert not MeshBudget(128, 1536, 7).batch_rigid(fixed, dynamic=False)
    budget = MeshBudget(128, 1536, 8)
    assert budget.batch_rigid(fixed, dynamic=False)
    assert not budget.batch_rigid(adaptive, dynamic=False)
    assert budget.batch_rigid(adaptive, dynamic=True)


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize(
    "left,right",
    list(
        combinations_with_replacement(
            ("sphere", "capsule", "box", "cylinder", "convex", "mesh"), 2
        )
    ),
)
def test_dat_shape_pairs(left: str, right: str, affine: bool):
    from solver_helpers import dat_pair

    bodies = dat_pair(left, right)
    if not all(isinstance(body.velocity, np.ndarray) for body in bodies):
        raise TypeError("Expected mutable body velocities")
    for body, velocity in zip(bodies, (0.15, -0.15), strict=True):
        if not isinstance(body.velocity, np.ndarray):
            raise TypeError("Expected mutable body velocity")
        body.velocity[0] = velocity
    cfg = SimulationCfg(
        dt=0.002,
        gravity=(0.0, 0.0, 0.0),
        sweeps=5,
        solver=SolverSettings(
            affine_bodies=affine,
            joint_dat=affine,
            hybrid_dat_coordinates="unit" if affine else None,
        ),
    )
    sim = Simulation(SceneCfg(obstacles=tuple(bodies)).to_model(), cfg=cfg)
    status = sim.capture_run().launch(2).result()
    assert status["error"] == 0 and status["completed"] == 2
    assert sim.world.contact_snapshot()["ids"].size
    x = sim.world.body_pose.numpy()[:, 0]
    assert x[1] - x[0] > 0.04
    # Both trajectories must be clipped relative to their unconstrained .6 mm travel.
    assert x[0] < 0.0006 and x[1] > 0.0402 - 0.0006


@pytest.mark.parametrize(
    "left,right", [("box", "box"), ("box", "cylinder"), ("convex", "convex")]
)
def test_affine_face_gap_after_impact(left: str, right: str):
    """After impact the two faces tilt slightly and their gap falls to microns."""
    from solver_helpers import dat_pair

    bodies = dat_pair(left, right)
    if not all(isinstance(body.velocity, np.ndarray) for body in bodies):
        raise TypeError("Expected mutable body velocities")
    for body, velocity in zip(bodies, (0.15, -0.15), strict=True):
        if not isinstance(body.velocity, np.ndarray):
            raise TypeError("Expected mutable body velocity")
        body.velocity[0] = velocity
    cfg = SimulationCfg(
        dt=0.002,
        gravity=(0.0, 0.0, 0.0),
        sweeps=5,
        solver=SolverSettings(affine_bodies=True, joint_dat=False),
    )
    sim = Simulation(SceneCfg(obstacles=tuple(bodies)).to_model(), cfg=cfg)
    sim.enable_graph()
    for _ in range(12):
        sim.step()
    assert np.isfinite(sim.world.body_pose.numpy(expected=np.float32)).all()


def _support(
    body: BodyModel, frame: npt.NDArray[np.float64], direction: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    (shape,) = body.collision_shapes
    local_direction = np.matmul(frame.T, np.asarray(direction, dtype=np.float64))
    if isinstance(shape, Primitive):
        point = shape.support(local_direction)
    else:
        point = shape.vertices[shape.support(local_direction)]
    return np.matmul(frame, point)


def _canonical(w: World[Tensor], points: np.ndarray, queries: np.ndarray, count: int):
    """Embed each synthetic simplex into the actual packed surface table."""
    from enjade.core.fields.spec import Field

    data = w.integers.numpy(expected=np.int32).ravel()
    start = data[Field.contact_features]
    edge, face, _ = data[start : start + 3]
    key = 0
    if count:
        tri = data[Field.surface_tri_indices]
        line = data[Field.surface_edge_indices]
        key, indices = (
            (data[tri], data[tri : tri + 1]),
            (edge, np.sort(data[line + 2 : line + 4])),
            (face, data[tri : tri + 3]),
        )[count - 1]
        packed = np.zeros((len(points), edge, 3), np.float32)
        packed[:, indices] = points[:, :count]
        points = packed
    return points, np.column_stack((queries, np.full(len(points), key, np.int32)))


@pytest.mark.parametrize("a,b", DISTANCE_PAIRS)
@pytest.mark.parametrize("affine", [False, True])
@settings(max_examples=10, deadline=None, derandomize=True)
@example(angle=0.0, shear=0.0, gap=2e-6)
@example(angle=0.51, shear=0.18, gap=2e-6)
@example(angle=-0.734375, shear=0.25, gap=1e-5)
@given(
    angle=st.floats(-np.pi, np.pi),
    shear=st.floats(-0.25, 0.25),
    gap=st.floats(2e-6, 0.02),
)
def test_support_pair(
    a: str, b: str, affine: bool, angle: float, shear: float, gap: float
):
    """Opposing supports give an exact distance without using the GPU distance algorithm."""
    from solver_helpers import dat_pair

    count = SIMPLEX.index(b) + 1 if b in SIMPLEX else 0
    bodies = dat_pair(a, "mesh" if count else b)
    w = Simulation(
        SceneCfg(obstacles=tuple(bodies)).to_model(),
        cfg=SimulationCfg(solver=SolverSettings(affine_bodies=affine)),
    ).world
    n = 96
    rng = np.random.default_rng(325)
    pose = np.zeros((n + 2, 2, 12 if affine else 7), np.float32)
    pose[:, :, 3:] = np.eye(3).ravel() if affine else [1, 0, 0, 0]
    points = np.zeros((n + 2, 3, 3), np.float32)
    ids = np.tile([0, 1, -1, -1, -1], (n + 2, 1)).astype(np.int32)
    if count:
        ids[:, 1] = -1
        ids[:, 2 : 2 + count] = np.arange(count)
    gaps = np.geomspace(gap, 0.03, n)
    normals = (
        Rotation.from_euler("y", angle) * Rotation.random(n, random_state=rng)
    ).as_matrix()
    expected = np.empty((n, 2, 3))
    for i, _ in enumerate(normals):
        axes = np.take(normals, i, axis=0)
        normal, t, u = (np.take(axes, j, axis=0) for j in range(3))
        left: npt.NDArray[np.float64] | None = None
        right: npt.NDArray[np.float64] | None = None
        for side in range(1 if count else 2):
            rot = Rotation.random(random_state=rng) if side else Rotation.identity()
            frame = rot.as_matrix()
            if affine:
                frame[:, 1] += shear * frame[:, 0]
                pose[i, side, 3:] = frame.T.ravel()
            else:
                pose[i, side, 3:] = np.roll(rot.as_quat(), 1)
            if side == 0:
                left = _support(bodies[0], frame, normal)
                right = np.asarray(left + gaps[i] * normal, dtype=np.float64)
                expected[i] = left, right
            else:
                if right is None:
                    raise ValueError("Expected first support")
                pose[i, 1, :3] = right - _support(bodies[1], frame, -normal)
        if left is None or right is None:
            raise ValueError("Expected opposing supports")
        if count:
            offsets = ([0 * t], [t, -t], [t, u, -t - u])[count - 1]
            # Keep the supporting plane fixed, varying the dimension of its
            # intersection with the simplex (vertex, edge or full carrier).
            if i % count == 1:
                offsets = [0 * t, t + normal, u + normal][:count]
            elif i % count == 2:
                offsets = [t, -t, u + normal]
            points[i, :count] = right + 0.01 * np.array(offsets)
        elif i % 2:
            ids[i, :2] = [1, 0]
            expected[i] = right, left
            normals[i, 0] *= -1
    # Interior and a crossing within a few ulps of the supporting plane.
    if count:
        z = np.float32(_support(bodies[0], np.eye(3), np.array([0, 0, 1]))[2])
        points[-1, :, 2] = z + np.spacing(z) * np.array([-2, 6, 6])
        if count > 1:
            points[-1, :, 0] = (
                [-0.01, 0.01, 0] if a in ("box", "convex", "cylinder") else [0, 0.01, 0]
            )
            points[-1, 2, 1] = 0.01
    else:
        # Place the tilted support slightly inside the opposite side.
        # Centering the feature too early would discard the tilt.
        tilt = Rotation.from_euler("y", 6 * np.finfo(np.float32).eps)
        matrix = tilt.as_matrix()
        pose[-1, 1, 3:] = matrix.T.ravel() if affine else np.roll(tilt.as_quat(), 1)
        support = _support(bodies[1], matrix, np.array([-1.0, 0, 0]))
        pose[-1, 1, :3] = [
            0.02 - support[0] - np.spacing(np.float32(0.04)),
            0,
            -support[2],
        ]
    for pts, query in ((points, ids), _canonical(w, points, ids, count)):
        result, status, direction = shape_distance(w, pose, pts, query, reductions=True)
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(status[:n, 0], 1)
        np.testing.assert_array_equal(status[n:, 0], 2)
        np.testing.assert_array_equal(result[n:, 0], 0)
        tol = 8e-7 if affine else 1e-7
        np.testing.assert_allclose(result[:n, 0], gaps, atol=tol)
        np.testing.assert_allclose(np.linalg.norm(direction[:n], axis=1), 1, atol=1e-5)
        # Witnesses may slide on a flat support but must stay on its plane.
        witnesses = result[:n, 1:].reshape(n, 2, 3)
        for side in range(1 if count else 2):
            # The query order can differ from body order.
            sample = witnesses[np.arange(n), (ids[:n, 0] != side).astype(int)]
            q = pose[:n, side].astype(np.float64)
            frames = (
                q[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
                if affine
                else _from_quat(Rotation, np.roll(q[:, 3:], -1, axis=1)).as_matrix()
            )
            local = np.linalg.solve(frames, (sample - q[:, :3])[..., None])[..., 0]
            assert_surface(bodies[side].collision_shapes[0], local)
        residual = np.einsum("nij,nj->ni", witnesses - expected, normals[:, 0])
        np.testing.assert_allclose(residual, 0, atol=tol)
        span = witnesses[:, 0] - witnesses[:, 1]
        np.testing.assert_allclose(
            np.linalg.norm(span, axis=1), result[:n, 0], atol=2e-8
        )
        # A certified dual direction may differ from the normalized primal
        # span, but it must reproduce the gap within the solve tolerance.
        projected = np.einsum("ij,ij->i", span, direction[:n])
        np.testing.assert_allclose(projected, gaps, atol=tol)
        if not affine:
            np.testing.assert_allclose(
                span,
                direction[:n] * result[:n, :1],
                atol=2e-8 if "cylinder" in (a, b) else 2e-7,
            )
        if not affine and "cylinder" in (a, b):
            np.testing.assert_allclose(
                result[:n, 1:].reshape(n, 2, 3), expected, atol=2e-6
            )
            np.testing.assert_allclose(direction[:n], -normals[:, 0], atol=4e-3)


def test_cylinder_axial_features():
    from solver_helpers import dat_pair

    w = Simulation(
        SceneCfg(obstacles=tuple(dat_pair("cylinder", "cylinder"))).to_model(),
        cfg=SimulationCfg(solver=SolverSettings(affine_bodies=False)),
    ).world
    # Parallel sides, caps, rims, containment, then perpendicular axes
    # with interior/interior, cap/side and intersecting closest features.
    offsets = [
        [0.05, 0, 0.01],
        [0.01, 0, 0.05],
        [0.043, 0, 0.044],
        [0, 0, 0],
        [0, 0.05, 0],
        [0.05, 0, 0],
        [0.01, 0.01, 0],
    ]
    n = len(offsets)
    pose = np.zeros((n, 2, 7), np.float32)
    pose[:, :, 3] = 1
    pose[:, 1, :3] = offsets
    pose[4:, 1, 3:] = np.array([1, 0, 1, 0]) / np.sqrt(2)
    ids = np.tile([0, 1, -1, -1, -1], (n, 1)).astype(np.int32)
    result, status, normal = shape_distance(
        w, pose, np.zeros((n, 3, 3), np.float32), ids
    )
    np.testing.assert_array_equal(status[:, 0], [1, 1, 1, 2, 1, 1, 2])
    np.testing.assert_allclose(
        result[:, 0], [0.01, 0.01, 0.005, 0, 0.01, 0.01, 0], atol=1e-8
    )
    np.testing.assert_allclose(
        result[:, 1:4] - result[:, 4:], normal * result[:, :1], atol=1e-8
    )


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("target", ["capsule", "box", "convex", "cylinder", "edge"])
@settings(max_examples=10, deadline=None)
@example(seed=123)
@example(seed=614)
@given(seed=st.integers(0, 2**32 - 1))
def test_cylinder_centered_contact(target: str, affine: bool, seed: int):
    """Rigid changes of frame and endpoint order preserve a symmetric line contact."""
    from solver_helpers import dat_pair

    edge = target == "edge"
    bodies = dat_pair("cylinder", "mesh" if edge else target)
    w = Simulation(
        SceneCfg(obstacles=tuple(bodies)).to_model(),
        cfg=SimulationCfg(solver=SolverSettings(affine_bodies=affine)),
    ).world
    n = 128
    rng = np.random.default_rng(seed)
    rotation = Rotation.random(n, random_state=rng)
    frame = (
        rotation.as_matrix().transpose(0, 2, 1).reshape(n, 9)
        if affine
        else np.roll(rotation.as_quat(), 1, axis=1)
    )
    pose = np.zeros((n, 2, 3 + frame.shape[1]), np.float32)
    pose[:, :, 3:] = frame[:, None]
    if target in ("cylinder", "capsule"):
        spin = rotation * Rotation.from_euler("z", np.linspace(0.0, np.pi, n)[:, None])
        pose[:, 1, 3:] = (
            spin.as_matrix().transpose(0, 2, 1).reshape(n, 9)
            if affine
            else np.roll(spin.as_quat(), 1, axis=1)
        )
    pose[:, 0, :3] = rng.uniform(-0.05, 0.05, (n, 3))
    origin = pose[:, 0, :3].astype(np.float64)
    points = np.zeros((n, 3, 3), np.float32)
    ids = np.tile([0, 1, -1, -1, -1], (n, 1)).astype(np.int32)
    if edge:
        ids[:, 1:] = [-1, 0, 1, -1]
        points[:, 0] = origin + _apply(rotation, [-0.01, 0, 0.03])
        points[:, 1] = origin + _apply(rotation, [0.01, 0, 0.03])
        direction = [0, 0, 1]
    else:
        pose[:, 1, :3] = origin + _apply(rotation, [0.05, 0, 0])
        direction = [1, 0, 0]
    normal = _apply(rotation, direction)
    for reverse in (False, True):
        if reverse:
            i = 2 if edge else 0
            ids[:, [i, i + 1]] = ids[:, [i + 1, i]]
        result, status, _ = shape_distance(w, pose, points, ids)
        np.testing.assert_array_equal(status[:, 0], 1)
        np.testing.assert_allclose(result[:, 0], 0.01, atol=3e-8)
        a, b = (0.03, 0.02) if reverse and not edge else (0.02, 0.03)
        np.testing.assert_allclose(result[:, 1:4], origin + a * normal, atol=5e-7)
        np.testing.assert_allclose(result[:, 4:], origin + b * normal, atol=5e-7)


def test_affine_cylinder_capsule_cap():
    from solver_helpers import dat_pair

    w = Simulation(
        SceneCfg(obstacles=tuple(dat_pair("cylinder", "capsule"))).to_model(),
        cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)),
    ).world
    pose = np.zeros((2, 2, 12), np.float32)
    pose[:, :, 3:] = np.eye(3).ravel()
    pose[:, 1, 2] = 0.06
    ids = np.array([[0, 1, -1, -1, -1], [1, 0, -1, -1, -1]], np.int32)
    result, status, _ = shape_distance(w, pose, np.zeros((2, 3, 3), np.float32), ids)
    np.testing.assert_array_equal(status[:, 0], 1)
    np.testing.assert_allclose(result[:, 0], 0.01, atol=1e-7)
