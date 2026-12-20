import numpy as np
from scipy.spatial.transform import Rotation
from solver_helpers import box, make_scene

from enjade.model.body_model import rotation
from enjade.model.data import BodyPhase
from enjade.model.joints import JointModel
from enjade.model.primitive import Primitive
from enjade.model.scene import Model, cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def scene_model():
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
                rotation=Rotation.from_rotvec([0.4, 0.8, -0.2]).as_matrix(),
            )
        )
        body.primitives = (shape,)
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
    model = Model.mesh([], bodies=bodies).with_joints(joints)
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
    poses = run.records[0].poses.numpy()
    minimum = float("inf")
    for frame in poses:
        for body, q in zip(model.bodies, frame):
            A = q[3:].astype(float).reshape(3, 3).T
            for shape in body.primitives:
                for plane in model.planes:
                    normal = plane[:3].astype(float)
                    # Independent exact affine support; no quaternion conversion.
                    point = q[:3] + A @ shape.support(-A.T @ normal)
                    minimum = min(minimum, float(normal @ point - plane[3]))
    assert minimum >= -8e-7, minimum


def quat(theta):
    angle = np.linalg.norm(theta)
    return np.r_[np.cos(angle * 0.5), theta * (np.sin(angle * 0.5) / angle if angle else 0.5)]


def test_curve():
    sim = make_scene(planes=True)
    p = sim.solvers[0]
    owner = p.body_transition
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
    points = w.model.bodies[0].points.astype(np.float64)
    origin = w.model.bodies[0].translation.astype(np.float64)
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
        curve = rigid.curve[0, w.model.soft_vertex_count : w.model.soft_vertex_count + 8].numpy()
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        offset = np.min((points + origin) @ n) - rng.uniform(0.0, 0.01)
        table[0, 0, :3] = np.asarray(n.astype(np.float32))
        table[0, 0, 7] = offset
        acceptance.iteration.Caps.fill_(1)
        acceptance.iteration.Next.fill_(1)
        kernel()
        alpha = float(acceptance.iteration.Caps[0, w.n])
        min_alpha = min(min_alpha, alpha)
        end = points @ rotation(quat(theta)).T + origin + delta
        for t in np.linspace(0, 1, 201):
            x = points @ rotation(quat(t * theta)).T + origin + t * delta
            chord = (1 - t) * (points + origin) + t * end
            max_pad_error = max(
                max_pad_error,
                float(np.max(np.linalg.norm(x - chord, axis=1) - curve[:, 3] / 8)),
            )
            assert np.all(np.linalg.norm(x - (points + origin), axis=1) <= curve[:, 4] + 2e-7)
            s = t * alpha
            accepted = points @ rotation(quat(s * theta)).T + origin + s * delta
            max_escape = max(max_escape, float(np.max(offset - accepted @ n)))
        assert max_escape < 2e-7, max_escape
        assert max_pad_error < 2e-7, max_pad_error


def model(scale=1):
    body = box()
    body.points *= scale
    scene = cloth(3, height=2, ground=False)
    scene.data.particle_flags[:] = 0
    return scene.with_bodies([body])


def test_rigid_geometry_cache():
    options = SolverSettings(inner=5)
    sim = Simulation(model(), num_envs=3, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options))
    sim.replace_world(2, model(1.1), None, None)
    bodies = [solver.body_transition.data for solver in sim.solvers]
    assert sum(map(len, sim.rigid_geometry_cache.values())) == 2
    assert bodies[0].points is bodies[1].points
    assert bodies[0].ranges is bodies[1].ranges
    assert bodies[0].points is not bodies[2].points
    assert bodies[0].ranges is not bodies[2].ranges
    assert bodies[0].committed is not bodies[1].committed
    shared = bodies[0].points
    sim.solver_options = SolverSettings(inner=6)
    assert sim.solvers[0].body_transition.data.points is shared
    sim.solver_options = options
    assert sim.solvers[0].body_transition.data.points is shared
    for _ in range(3):
        sim.step()
    poses = [world.body_pose.numpy() for world in sim.worlds]
    positions = [world.position_data.numpy() for world in sim.worlds]
    velocities = [world.velocity.numpy() for world in sim.worlds]
    for index, scale in enumerate((1, 1, 1.1)):
        independent = Simulation(model(scale), cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options))
        for _ in range(3):
            independent.step()
        np.testing.assert_array_equal(poses[index], independent.worlds[0].body_pose.numpy())
        np.testing.assert_array_equal(positions[index], independent.worlds[0].position_data.numpy())
        np.testing.assert_array_equal(velocities[index], independent.worlds[0].velocity.numpy())
    sim.reset()
    bodies = [solver.body_transition.data for solver in sim.solvers]
    assert bodies[0].points is bodies[1].points
    assert bodies[0].points is not bodies[2].points

    changed = Simulation(model(), num_envs=2, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options))
    changed.worlds[1].model.bodies[0].points[0, 0] += 0.001
    changed.solver_options = SolverSettings(inner=6)
    bodies = [solver.body_transition.data for solver in changed.solvers]
    assert bodies[0].points is not bodies[1].points
    np.testing.assert_array_equal(bodies[1].points.numpy()[:, :, 0], changed.worlds[1].model.bodies[0].points)


def test_rigid_cache_only_keeps_live_geometry():
    sim = Simulation(model(), num_envs=2)
    peer = sim.runtime_batches[0].rigid_data.points
    for i in range(5):
        sim.replace_world(1, model(1.05 + 0.01 * i), None, None)
        assert sim.runtime_batches[0].rigid_data.points is peer
        cached = {id(p) for entries in sim.rigid_geometry_cache.values() for _, p, _ in entries}
        assert cached == {id(batch.rigid_data.points) for batch in sim.runtime_batches}
        assert all(b.rigid_geometry_cache is sim.rigid_geometry_cache for b in sim.runtime_batches)
    sim.replace_world(1, cloth(5), None, None)
    assert sum(map(len, sim.rigid_geometry_cache.values())) == 1
    sim.step()
