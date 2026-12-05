import json
import tempfile
import unittest
from pathlib import Path

import cuda.bindings.driver as cuda
import numpy as np
from cutlass import cute
from solver_helpers import box, make_scene

from enjade.aot.dispatch import programs, runtime_library
from enjade.aot.install import artifact_path
from enjade.common import runtime as gpu
from enjade.model.body_model import rotation
from enjade.model.materials import AffineMaterial
from enjade.model.scene import Model, cloth
from enjade.model.trajectory import JointControlAlgo
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def reference(q, target, parameters, dt):
    mass, inertia, coefficient = (
        parameters[0],
        parameters[1:10].reshape(3, 3),
        parameters[10],
    )
    moment = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    metric = np.zeros((4, 4))
    metric[0, 0], metric[1:, 1:] = mass, moment
    M = np.kron(metric, np.eye(3)) / dt**2
    A = q[3:].reshape(3, 3).T
    C = A.T @ A - np.eye(3)
    delta = q - target
    energy = 0.5 * delta @ M @ delta + coefficient * np.sum(C * C)
    gradient = M @ delta
    gradient[3:] += (4 * coefficient * A @ C).T.ravel()
    # Build GN from the nine residual Jacobians rather than copying kernel algebra.
    J = np.zeros((9, 12))
    for i in range(3):
        for j in range(3):
            for a in range(3):
                J[3 * i + j, 3 + 3 * i + a] += A[a, j]
                J[3 * i + j, 3 + 3 * j + a] += A[a, i]
    GN = M + 2 * coefficient * J.T @ J
    return energy, gradient, GN


def test_affine():
    rng = np.random.default_rng(782)
    count = 65  # Both partial and full GPU blocks.
    q = rng.normal(size=(count, 12)).astype(np.float32) * 0.08
    target = q.copy()
    parameters = np.zeros((count, 11), np.float32)
    for b in range(count):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        q[b, 3:] += rotation.T.ravel()
        target[b, 3:] = rotation.T.ravel()
        L = rng.normal(size=(3, 3)) * 0.02
        moment = L @ L.T + np.eye(3) * 0.001
        parameters[b, 0] = 0.5 + rng.random()
        parameters[b, 1:10] = (np.trace(moment) * np.eye(3) - moment).ravel()
        parameters[b, 10] = 0.1 + 1e3 * rng.random()
    dt = np.float32(0.02)
    library = runtime_library()
    artifact = library.manifest["kernels"]["model_affine_energy"]
    artifact_path(library.directory, artifact)
    kernel = programs().model.affine.energy
    output = [
        gpu.empty((count,)),
        gpu.empty((count, 12)),
        gpu.empty((count, 12, 12)),
        gpu.empty((count, 12, 12)),
    ]
    inputs = [gpu.tensor(q), gpu.tensor(target), gpu.tensor(parameters)]
    arguments = tuple(
        cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)
        for value in (*inputs, *output)
    )
    kernel(*arguments, float(dt), cuda.CUstream(gpu.current_stream().cuda_stream))
    energy, gradient, hessian, positive = [a.numpy() for a in output]
    errors = np.zeros(4)
    smallest = np.inf
    for b in range(count):
        x, y, p = (
            q[b].astype(float),
            target[b].astype(float),
            parameters[b].astype(float),
        )
        E, g, GN = reference(x, y, p, float(dt))
        eps = 1e-5
        H = np.column_stack(
            [
                (
                    reference(x + eps * np.eye(12)[i], y, p, dt)[1]
                    - reference(x - eps * np.eye(12)[i], y, p, dt)[1]
                )
                / (2 * eps)
                for i in range(12)
            ]
        )
        for i, (actual, expected) in enumerate(
            zip((energy[b], gradient[b], hessian[b], positive[b]), (E, g, H, GN))
        ):
            error = np.max(np.abs(actual - expected)) / max(1.0, np.max(np.abs(expected)))
            errors[i] = max(errors[i], error)
            np.testing.assert_allclose(actual, expected, atol=0.003, rtol=3e-5)
        smallest = min(smallest, np.linalg.eigvalsh(positive[b])[0])
        # Physical mass check: affine kinetic energy is the integral of |v+Adot X|².
        S = 0.5 * np.trace(p[1:10].reshape(3, 3)) * np.eye(3) - p[1:10].reshape(3, 3)
        velocity = rng.normal(size=12)
        Adot = velocity[3:].reshape(3, 3).T
        metric = np.zeros((4, 4))
        metric[0, 0], metric[1:, 1:] = p[0], S
        np.testing.assert_allclose(
            velocity @ np.kron(metric, np.eye(3)) @ velocity,
            p[0] * np.dot(velocity[:3], velocity[:3]) + np.trace(Adot @ S @ Adot.T),
            atol=1e-12,
        )
    assert smallest > 0


class AffineMaterialChecks(unittest.TestCase):
    def make_body(self, material, **options):
        reference = box()
        return material.create_body(
            reference.points,
            reference.triangles,
            mass=reference.mass,
            inertia=reference.inertia,
            **options,
        )

    def test_defaults_and_conversion(self):
        self.assertEqual(self.make_body(AffineMaterial()).to_dict(), box(center=(0, 0, 0)).to_dict())
        material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
        self.assertAlmostEqual(material.orthogonality_energy, 128000)
        self.assertEqual(AffineMaterial(**json.loads(json.dumps(material.to_dict()))), material)

    def test_options_and_ownership(self):
        material = AffineMaterial(orthogonality_energy=1234)
        velocity = np.array([1, 2, 3], dtype=np.float32)
        a = self.make_body(material, velocity=velocity, name="a", translation=(0, 0, 1))
        b = self.make_body(material, name="b")
        velocity[:] = 0
        a.points[:] = 0
        np.testing.assert_array_equal(a.velocity, [1, 2, 3])
        self.assertTrue(b.points.any())
        self.assertEqual(a.orthogonality_energy, b.orthogonality_energy)
        with self.assertRaises(TypeError):
            self.make_body(material, orthogonality_energy=999)

    def test_invalid_inputs(self):
        for value in (0, -1, float("nan"), float("inf"), 1e40, 1e-50):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AffineMaterial(orthogonality_energy=value)
        for field in ("stiffness", "volume"):
            for value in (0, -1, float("nan"), float("inf")):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    AffineMaterial.from_stiffness(**{"stiffness": 1e9, "volume": 1e-3, field: value})

    def test_model_roundtrip_units_and_gpu_binding(self):
        body = self.make_body(AffineMaterial(orthogonality_energy=1234), translation=(0, 0, 1))
        model = cloth(3).with_bodies([body])
        cm = model.to_length_unit("cm")
        self.assertEqual(cm.bodies[0].orthogonality_energy, 1234 * 100**2)
        self.assertEqual(model.bodies[0].orthogonality_energy, 1234)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "body.npz"
            cm.save(path)
            loaded = Model.load(path)
        self.assertEqual(loaded.bodies[0].to_dict(), cm.bodies[0].to_dict())
        simulation = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)))
        parameters = simulation.runtime_batches[0].rigid_data.parameters.numpy()
        self.assertEqual(float(parameters[0, 0, 10]), 1234)


def test_affine_runtime():
    model = make_scene().worlds[0].model
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            solver=SolverSettings(inner=10, residual_forwarding=True, affine_bodies=True, linesearch=True),
        ),
        cache_capacity=4096,
    )
    owner = sim.solvers[0]
    body, pcg = owner.rigid_data, owner.pcg
    initial = body.committed.numpy().copy()
    sim.enable_graph()
    for _ in range(120):
        sim.step()
    q = body.committed.numpy()[0]
    A = q[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    strain = np.linalg.norm(A.transpose(0, 2, 1) @ A - np.eye(3), axis=(1, 2))
    assert not pcg.assembly.diagnostic.numpy().any(), pcg.assembly.diagnostic.numpy()
    assert not sim.runtime_batches[0].integration.status.numpy()[0, 2]
    np.testing.assert_array_equal(q[1:], initial[0, 1:])
    assert strain[0] < 1e-4, strain
    expected_drop = -9.81 * (1 / 120) ** 2 * 120 * 121 / 2
    drop = q[0, 2] - initial[0, 0, 2]
    np.testing.assert_allclose(drop, expected_drop, atol=2e-4, rtol=2e-5)


def test_affine_control():
    rng = np.random.default_rng(65)
    count = 32
    state = rng.normal(size=(count, 2, 12)).astype(np.float32) * 0.06
    state[:, :, 3:] += np.eye(3).ravel()
    frames = rng.normal(size=(count, 1, 2, 7)).astype(np.float32)
    frames[..., :3] *= 0.04
    frames[..., 3:] /= np.linalg.norm(frames[..., 3:], axis=-1, keepdims=True)
    masses = rng.uniform(0.1, 3, (count, 2)).astype(np.float32)
    gravity = np.tile([0, 0, -9.81], (count, 1)).astype(np.float32)
    errors = []
    for kind in (1, 2):
        values = dict(
            Keys=gpu.tensor(np.array([0, 1, 2], np.float32)),
            Targets=gpu.tensor(np.array([[0], [0.4], [0.1]], np.float32)),
            Descendants=gpu.tensor(np.array([[1, 0, 1]], np.int32)),
            Masses=gpu.tensor(masses),
            Gravity=gpu.tensor(gravity),
            Clock=gpu.tensor(np.array([1, 29, 0, 0], np.int32)),
            Pose=gpu.tensor(state),
            Ids=gpu.tensor(np.array([[0, 1, kind]], np.int32)),
            Frames=gpu.tensor(frames),
            Control=gpu.zeros((count, 1, 5)),
            Status=gpu.zeros((count, 3), dtype="int32"),
            dt=0.01,
        )
        control = JointControlAlgo()
        control.keys = values["Keys"]
        control.targets = values["Targets"]
        control.descendants = values["Descendants"]
        control.masses = values["Masses"]
        control.gravity = values["Gravity"]
        control.clock = values["Clock"]
        control.committed = values["Pose"]
        control.joint_ids = values["Ids"]
        control.joint_frames = values["Frames"]
        control.joint_control = values["Control"]
        control.status = values["Status"]
        control.dt = values["dt"]

        def descriptor(t):
            return t.as_cute(t.ndim - 1)

        def pointer(t):
            return (t.cute_pointer, *t.shape, *t.strides)

        programs().model.control.joint_drive(True, False, 12)(
            *map(
                descriptor,
                (
                    control.committed,
                    control.joint_ids,
                    control.joint_frames,
                    control.joint_control,
                    control.status,
                ),
            ),
            *pointer(control.clock),
            *pointer(control.keys),
            *pointer(control.targets),
            *map(descriptor, (control.descendants, control.masses, control.gravity)),
            True,
            control.dt,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        output = values["Control"].numpy()[:, 0]
        assert not values["Status"].numpy().any()

        def target(t):
            return 0.4 * t * t * (3 - 2 * t)

        np.testing.assert_allclose(output[:, 0], target(0.3), atol=2e-8)
        np.testing.assert_allclose(output[:, 1], (target(0.3) - target(0.29)) / 0.01, atol=1e-6)
        for w in range(count):
            A = state[w, 0, 3:].astype(float).reshape(3, 3).T
            F = A @ rotation(frames[w, 0, 0, 3:])
            origin = state[w, 0, :3] + A @ frames[w, 0, 0, :3]
            local = np.linalg.solve(F, state[w, 1, :3] - origin)
            epsilon = 1e-5
            points = []
            for sign in (1, -1):
                if kind == 1:
                    angle = sign * epsilon
                    turn = np.array(
                        [
                            [np.cos(angle), -np.sin(angle), 0],
                            [np.sin(angle), np.cos(angle), 0],
                            [0, 0, 1],
                        ]
                    )
                    points.append(origin + F @ turn @ local)
                else:
                    points.append(state[w, 1, :3] + sign * epsilon * F[:, 2])
            expected = -float(masses[w, 1] * gravity[w] @ (points[0] - points[1]) / (2 * epsilon))
            errors.append(abs(output[w, 2] - expected))
            np.testing.assert_allclose(output[w, 2], expected, atol=1e-5, rtol=2e-6)
