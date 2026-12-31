from __future__ import annotations

import json
import tempfile
import unittest
from operator import methodcaller
from pathlib import Path
from typing import TypedDict, Unpack

import cuda.bindings.driver as cuda
import numpy as np
import numpy.typing as npt
import pytest
from solver_helpers import box, cloth, make_scene

from enjade.api import _compile
from enjade.api.materials import AffineMaterial
from enjade.api.model import Model
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs, runtime_library
from enjade.backend.aot.install import verified_files
from enjade.core.layout.body_model import rotation
from enjade.execution.trajectory import (
    JointControlAlgo,
    JointTrajectory,
    RecordedJointTrajectory,
)


def reference(
    q: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    parameters: npt.NDArray[np.float64],
    dt: float | np.float32,
) -> tuple[np.float64, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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
    verified_files(library.directory, [artifact])
    kernel = programs().domains.rigid.affine.kernel.energy
    output = [
        gpu.empty((count,)),
        gpu.empty((count, 12)),
        gpu.empty((count, 12, 12)),
        gpu.empty((count, 12, 12)),
    ]
    inputs = [gpu.tensor(q), gpu.tensor(target), gpu.tensor(parameters)]
    arguments = tuple(value.as_cute() for value in (*inputs, *output))
    kernel(
        arguments[0],
        arguments[1],
        arguments[2],
        arguments[3],
        arguments[4],
        arguments[5],
        arguments[6],
        float(dt),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    energy, gradient, hessian, positive = [a.numpy(expected=np.float32) for a in output]
    smallest = np.inf
    for b in range(count):
        x, y, p = (
            q[b].astype(np.float64),
            target[b].astype(np.float64),
            parameters[b].astype(np.float64),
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
        for actual, expected in zip(
            (energy[b], gradient[b], hessian[b], positive[b]),
            (E, g, H, GN),
            strict=True,
        ):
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


class _BodyOptions(TypedDict, total=False):
    velocity: npt.NDArray[np.float32]
    name: str
    translation: tuple[float, float, float]


class AffineMaterialChecks(unittest.TestCase):
    def make_body(self, material: AffineMaterial, **options: Unpack[_BodyOptions]):
        reference = box()
        return material.create_body(
            reference.points,
            reference.triangles,
            mass=reference.mass,
            inertia=reference.inertia,
            **options,
        )

    def test_defaults_and_conversion(self):
        self.assertEqual(
            self.make_body(AffineMaterial()).to_dict(), box(center=(0, 0, 0)).to_dict()
        )
        material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
        self.assertAlmostEqual(material.orthogonality_energy, 128000)
        self.assertEqual(
            AffineMaterial(**json.loads(json.dumps(material.to_dict()))), material
        )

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
            methodcaller("make_body", material, orthogonality_energy=999)(self)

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
                    AffineMaterial.from_stiffness(
                        **{"stiffness": 1e9, "volume": 1e-3, field: value}
                    )

    def test_model_roundtrip_units_and_gpu_binding(self):
        body = self.make_body(
            AffineMaterial(orthogonality_energy=1234), translation=(0, 0, 1)
        )
        model = _compile.attach_bodies(cloth(3), [body])
        cm = model.to_length_unit("cm")
        self.assertEqual(cm.bodies[0].orthogonality_energy, 1234 * 100**2)
        self.assertEqual(model.bodies[0].orthogonality_energy, 1234)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "body.npz"
            cm.save(path)
            loaded = Model.load(path)
        self.assertEqual(loaded.bodies[0].to_dict(), cm.bodies[0].to_dict())
        simulation = Simulation(
            model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True))
        )
        rigid = simulation.runtime_batches[0].rigid_data
        if rigid is None:
            raise ValueError("Expected rigid data")
        parameters = rigid.parameters.numpy(expected=np.float32)
        self.assertEqual(float(parameters[0, 0, 10]), 1234)


def test_affine_runtime():
    model = make_scene().worlds[0].model
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            solver=SolverSettings(
                inner=10, residual_forwarding=True, affine_bodies=True, linesearch=True
            ),
        ),
        cache_capacity=4096,
    )
    owner = sim.execution.solvers[0]
    body, pcg = owner.rigid_data, owner.pcg
    if body is None:
        raise ValueError("Expected rigid data")
    initial = body.committed.numpy(expected=np.float32)
    sim.enable_graph()
    for _ in range(120):
        sim.step()
    q = np.take(body.committed.numpy(expected=np.float32), 0, axis=0)
    A = q[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    strain = np.linalg.norm(np.matmul(A.transpose(0, 2, 1), A) - np.eye(3), axis=(1, 2))
    assert not pcg.assembly.diagnostic.numpy().any(), pcg.assembly.diagnostic.numpy()
    assert not sim.runtime_batches[0].integration.status.numpy()[0, 2]
    np.testing.assert_array_equal(q[1:], initial[0, 1:])
    assert strain[0] < 1e-4, strain
    expected_drop = -9.81 * (1 / 120) ** 2 * 120 * 121 / 2
    drop = q[0, 2] - initial[0, 0, 2]
    np.testing.assert_allclose(drop, expected_drop, atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize("body_dofs", (6, 12))
@pytest.mark.parametrize("sampled", (False, True))
@pytest.mark.parametrize("compensate", (False, True))
def test_joint_drive_variants(body_dofs: int, sampled: bool, compensate: bool):
    # A vertical prismatic joint supports only the second body.
    targets = np.array([[0.0], [1.0]], np.float32)
    if sampled:
        trajectory = RecordedJointTrajectory(targets, gravity_compensation=compensate)
    else:
        trajectory = JointTrajectory(
            [0.0, 1.0], targets, gravity_compensation=compensate
        )
    pose = np.zeros((1, 2, 12 if body_dofs == 12 else 7), np.float32)
    if body_dofs == 12:
        pose[:, :, 3:] = np.eye(3).ravel()
    else:
        pose[:, :, 3] = 1
    frames = np.zeros((1, 1, 2, 7), np.float32)
    frames[..., 3] = 1
    status = gpu.zeros((1, 3), dtype=gpu.int32)
    control = gpu.zeros((1, 1, 5))
    drive = JointControlAlgo(
        trajectory,
        status,
        gpu.tensor([[0, 1, 2]], dtype=gpu.int32),
        gpu.tensor(frames),
        control,
        gpu.tensor(pose),
        body_count=2,
        body_dofs=body_dofs,
        dt=0.5,
        clock=gpu.zeros(4, dtype=gpu.int32),
        masses=gpu.tensor([[1.0, 2.0]], dtype=gpu.float32) if compensate else None,
        gravity=gpu.tensor([[0.0, 0.0, -10.0]], dtype=gpu.float32)
        if compensate
        else None,
    )
    graph = gpu.Graph()
    graph.capture(drive.call)
    graph.replay()
    position = 1.0 if sampled else 0.5
    np.testing.assert_array_equal(status.numpy(), 0)
    np.testing.assert_array_equal(
        control.numpy()[0, 0, :3],
        [position, 2 * position, 20.0 if compensate else 0.0],
    )


@pytest.mark.parametrize("affine", [False, True])
def test_kinematic_chain_pose_layout(affine: bool):
    """Forward kinematics must preserve the root frame and write full child poses."""
    from enjade.execution.trajectory import (
        KinematicControlAlgo,
        KinematicJointTrajectory,
    )

    c, s = np.cos(0.4), np.sin(0.4)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    root = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = np.zeros((1, 3, 12 if affine else 7), np.float32)
    if affine:
        root[2, 0] = 0.03
        target[0, :, 3:] = root.T.ravel()
    else:
        target[0, :, 3:] = np.array([1, 0, 0, 1]) / np.sqrt(2)
    frames = np.zeros((1, 2, 2, 7), np.float32)
    frames[..., 3] = 1
    frames[0, :, 0, 0] = 0.1
    buf = gpu.tensor(target)
    status = gpu.zeros((1, 3), dtype=gpu.int32)
    drive = KinematicControlAlgo(
        KinematicJointTrajectory(np.array([[0.0, 0.0], [0.4, 0.02]], np.float32)),
        status,
        gpu.tensor([[0, 1, 1], [1, 2, 2]], dtype=gpu.int32),
        gpu.tensor(frames),
        gpu.zeros((1, 2, 5)),
        buf,
        0.005,
        gpu.zeros((2,), dtype=gpu.int32),
    )
    drive.call()
    assert not status.numpy().any()
    poses = buf.numpy()[0]
    np.testing.assert_array_equal(poses[0], target[0, 0])
    for row in poses[1:]:
        matrix = row[3:].reshape(3, 3).T if affine else rotation(row[3:])
        np.testing.assert_allclose(matrix, root @ turn, atol=5e-7)
    np.testing.assert_allclose(poses[1, :3], 0.1 * root[:, 0], atol=1e-7)
    np.testing.assert_allclose(
        poses[2, :3], 0.1 * root[:, 0] + root @ turn @ [0.1, 0, 0.02], atol=1e-7
    )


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
    trajectory = JointTrajectory(
        [0, 1, 2], [[0], [0.4], [0.1]], gravity_compensation=True
    )
    for kind in (1, 2):
        status = gpu.zeros((count, 3), dtype=gpu.int32)
        control = gpu.zeros((count, 1, 5))
        drive = JointControlAlgo(
            trajectory,
            status,
            gpu.tensor([[0, 1, kind]], dtype=gpu.int32),
            gpu.tensor(frames),
            control,
            gpu.tensor(state),
            body_count=2,
            body_dofs=12,
            dt=0.01,
            clock=gpu.tensor([1, 29, 0, 0], dtype=gpu.int32),
            masses=gpu.tensor(masses),
            gravity=gpu.tensor(gravity),
        )
        drive.call()
        output = control.numpy(expected=np.float32)[:, 0]
        assert not status.numpy().any()

        def target(t: float):
            return 0.4 * t * t * (3 - 2 * t)

        np.testing.assert_allclose(output[:, 0], target(0.3), atol=2e-8)
        np.testing.assert_allclose(
            output[:, 1], (target(0.3) - target(0.29)) / 0.01, atol=1e-6
        )
        for w in range(count):
            A = state[w, 0, 3:].astype(np.float64).reshape(3, 3).T
            F = np.matmul(A, rotation(frames[w, 0, 0, 3:]))
            origin = state[w, 0, :3] + np.matmul(A, frames[w, 0, 0, :3])
            local = np.linalg.solve(F, state[w, 1, :3] - origin)
            epsilon = 1e-5
            points: list[npt.NDArray[np.float64]] = []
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
            expected = -float(
                masses[w, 1] * gravity[w] @ (points[0] - points[1]) / (2 * epsilon)
            )
            np.testing.assert_allclose(output[w, 2], expected, atol=1e-5, rtol=2e-6)
