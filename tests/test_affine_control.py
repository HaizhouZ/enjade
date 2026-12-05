"""FP32 trajectory and affine virtual-work gravity compensation oracle."""


import numpy as np
import cuda.bindings.driver as cuda

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.trajectory import JointControlAlgo
from enjade.model.body_model import rotation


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
            *map(descriptor, (control.committed, control.joint_ids, control.joint_frames,
                              control.joint_control, control.status)),
            *pointer(control.clock), *pointer(control.keys), *pointer(control.targets),
            *map(descriptor, (control.descendants, control.masses, control.gravity)),
            True, control.dt, cuda.CUstream(gpu.current_stream().cuda_stream)
        )
        output = values["Control"].numpy()[:, 0]
        assert not values["Status"].numpy().any()

        def target(t):
            return 0.4 * t * t * (3 - 2 * t)

        np.testing.assert_allclose(output[:, 0], target(0.3), atol=2e-8)
        np.testing.assert_allclose(
            output[:, 1], (target(0.3) - target(0.29)) / 0.01, atol=1e-6
        )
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
            expected = -float(
                masses[w, 1] * gravity[w] @ (points[0] - points[1]) / (2 * epsilon)
            )
            errors.append(abs(output[w, 2] - expected))
            np.testing.assert_allclose(output[w, 2], expected, atol=1e-5, rtol=2e-6)
