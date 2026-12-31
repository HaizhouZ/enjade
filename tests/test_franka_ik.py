"""Feedback targets may differ across worlds of one Franka model."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from enjade.api.model import Model
from experiments.contact.maximal_scalar.supported_grasp import Pose, TiltedGrasp


class Target:
    def copy_(self, value: np.ndarray) -> None:
        self.value = value.copy()


def test_independent_batched_ik():
    fixture = (
        Path(__file__).resolve().parents[1]
        / "experiments/contact/fixtures/franka-combined-thickness"
    )
    model = Model.load(fixture / "model.npz")
    with np.load(fixture / "motion.npz") as data:
        nominal = data["joint_targets"][125].astype(float)
    pending: list[
        tuple[TiltedGrasp, int, np.ndarray, np.ndarray, np.ndarray, Pose]
    ] = []
    expected: list[np.ndarray] = []
    actual: list[Target] = []
    rng = np.random.default_rng(147)
    for i in range(16):
        sink = Target()
        arm = TiltedGrasp(model, None, SimpleNamespace(targets=[sink]), None, world=i)
        command = nominal.copy()
        command[7:] += i * 1e-5
        initial = arm.fk(command[:7])
        # The first row converges immediately while other rows keep iterating.
        rotation, desired, _ = arm.fk(command[:7] + rng.normal(size=7) * (0.0005 * i))
        result = command.astype(np.float32)
        result[:7] = arm.ik(command[:7], rotation, desired, initial)
        expected.append(result)
        actual.append(sink)
        pending.append((arm, 0, command, rotation, desired, initial))
    TiltedGrasp.flush_ik(pending)
    assert not pending
    np.testing.assert_array_equal([x.value for x in actual], expected)
