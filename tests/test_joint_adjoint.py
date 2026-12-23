"""Independent finite differences on the affine servo and sampled command map."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from enjade.model.joints import JointModel
from enjade.solver.joint_adjoint import SampledDriveAdjoint, drive_jacobian


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_affine_drive_row(kind):
    # Frame rotations around X (parent) and Z (child), with affine shear.
    j = JointModel(
        0,
        1,
        kind,
        parent_position=(0.12, -0.05, 0.1),
        child_position=(0.02, 0.04, 0.01),
        parent_quaternion=(0.8, 0.6, 0, 0),
        child_quaternion=(0.8, 0, 0, 0.6),
    )
    U = np.array([[1, 0, 0], [0, 0.28, -0.96], [0, 0.96, 0.28]])
    rng = np.random.default_rng(3)
    q = rng.normal(0, 0.08, (4, 2, 4, 3))
    q[:, :, 1:] += np.eye(3)

    def coordinate(poses):
        p, c = poses[:, 0], poses[:, 1]
        if kind == "revolute":
            v = [0.28, 0.96, 0] @ c[:, 1:]
        else:
            v = np.r_[1, j.child_position] @ c - np.r_[1, j.parent_position] @ p
        r = np.linalg.solve(p[:, 1:].transpose(0, 2, 1) @ U, v[..., None])[..., 0]
        return np.arctan2(r[:, 1], r[:, 0]) if kind == "revolute" else r[:, 2]

    row = drive_jacobian([j], q.reshape(4, 2, 12))[:, 0]
    d = rng.normal(size=q.shape)
    fd = (coordinate(q + 1e-6 * d) - coordinate(q - 1e-6 * d)) / 2.0e-6
    np.testing.assert_allclose((row * d.reshape(4, -1)).sum(1), fd, atol=2e-6)


def test_pd_pullback_with_sampled_velocity():
    j = JointModel(0, 1, "prismatic", kp=19.0, kd=0.2)
    poses = np.tile(np.r_[np.zeros(3), np.eye(3).ravel()], (4, 2, 1))
    adj = SimpleNamespace(bodies=2, device="cpu", soft=1, dt=0.01)
    pd = SampledDriveAdjoint(adj, [j], poses)
    # Pure Z motion gives joint speed c_z - p_z.
    direction = torch.zeros(8, 3)
    direction[4, 2] = 0.75
    direction[0, 2] = 0.25
    frame = SimpleNamespace(
        direction=direction, vjp=lambda p, v: SimpleNamespace(position=p, velocity=v)
    )
    p, _v, effort = pd.vjp(frame, 1, torch.zeros(9, 3), torch.zeros(9, 3))
    assert effort.item() == 0.5
    assert p[1, 2] == -10 and p[5, 2] == 10 and torch.count_nonzero(p) == 2
    g = torch.tensor([[0.5], [2.0], [-0.8]])
    u = torch.tensor([[1.0], [0.2], [0.7], [0.4]], requires_grad=True)
    drive = j.kp * u[1:] + j.kd * (u[1:] - u[:-1]) / adj.dt
    (drive * g).sum().backward()
    torch.testing.assert_close(pd.targets(g), u.grad)


def test_rigid_pose_drive_conversion():
    adj = SimpleNamespace(bodies=2, device="cpu", soft=0, dt=0.01, rigid6=True)
    poses = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (2, 2, 1))
    poses[1, 0, 3:] = [0.8, 0.6, 0.0, 0.0]
    pd = SampledDriveAdjoint(adj, [JointModel(0, 1, "prismatic")], poses)
    # Translation of the child projects onto the parent's world Z axis.
    torch.testing.assert_close(pd.rows[1, 0, 12:15], torch.tensor([0.0, -0.96, 0.28]))
