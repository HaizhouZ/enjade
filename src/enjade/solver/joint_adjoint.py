"""PD drive pullback for sampled rigid and affine robot trajectories."""

import numpy as np
import torch


def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=float)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + 2 * (w * k + k @ k)


def drive_jacobian(joints, poses):
    """Scalar drive rows in physical affine coordinates, with committed poses [T,B,12]."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[-1] != 12:
        raise ValueError("Expected poses [T,B,12]")
    frames, bodies, _ = poses.shape
    q = poses.reshape(frames, bodies, 4, 3)
    result = np.zeros((frames, len(joints), bodies, 4, 3))
    for i, j in enumerate(joints):
        if j.kind not in ("revolute", "prismatic") or min(j.parent, j.child) < 0:
            raise ValueError("Expected affine scalar joints between bodies")
        p, c = q[:, j.parent], q[:, j.child]
        U = _rotation(j.parent_quaternion)
        inv = np.linalg.inv(p[:, 1:].transpose(0, 2, 1) @ U)
        if j.kind == "revolute":
            child = np.r_[0.0, _rotation(j.child_quaternion)[:, 0]]
            source = child @ c
            parent = np.zeros(4)
        else:
            parent = np.r_[1.0, j.parent_position]
            child = np.r_[1.0, j.child_position]
            source = child @ c - parent @ p
        r = (inv @ source[..., None])[..., 0]
        if j.kind == "revolute":
            x, y = r[:, 0:1], r[:, 1:2]
            axis = (x * inv[:, 1] - y * inv[:, 0]) / (x * x + y * y)
        else:
            axis = inv[:, 2]
        # d(A^-1 b) = A^-1 (db - dA r).
        weights = np.broadcast_to(parent, (frames, 4)).copy()
        weights[:, 1:] += r @ U.T
        result[:, i, j.parent] = -weights[:, :, None] * axis[:, None, :]
        result[:, i, j.child] = child[None, :, None] * axis[:, None, :]
    return result.reshape(frames, len(joints), 12 * bodies)


class SampledDriveAdjoint:
    """One recorded trajectory. Freeze gravity compensation and effort feedback."""

    def __init__(self, adj, joints, poses):
        if getattr(adj, "rigid6", False):
            poses = np.asarray(poses, dtype=float)
            if poses.ndim != 3 or poses.shape[-1] != 7:
                raise ValueError("6D joint drives expect recorded poses [T,B,7]")
            columns = np.stack([_rotation(q).T for q in poses[:, :, 3:].reshape(-1, 4)])
            poses = np.concatenate((poses[:, :, :3], columns.reshape(*poses.shape[:2], 9)), axis=2)
        J = drive_jacobian(joints, poses)
        if J.shape[-1] != 12 * adj.bodies or len(J) < 2:
            raise ValueError("Supply the initial pose and every subsequent pose")
        self.rows = torch.as_tensor(J, device=adj.device, dtype=torch.float32)
        self.kp = self.rows.new_tensor([j.kp for j in joints])
        self.damping = self.rows.new_tensor([j.kd / adj.dt for j in joints])
        self.soft = adj.soft

    def vjp(self, frame, index, dq, dv):
        """Return the previous state gradients and the drive effort gradient for step 1..T."""
        if not 1 <= index < len(self.rows):
            raise IndexError(index)
        g = frame.vjp(dq, dv)
        # frame.direction contains the full physical 12D solution until the next solve.
        effort = self.rows[index] @ frame.direction.flatten()
        history = self.rows[index - 1].T @ (self.damping * effort)
        g.position[self.soft :].add_(history.view(-1, 3))
        return g.position, g.velocity, effort

    def targets(self, effort):
        """Pull back the sampled PD servo, including the finite-difference target velocity."""
        if effort.shape != (len(self.rows) - 1, len(self.kp)):
            raise ValueError("Expected effort gradients for steps 1..T")
        grad = self.rows.new_zeros((len(self.rows), len(self.kp)))
        grad[1:] = (self.kp + self.damping) * effort
        grad[:-1] -= self.damping * effort
        return grad
