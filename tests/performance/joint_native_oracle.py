"""Compiler-free joint kernel oracle with independent SciPy derivatives."""

from dataclasses import dataclass
import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute
from scipy.spatial.transform import Rotation
from vertex_lab.common import runtime as rt


@dataclass
class JointSpec:
    parent: int
    child: int
    kind: str
    parent_position: tuple = (0.02, -0.01, 0.03)
    child_position: tuple = (-0.01, 0.03, 0.02)
    parent_quaternion: tuple = (1, 0, 0, 0)
    child_quaternion: tuple = (1, 0, 0, 0)
    length_scale: float = 0.1
    stiffness: float = 1e5
    warmstart: float = 0.95
    kp: float = 0.0
    kd: float = 0.0


def reference_residual(joint, pose):
    """Independent FP64 residual: SciPy rotations, no production rotation helper."""
    points, axes = [], []
    for body, offset, frame in (
        (joint.parent, joint.parent_position, joint.parent_quaternion),
        (joint.child, joint.child_position, joint.child_quaternion),
    ):
        if body < 0:
            position, orientation = np.zeros(3), np.eye(3)
        else:
            position = pose[body, :3]
            orientation = Rotation.from_quat(pose[body, [4, 5, 6, 3]]).as_matrix()
        local_frame = Rotation.from_quat(np.asarray(frame)[[1, 2, 3, 0]]).as_matrix()
        points.append(position + orientation @ np.asarray(offset, dtype=float))
        axes.append(orientation @ local_frame)
    delta = points[1] - points[0]
    residual = np.zeros(12)
    if joint.kind == "prismatic":
        residual[:2] = axes[0][:, :2].T @ delta
    else:
        residual[:3] = delta
    columns = (2,) if joint.kind == "revolute" else (() if joint.kind == "ball" else range(3))
    for column in columns:
        residual[3 + 3 * column : 6 + 3 * column] = joint.length_scale * (
            axes[1][:, column] - axes[0][:, column]
        )
    if joint.kind == "revolute":
        coordinate = np.arctan2(axes[0][:, 1] @ axes[1][:, 0], axes[0][:, 0] @ axes[1][:, 0])
    elif joint.kind == "prismatic":
        coordinate = axes[0][:, 2] @ delta
    else:
        coordinate = 0.0
    return residual, coordinate


def perturb(pose, col, eps):
    p = pose.copy()
    body, k = divmod(col, 6)
    if k < 3:
        p[body, k] += eps
    else:
        v = np.zeros(3)
        v[k - 3] = eps
        q = p[body, 3:]
        r = Rotation.from_rotvec(v) * Rotation.from_quat(q[[1, 2, 3, 0]])
        p[body, 3:] = r.as_quat()[[3, 0, 1, 2]]
    return p


def reference_derivatives(joint, pose, step):
    jacobian = np.zeros((12, 12))
    gradient = np.zeros(12)
    for column in range(12):
        cp, qp = reference_residual(joint, perturb(pose, column, step))
        cm, qm = reference_residual(joint, perturb(pose, column, -step))
        jacobian[:, column] = (cp - cm) / (2 * step)
        gradient[column] = (qp - qm) / (2 * step)
    return jacobian, gradient



def check_joints(programs):
    rng = np.random.default_rng(73)
    pose = np.array([[0.1, 0.2, 0.3, 1, 0, 0, 0], [-0.12, 0.15, 0.31, 1, 0, 0, 0]], float)
    for body in range(2):
        pose[body, 3:] = Rotation.from_rotvec(rng.normal(size=3) * 0.2).as_quat()[[3, 0, 1, 2]]
    joints = [JointSpec(0, 1, kind, kp=3 if kind in ("revolute", "prismatic") else 0,
                        kd=0.1 if kind in ("revolute", "prismatic") else 0)
              for kind in ("fixed", "revolute", "prismatic", "ball")]
    def dev(x, dtype=rt.float32):
        return rt.tensor(np.asarray(x), dtype=dtype)
    n, worlds = len(joints), 2
    poses = dev(np.stack([pose, pose]))
    ids = dev([[0, 1, i] for i in range(n)], rt.int32)
    frames = dev([[[np.r_[j.parent_position, j.parent_quaternion],
                    np.r_[j.child_position, j.child_quaternion]] for j in joints]] * worlds)
    params = dev([[[j.length_scale, j.stiffness, j.warmstart] for j in joints]] * worlds)
    controls = dev([[[0, 0, 0, j.kp, j.kd] for j in joints]] * worlds)
    state = dev(np.zeros((worlds, n, 3)))
    lam = dev(rng.normal(size=(worlds, n, 12)))
    cross = dev(np.zeros((worlds, n, 6, 6)))
    partial = dev(np.zeros((worlds, 2 * n, 27)))
    response = dev(np.zeros((worlds, n, 13)))
    error = dev(np.zeros((worlds, n, 12)))
    F = dev(np.full((worlds, 1), 1 / 120))
    I = dev(np.zeros((worlds, 64)), rt.int32)
    diag = dev(np.zeros((worlds, 3)), rt.int32)
    status = diag.clone()
    native = programs.model.joint
    args = tuple(cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)
        for value in (poses, diag, ids, frames, params, state, I, F, status, error,
                      lam, controls, response, partial, cross))
    stream = cuda.CUstream(rt.current_stream().cuda_stream)
    native.joint_state(2, 6)(*args, stream)
    np.testing.assert_array_equal(diag.numpy(), 0)
    gpu_response, gpu_lam = response.numpy(), lam.numpy()
    p = rng.normal(size=(12, worlds)).astype(np.float32)
    actual, offdiagonal = partial.numpy(), cross.numpy()
    for w in range(worlds):
        for ji, j in enumerate(joints):
            C, q = reference_residual(j, poses[w].numpy())
            J, g = reference_derivatives(j, poses[w].numpy().astype(float), 1e-6)
            G = np.vstack([J, g])
            k = np.r_[np.full(12, j.stiffness), j.kp + j.kd * 120]
            force = np.r_[-gpu_lam[w, ji] - j.stiffness*C, -j.kp*q - j.kd*q*120]
            np.testing.assert_allclose(gpu_response[w, ji], force, rtol=3e-5, atol=0.02)
            H, f = G.T @ (k[:, None] * G), G.T @ force
            np.testing.assert_allclose(actual[w, 2*ji:2*ji+2, :6].ravel(), f, rtol=1e-4, atol=0.03)
            reconstructed = np.zeros((12, 12))
            for side in range(2):
                block = np.zeros((6, 6))
                block[np.triu_indices(6)] = actual[w, 2*ji+side, 6:]
                block += np.triu(block, 1).T
                reconstructed[6*side:6*side+6, 6*side:6*side+6] = block
            reconstructed[:6, 6:] = offdiagonal[w, ji]
            reconstructed[6:, :6] = offdiagonal[w, ji].T
            np.testing.assert_allclose(reconstructed, H, rtol=1e-4, atol=0.03)
            np.testing.assert_allclose(reconstructed @ p[:, w], H @ p[:, w], rtol=1e-4, atol=0.03)
    native.joint_state(1, 6)(*args, stream)
    native.joint_state(3, 6)(*args, stream)
    native.joint_state(4, 6)(*args, stream)
    np.testing.assert_array_equal(diag.numpy(), 0)
    for w in range(worlds):
        for ji, j in enumerate(joints):
            C = reference_residual(j, poses[w].numpy())[0]
            np.testing.assert_allclose(error.numpy()[w, ji], C, rtol=3e-5, atol=2e-7)
            np.testing.assert_allclose(lam.numpy()[w, ji], gpu_lam[w, ji] * j.warmstart + j.stiffness*C,
                                       rtol=3e-5, atol=0.02)
    return dict(worlds=worlds, kinds=[j.kind for j in joints], rhs_hessian_action=True)
