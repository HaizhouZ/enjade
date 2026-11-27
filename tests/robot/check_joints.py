# ruff: noqa: E402
"""Independent derivatives and actual GPU joint row/action oracles."""

import sys

sys.path[:0] = ["src"]
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.model.data import JointPhase
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import AssemblyData, IntegrationData
from vertex_lab.model.joint_state import JointAlgo
from vertex_lab.model.joints import JointModel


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


def main():
    rng = np.random.default_rng(73)
    pose = np.array(
        [[0.1, 0.2, 0.3, 1, 0, 0, 0], [-0.12, 0.15, 0.31, 1, 0, 0, 0]], float
    )
    for b in range(2):
        pose[b, 3:] = Rotation.from_rotvec(rng.normal(size=3) * 0.2).as_quat()[
            [3, 0, 1, 2]
        ]
    joints = [
        JointModel(
            0,
            1,
            kind=k,
            parent_position=[0.02, -0.01, 0.03],
            child_position=[-0.01, 0.03, 0.02],
            kp=3 if k in ("revolute", "prismatic") else 0,
            kd=0.1 if k in ("revolute", "prismatic") else 0,
        )
        for k in ("fixed", "revolute", "prismatic", "ball")
    ]
    errors = []
    host_errors = []
    for j in joints:
        host_c, host_j, host_q, host_g = j.joint_geometry(pose)
        ref_c, ref_q = reference_residual(j, pose)
        ref_j, ref_g = reference_derivatives(j, pose, 1e-6)
        wide_j, wide_g = reference_derivatives(j, pose, 1e-5)
        # The high-precision reference is independently differenced at two scales;
        # retain the original 1e-8 derivative-consistency requirement.
        errors.append(float(max(abs(ref_j - wide_j).max(), abs(ref_g - wide_g).max())))
        assert errors[-1] < 1e-8, errors
        host_error = max(abs(host_c - ref_c).max(), abs(host_j - ref_j).max(),
                         abs(host_q - ref_q), abs(host_g - ref_g).max())
        host_errors.append(float(host_error))
        # Host rotation rounds inputs and intermediate products to FP32; compare
        # it to the independent reference at four FP32 ulps of unit-scale data.
        scale = max(1.0, np.max(abs(ref_c)), np.max(abs(ref_j)), abs(ref_q), np.max(abs(ref_g)))
        assert host_error <= 4 * np.finfo(np.float32).eps * scale, host_errors

    def dev(x, dtype=rt.float32):
        return rt.tensor(np.asarray(x), dtype=dtype, device="cuda")

    n = len(joints)
    W = 2
    poses = dev(np.stack([pose, pose]))
    ids = dev([[j.parent, j.child, i] for i, j in enumerate(joints)], rt.int32)
    frames = dev(
        [
            [
                [
                    np.r_[j.parent_position, j.parent_quaternion],
                    np.r_[j.child_position, j.child_quaternion],
                ]
                for j in joints
            ]
        ]
        * W
    )
    params = dev([[[j.length_scale, j.stiffness, j.warmstart] for j in joints]] * W)
    controls = dev(
        [[[j.target, j.target_velocity, j.effort, j.kp, j.kd] for j in joints]] * W
    )
    state = dev(np.zeros((W, n, 3)))
    lam = dev(rng.normal(size=(W, n, 12)))
    cross = dev(np.zeros((W, n, 6, 6)))
    partial = dev(np.zeros((W, 2 * n, 27)))
    response = dev(np.zeros((W, n, 13)))
    error = dev(np.zeros((W, n, 12)))
    F = dev(np.full((W, 1), 1 / 120))
    diag = dev(np.zeros((W, 3)), rt.int32)
    status = diag.clone()
    owner = JointAlgo()
    owner.data.ids = ids
    owner.data.frames = frames
    owner.data.params = params
    owner.data.control = controls
    owner.data.values = state
    owner.data.multiplier = lam
    owner.data.cross = cross
    owner.data.response = response
    owner.data.error = error
    owner.data.partial = partial
    owner.rigid = RigidBodyStateData()
    owner.rigid.committed = owner.rigid.trial = owner.rigid.anchor = poses
    owner.integration = IntegrationData()
    owner.integration.integers = rt.zeros((W, 64), dtype=rt.int32)
    owner.integration.scalars = F
    owner.integration.status = status
    owner.assembly = AssemblyData()
    owner.assembly.diagnostic = diag
    owner.body_dofs = 6
    owner._call_state(JointPhase.PREPARE, diag)
    assert not diag.numpy().any()
    p = rng.normal(size=(12, W)).astype(np.float32)
    gpu_response = response.numpy()
    gpu_lam = lam.numpy()
    references = []
    for wi in range(W):
        refs = []
        for ji, j in enumerate(joints):
            C, q = reference_residual(j, poses[wi].numpy())
            J, g = reference_derivatives(j, poses[wi].numpy().astype(float), 1e-6)
            G = np.vstack([J, g])
            k = np.r_[np.full(12, j.stiffness), j.kp + j.kd * 120]
            force = np.r_[
                -gpu_lam[wi, ji] - j.stiffness * C, -j.kp * q - j.kd * q * 120
            ]
            np.testing.assert_allclose(
                gpu_response[wi, ji], force, rtol=3e-5, atol=0.02
            )
            refs.append((G.T @ (k[:, None] * G), G.T @ force))
        references.append(refs)
    actual, offdiagonal = partial.numpy(), cross.numpy()
    for wi in range(W):
        for ji, (H, f) in enumerate(references[wi]):
            reconstructed = np.zeros((12, 12))
            np.testing.assert_allclose(
                actual[wi, 2 * ji : 2 * ji + 2, :6].ravel(),
                f,
                rtol=1e-4,
                atol=0.03,
            )
            for side in range(2):
                block = np.zeros((6, 6))
                block[np.triu_indices(6)] = actual[wi, 2 * ji + side, 6:]
                block += np.triu(block, 1).T
                reconstructed[6 * side : 6 * side + 6, 6 * side : 6 * side + 6] = block
            reconstructed[:6, 6:] = offdiagonal[wi, ji]
            reconstructed[6:, :6] = offdiagonal[wi, ji].T
            np.testing.assert_allclose(reconstructed, H, rtol=1e-4, atol=0.03)
            np.testing.assert_allclose(
                reconstructed @ p[:, wi], H @ p[:, wi], rtol=1e-4, atol=0.03
            )
    for phase in (JointPhase.BEGIN, JointPhase.DUAL, JointPhase.COMMIT):
        owner._call_state(phase, diag)
    assert not diag.numpy().any()
    for wi in range(W):
        for ji, j in enumerate(joints):
            C = reference_residual(j, poses[wi].numpy())[0]
            np.testing.assert_allclose(error.numpy()[wi, ji], C, rtol=3e-5, atol=2e-7)
            np.testing.assert_allclose(
                lam.numpy()[wi, ji],
                gpu_lam[wi, ji] * j.warmstart + j.stiffness * C,
                rtol=3e-5,
                atol=0.02,
            )
    result = dict(
        status="pass",
        reference_step_consistency_max=max(errors),
        host_fp32_reference_max=max(host_errors),
        kinds=[j.kind for j in joints],
        worlds=W,
        gpu_rhs_diagonal_cross_action=True,
    )
    Path("results/robot-articulation").mkdir(parents=True, exist_ok=True)
    Path("results/robot-articulation/joint-oracle.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
