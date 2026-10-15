# ruff: noqa: E402
"""Independent derivatives and actual GPU joint row/action oracles."""

import sys

sys.path[:0] = ["src"]
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import arguments_for
from vertex_lab.model.data import JointState
import json
from pathlib import Path
import numpy as np
from vertex_lab.common import runtime as rt
from scipy.spatial.transform import Rotation
from vertex_lab.model.joint_model import JointModel, joint_geometry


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


def main(state_factory=None):
    if state_factory is None:

        def state_factory(mode):
            return load_kernel("model.joint.joint_state_program", mode)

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
    for j in joints:
        C, J, q, g = joint_geometry(j, pose)
        finite = np.zeros_like(J)
        grad = np.zeros_like(g)
        for a in range(12):
            cp, _, qp, _ = joint_geometry(j, perturb(pose, a, 1e-6))
            cm, _, qm, _ = joint_geometry(j, perturb(pose, a, -1e-6))
            finite[:, a] = (cp - cm) / 2e-6
            grad[a] = (qp - qm) / 2e-6
        errors.append(float(max(abs(J - finite).max(), abs(g - grad).max())))
        assert errors[-1] < 1e-8, errors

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
    kernel = state_factory("prepare")
    owner = JointState(
        ids=ids,
        frames=frames,
        params=params,
        control=controls,
        values=state,
        multiplier=lam,
        cross=cross,
        response=response,
        error=error,
        partial=partial,
    )
    operands = dict(Pose=poses, F=F, Diagnostic=diag, Status=status, dt_offset=0)
    kernel(*arguments_for(kernel, owner, operands))
    assert not diag.numpy().any()
    p = rng.normal(size=(12, W)).astype(np.float32)
    gpu_response = response.numpy()
    gpu_lam = lam.numpy()
    references = []
    for wi in range(W):
        refs = []
        for ji, j in enumerate(joints):
            C, J, q, g = joint_geometry(j, poses[wi].numpy())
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
    for mode in ("begin", "dual", "commit"):
        kernel = state_factory(mode)
        kernel(*arguments_for(kernel, owner, operands))
    assert not diag.numpy().any()
    for wi in range(W):
        for ji, j in enumerate(joints):
            C = joint_geometry(j, poses[wi].numpy())[0]
            np.testing.assert_allclose(error.numpy()[wi, ji], C, rtol=3e-5, atol=2e-7)
            np.testing.assert_allclose(
                lam.numpy()[wi, ji],
                gpu_lam[wi, ji] * j.warmstart + j.stiffness * C,
                rtol=3e-5,
                atol=0.02,
            )
    result = dict(
        status="pass",
        derivative_max=max(errors),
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
