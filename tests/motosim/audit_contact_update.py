"""Read-only normal Schur/endpoint AL audit of an existing outer trace.

The Schur operator is a solve approximation, not the force Jacobian. No
alternative contact law or trajectory is installed by this diagnostic.
"""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import argparse
import json
from pathlib import Path

import numpy as np


def check_boundary(directory, frame):
    """Probe an observed crossing with the actual GPU response kernel."""
    import sys

    sys.path.insert(0, "src")
    from vertex_lab.common import runtime as rt

    trace = np.load(directory / f"dual-impact-frame{frame}.npz")
    meta = json.loads((directory / "run.json").read_text())
    chosen = None
    for outer in range(1, meta["outer"] + 1):
        prefix = f"o{outer}_"
        ids, weights, data = (
            trace[prefix + "postAL_" + key] for key in ("ids", "weights", "data")
        )
        pre = trace[prefix + "preAL_state"]
        q0, q1 = (trace[prefix + key] for key in ("trial_before", "trial_after"))
        depth0 = evaluate(q0, ids, weights, data, pre)[0]
        depth1 = evaluate(q1, ids, weights, data, pre)[0]
        lam = np.sum(pre[:, :3] * data[:, 3:6], axis=1)
        jump = np.maximum(0, lam) - np.maximum(0, lam - pre[:, 3] * data[:, 14])
        jump *= (depth0 < 0) != (depth1 < 0)
        index = int(np.argmax(jump))
        if chosen is None or jump[index] > chosen[0]:
            chosen = (jump[index], outer, index, q0, ids, weights, data, pre)
    jump, outer, index, q, ids, weights, data, pre = chosen
    n, cap, ni = len(q), 1, 64

    def gpu(x, dtype=rt.float32):
        return rt.tensor(x, dtype=dtype, device="cuda").contiguous()

    integers = gpu(np.zeros((1, ni)), rt.int32)
    Q = gpu(q.reshape(1, -1))
    Data = gpu(data[index].reshape(1, 16, cap))
    State = gpu(np.concatenate((pre[index], data[index, 3:6], [1])).reshape(1, cap, 8))
    Response = gpu(np.zeros((1, 5, cap)))
    Mask = gpu(np.ones((1, cap, 1)), rt.uint32)
    Rows = gpu(np.zeros((1, cap)), rt.int32)
    Ids = gpu(ids[index].reshape(1, 4, cap), rt.int32)
    Weights = gpu(weights[index].reshape(1, 4, cap))
    Counts = gpu([[0, 1, 0]], rt.int32)
    episode = trace[f"o{outer}_preAL_episode"][index]
    State[:, :, 7] = float(episode)
    integers[:, Field.contact_count] = 1
    pose = gpu(np.zeros((1, 1, 7)))
    inputs = gpu(np.zeros((1, cap, 20)))
    kernel = bind(
        load_kernel("contact.contact_slots.slot_response_program", 128, False),
        scalars=(max(max(1, (n + 127) // 128), min((cap + 127) // 128, 128)),),
    )
    relative = (q[ids[index]] * weights[index, :, None]).sum(0)
    normal = data[index, 3:6]
    separation = float(relative @ normal)
    samples = []
    for depth in (-1e-7, -1e-8, 1e-8, 1e-7):
        Data[0, 15, 0] = separation + depth
        kernel(
            integers,
            Q,
            Data,
            Response,
            Mask,
            0,
            Rows,
            Ids,
            State,
            Weights,
            Counts,
            pose,
            inputs,
        )
        actual = Response.numpy()[0, :, 0]
        modified = data[index : index + 1].copy()
        modified[0, 15] = Data[0, 15, 0].item()
        expected = evaluate(
            q,
            ids[index : index + 1],
            weights[index : index + 1],
            modified,
            pre[index : index + 1],
        )
        np.testing.assert_allclose(
            actual[:3], expected[3][0] * episode, atol=2e-5, rtol=3e-4
        )
        samples.append(
            dict(
                requested_depth_m=depth,
                evaluated_depth_m=float(expected[0][0]),
                normal_force_N=float(actual[:3] @ normal),
            )
        )
    return dict(
        outer=outer,
        row=index,
        key=trace[f"o{outer}_postAL_keys"][index].tolist(),
        stiffness_N_m=float(pre[index, 3]),
        multiplier_normal_N=float(pre[index, :3] @ normal),
        alpha_C0_m=float(data[index, 14]),
        episode=float(episode),
        one_sided_force_jump_N=float(jump * episode),
        production_kernel_samples=samples,
    )


def evaluate(q, ids, weights, data, state):
    relative = np.sum(
        q[np.maximum(ids, 0)] * (weights * (ids >= 0))[:, :, None], axis=1
    )
    normal, lam, k = data[:, 3:6], state[:, :3], state[:, 3]
    depth = data[:, 15] - np.sum(relative * normal, axis=1)
    eff = np.where(depth < 0, depth, depth - data[:, 14])
    ln = np.sum(lam * normal, axis=1)
    fn = np.maximum(0, ln + k * eff)
    slip = relative - data[:, :3]
    tangent = lam - ln[:, None] * normal
    tangent -= k[:, None] * (slip - np.sum(normal * slip, axis=1)[:, None] * normal)
    tangent *= np.minimum(
        1, data[:, 12] * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
    )[:, None]
    return depth, eff, fn, fn[:, None] * normal + tangent, relative


def audit(directory, frame):
    trace = np.load(directory / f"dual-impact-frame{frame}.npz")
    meta = json.loads((directory / "run.json").read_text())
    model = np.load(directory / "model.npz")
    # The original trace already checked the GPU endpoint k law. Independently
    # verify multipliers, episode updates and normal block elimination here.
    original = json.loads((directory / f"dual-impact-frame{frame}.json").read_text())
    assert original["trajectory_bitwise_unchanged"]
    assert "vertex_body" in model
    rows = []
    for outer in range(1, meta["outer"] + 1):
        prefix = f"o{outer}_"
        ids, weights, data = (
            trace[prefix + "postAL_" + key] for key in ("ids", "weights", "data")
        )
        pre = trace[prefix + "preAL_state"]
        post = trace[prefix + "postAL_state"]
        gamma = trace[prefix + "preAL_episode"]
        after_gamma = trace[prefix + "postAL_episode"]
        q0, q1 = (trace[prefix + key] for key in ("trial_before", "trial_after"))
        depth0, eff0, p0, _, x0 = evaluate(q0, ids, weights, data, pre)
        depth1, eff1, p1, force1, x1 = evaluate(q1, ids, weights, data, pre)
        normal, k = data[:, 3:6], pre[:, 3]
        lam = np.sum(pre[:, :3] * normal, axis=1)
        d = (p0 > 0).astype(float)
        D = gamma / k
        B = -gamma[:, None] * d[:, None] * normal
        H = gamma[:, None, None] * k[:, None, None] * (1 - d[:, None, None])
        H = H * normal[:, :, None] * normal[:, None, :]
        b_dual = -gamma * (p0 - lam) / k
        primal_rhs = (gamma * d * lam)[:, None] * normal
        schur_rhs = primal_rhs + B * (b_dual / D)[:, None]
        schur_H = H + B[:, :, None] * B[:, None, :] / D[:, None, None]
        expected_H = (
            (gamma * k)[:, None, None] * normal[:, :, None] * normal[:, None, :]
        )
        expected_rhs = (gamma * p0)[:, None] * normal
        np.testing.assert_allclose(schur_H, expected_H, atol=1e-9, rtol=1e-12)
        np.testing.assert_allclose(schur_rhs, expected_rhs, atol=1e-12, rtol=1e-12)
        # Test both coupled equations using an arbitrary actual relative step.
        # This algebraic identity does not approximate body rotation as linear.
        dx = x1 - x0
        recovered = (np.sum(B * dx, axis=1) - b_dual) / D
        lhs = np.einsum("nij,nj->ni", H, dx) + B * recovered[:, None] - primal_rhs
        reduced = np.einsum("nij,nj->ni", schur_H, dx) - schur_rhs
        np.testing.assert_allclose(lhs, reduced, atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(post[:, :3], force1, atol=2e-4, rtol=3e-4)
        # Force projection is identical to the production law; normal AL
        # storage is NOT episode-weighted and has no extra damping term.
        actual_fn = np.sum(post[:, :3] * normal, axis=1)
        zero = p1 == 0
        assert np.max(np.linalg.norm(post[zero, :3], axis=1), initial=0) < 1e-6
        np.testing.assert_allclose(
            after_gamma,
            np.where(
                (depth1 >= -64 * np.finfo(np.float32).eps) | (p1 > 0), 1, gamma * 0.9
            ),
            atol=1e-7,
            rtol=2e-6,
        )
        crosses = (depth0 < 0) != (depth1 < 0)
        new_active = (p0 == 0) & (p1 > 0)
        # The real normal force jump at depth=0, including clipping on BOTH
        # sides, is not k*C0 whenever either side projects to zero.
        jump = np.maximum(0, lam) - np.maximum(0, lam - k * data[:, 14])
        rows.append(
            dict(
                outer=outer,
                pairs=len(ids),
                zero_force_before=int(np.sum(p0 == 0)),
                zero_force_after=int(np.sum(zero)),
                newly_active=int(np.sum(new_active)),
                deactivated=int(np.sum((p0 > 0) & zero)),
                endpoint_AL_force_max_error_N=float(
                    np.max(abs(post[:, :3] - force1), initial=0)
                ),
                endpoint_AL_normal_max_error_N=float(
                    np.max(abs(actual_fn - p1), initial=0)
                ),
                endpoint_k_max_error_N_m=original["rows"][outer - 1][
                    "AL_formula_max_abs_k_N_m"
                ],
                inactive_force_max_N=float(
                    np.max(np.linalg.norm(post[zero, :3], axis=1), initial=0)
                ),
                new_active_max_force_N=float(np.max(p1[new_active], initial=0)),
                depth_branch_crossings=int(np.sum(crosses)),
                nonzero_force_jump_crossings=int(np.sum(crosses & (jump > 1e-10))),
                crossed_force_jump_max_N=float(np.max(jump[crosses], initial=0)),
                schur_rhs_max_error_N=float(
                    np.max(abs(schur_rhs - expected_rhs), initial=0)
                ),
                schur_matrix_max_error_N_m=float(
                    np.max(abs(schur_H - expected_H), initial=0)
                ),
                # Linear dual recovery differs upon active-set/C0 switches. The
                # reference implementation also reprojects at the accepted endpoint.
                projected_linear_dual_vs_endpoint_max_N=float(
                    np.max(abs(np.maximum(0, lam + recovered) - p1), initial=0)
                ),
                endpoint_normal_projection_consistent=True,
            )
        )
    return dict(
        directory=str(directory.resolve()),
        frame=frame,
        scope="Saved GPU endpoint AL versus FP64 oracle; rowwise normal Schur identity. Not a full nonlinear convergence or physical-motion certificate.",
        pairs_across_outers=sum(r["pairs"] for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--verify-boundary", action="store_true")
    args = parser.parse_args()
    result = audit(args.directory, args.frame)
    if args.verify_boundary:
        result["boundary_check"] = check_boundary(args.directory, args.frame)
    output = args.directory / f"contact-update-audit-frame{args.frame}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
