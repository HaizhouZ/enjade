"""Joint-space second-fold planner shared by the Franka demo and replay."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vertex_lab.common.runtime import Tensor
from vertex_lab.model.body_model import rotation


def fk(model, angles):
    poses = {0: (rotation(model.bodies[0].quaternion), model.bodies[0].translation)}
    for joint, angle in zip(model.joints[:7], angles):
        rp, tp = poses[joint.parent]
        rc = (
            rp
            @ rotation(joint.parent_quaternion)
            @ Rotation.from_rotvec([0, 0, angle]).as_matrix()
            @ rotation(joint.child_quaternion).T
        )
        tc = tp + rp @ joint.parent_position - rc @ joint.child_position
        poses[joint.child] = (rc, tc)
    return poses[model.joints[6].child]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def grasp_offset(model, hand_rotation, patch):
    """Center the patch between the pads and insert to finger-plane clearance."""
    hand = model.bodies[7]
    pads = []
    fingers = []
    for index in (8, 9):
        body, joint = model.bodies[index], model.joints[index - 1]
        parent = model.bodies[joint.parent]
        closing = -(rotation(parent.quaternion) @ rotation(joint.parent_quaternion))[
            :, 2
        ]
        closing /= np.linalg.norm(closing)
        points = body.points @ rotation(body.quaternion).T + body.translation
        fingers.append((points - hand.translation) @ rotation(hand.quaternion))
        triangles = points[body.triangles]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        areas = np.linalg.norm(normals, axis=1)
        centers = triangles.mean(axis=1)
        facing = np.isclose((normals / areas[:, None]) @ closing, 1.0)
        depth = centers @ closing
        pad = facing & np.isclose(depth, depth[facing].max(), atol=1e-7, rtol=0)
        center = np.average(centers[pad], axis=0, weights=areas[pad])
        pads.append((center - hand.translation) @ rotation(hand.quaternion))
    center = patch.mean(axis=0)
    local = (patch - center) @ hand_rotation
    midpoint = (local.min(axis=0) + local.max(axis=0)) / 2
    offset = hand_rotation @ (midpoint - np.mean(pads, axis=0))
    approach = hand_rotation[:, 2]
    depth = float("inf")
    points = np.concatenate(fingers) @ hand_rotation.T + center + offset
    radius = model.contact.plane_radius
    if radius < 0:
        radius = model.contact.radius
    planes = model.planes.numpy() if isinstance(model.planes, Tensor) else model.planes
    for plane in planes:
        closing = -float(plane[:3] @ approach)
        if closing > 0:
            clearance = np.min(points @ plane[:3]) - plane[3] - radius
            depth = min(depth, clearance / closing)
    if not np.isfinite(depth):
        raise ValueError("Second grasp requires a plane opposing the approach")
    return offset + depth * approach


def second_fold(model, q, reference, hand_targets, r0):
    """Plan from accepted cloth patches; return joint targets, never edited poses."""
    rest = model.rest.numpy() if isinstance(model.rest, Tensor) else model.rest
    rest = rest[: model.soft_vertex_count]
    moving = (abs(rest[:, 0] - 0.55) < 0.016) & (abs(rest[:, 1] + 0.17525) < 0.02)
    receiving = (abs(rest[:, 0] - 0.22) < 0.016) & (abs(rest[:, 1] - 0.17525) < 0.02)
    if not all(mask.any() for mask in (moving, receiving)):
        raise ValueError("Cloth resolution must sample both second-fold patches")
    source = q[: len(rest)][moving].mean(0).astype(float)
    destination = q[: len(rest)][receiving].mean(0).astype(float)
    tool_offset = grasp_offset(model, r0, q[: len(rest)][moving].astype(float))
    grab = source + tool_offset
    end = destination + tool_offset
    travel = end - grab
    radius = np.linalg.norm(travel[:2]) / 2
    start = np.array(hand_targets[600])
    hover = grab.copy()
    hover[2] = max(start[2], grab[2] + 0.14)
    angles = reference[600, :7].copy()
    errors = []
    for frame in range(601, len(reference)):
        t = frame / 120
        opening = 0.025
        if t <= 5.6:
            target = start + smooth((t - 5.0) / 0.6) * (hover - start)
        elif t <= 6.2:
            target = hover + smooth((t - 5.6) / 0.6) * (grab - hover)
        elif t <= 7.0:
            target = grab.copy()
            opening = 0.025 + (0.0003 - 0.025) * smooth((t - 6.2) / 0.5)
        else:
            theta = np.pi * smooth((t - 7.0) / 2.0)
            target = grab + (1 - np.cos(theta)) * travel / 2
            target[2] += 0.8 * radius * np.sin(theta) + 0.02 * smooth((t - 8.5) / 0.5)
            target[2] += 0.16 * smooth((t - 9.3) / 0.5)
            opening = 0.0003 + (0.025 - 0.0003) * smooth((t - 9.0) / 0.3)

        def residual(joints):
            r, v = fk(model, joints)
            return np.r_[v - target, 0.1 * Rotation.from_matrix(r0.T @ r).as_rotvec()]

        fit = least_squares(
            residual, angles, gtol=1e-11, ftol=1e-11, xtol=1e-11, max_nfev=80
        )
        angles = fit.x
        errors.append(float(np.linalg.norm(residual(angles))))
        reference[frame] = np.r_[angles, opening, opening]
        hand_targets[frame] = target
    if max(errors, default=0) >= 1e-6:
        raise RuntimeError(f"Second fold IK unreachable: {max(errors)}")
    return dict(
        source_patch_m=source.tolist(),
        destination_patch_m=destination.tolist(),
        grasp_hand_target_m=grab.tolist(),
        release_s=9.0,
        ik_max_error=max(errors, default=0),
        moving_vertex_ids=np.flatnonzero(moving).tolist(),
        receiving_vertex_ids=np.flatnonzero(receiving).tolist(),
    )
