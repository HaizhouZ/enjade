"""Dynamic seven-axis Franka Panda approaches, pinches and lifts an unpinned cloth.

Run from repository root. Only joint controls are written during simulation;
accepted body poses and cloth positions are exclusively solver outputs.
"""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from vertex_lab.model.robot import load_urdf
from vertex_lab.model.model import ContactSettings
from vertex_lab.model.cloth import rectangular_cloth_mesh
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.modeling import SceneBuilder
from vertex_lab.model.body_model import rotation
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg

ASSET = Path(__file__).with_name("assets") / "panda" / "panda.urdf"
MATERIAL_CONFIG = Path(__file__).resolve().parents[1] / "configs/franka/cloth.json"
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)] + [
    "panda_finger_joint1",
    "panda_finger_joint2",
]
WAIT = np.array(
    [
        -0.4046148994,
        -0.2072014970,
        -0.3932541483,
        -3.0662421034,
        -0.2910639685,
        2.8633120277,
        0.2755786322,
    ]
)
GRASP = np.array(
    [
        -0.6074050043825,
        0.2951506694354,
        -0.1340313141642,
        -2.9962063271216,
        -0.2591453932342,
        3.2938692363195,
        0.3059697191449,
    ]
)
LIFT = np.array(
    [
        -0.5437171940,
        -0.7740686066,
        0.0380785365,
        -2.9652669993,
        0.0327160075,
        2.1913076453,
        0.2498890569,
    ]
)
HOLD_BEGIN = 2.0
DURATION = 2.5


def targets(time):
    """Smooth approach, closure, preload, lift, then stationary hold."""
    keys = [
        (0.0, WAIT, 0.025),
        (0.2, WAIT, 0.025),
        (0.8, GRASP, 0.025),
        (1.2, GRASP, 0.0003),
        (1.5, GRASP, 0.0003),
        (HOLD_BEGIN, LIFT, 0.0003),
        (DURATION, LIFT, 0.0003),
    ]
    for (t0, arm0, f0), (t1, arm1, f1) in zip(keys, keys[1:]):
        if time <= t1:
            a = np.clip((time - t0) / (t1 - t0), 0.0, 1.0)
            a = a * a * (3 - 2 * a)
            return np.r_[(1 - a) * arm0 + a * arm1, np.repeat((1 - a) * f0 + a * f1, 2)]
    return np.r_[LIFT, 0.0003, 0.0003]


def build(grid=41, rest_exclusion=0.001, *, material=None):
    """All inputs SI; arm and finger masses/inertias come from the derived URDF."""
    robot = load_urdf(
        ASSET,
        joint_positions=dict(zip(JOINT_NAMES, targets(0))),
        stiffness=1e6,
    )
    q, tri = rectangular_cloth_mesh((0.20, -0.18025, 0.0005), n=grid, size=0.37)
    if material is None:
        material = ShellMaterial(**json.loads(MATERIAL_CONFIG.read_text())["material"])
    soft = (
        SceneBuilder()
        .add_shell_material("cloth", **material.to_dict())
        .add_mesh("cloth_mesh", q, tri)
        .add_shell_object("cloth", "cloth_mesh", "cloth")
        .add_plane("ground")
        .build(
            contact=ContactSettings(
                radius=0.0005,
                margin=0.001,
                friction=1.6,
                plane_friction=0.7,
                stiffness=1600,
                beta=1000,
                damping=0,
                plane_damping=0,
                rest_exclusion=rest_exclusion,
                capacity=0,
            ),
            name="franka_cloth",
        )
    )
    model = robot.to_model(soft)
    for i, joint in enumerate(model.joints):
        joint.target = float(targets(0)[i])
        joint.kp, joint.kd = (800.0, 40.0) if i < 7 else (1000.0, 18.8)
    model.validate()
    meta = dict(
        case="franka_cloth",
        grid=grid,
        rest_exclusion_m=rest_exclusion,
        cloth_vertices=len(q),
        cloth_size_m=0.37,
        cloth_mass_kg=float(soft.data["particle_mass"].astype(float).sum()),
        material=material.to_dict(),
        areal_density_kg_m2=material.areal_density,
        membrane_N_m=material.membrane_modulus,
        bending_Nm=material.bending_rigidity,
        bending_damping_time_s=material.bending_damping_time,
        membrane_damping_time_s=material.membrane_damping_time,
        poisson=material.poisson,
        finger_ids=[
            robot.body_ids["panda_leftfinger"],
            robot.body_ids["panda_rightfinger"],
        ],
        joint_names=JOINT_NAMES,
        body_ids=robot.body_ids,
        duration=DURATION,
        hold_begin=HOLD_BEGIN,
        urdf=str(ASSET),
        rf=True,
        limits=False,
        control="implicit joint PD + sampled gravity feedforward; independent fingers",
        source="MotoSim Panda collision asset and wait/grasp/lift IK targets; original 2.5s schedule, no task-space controller",
    )
    return model, meta


def gravity_efforts(model, pose):
    """Tree gravity feedforward from measured COMs and joint axes; not a solver."""
    children = {}
    for joint in model.joints:
        children.setdefault(joint.parent, []).append(joint.child)
    effort = []
    gravity = np.array([0.0, 0.0, -9.81])
    for joint in model.joints:
        if joint.parent < 0:
            R, t = np.eye(3), np.zeros(3)
        else:
            R, t = rotation(pose[joint.parent, 3:]), pose[joint.parent, :3]
        axis = (R @ rotation(joint.parent_quaternion))[:, 2]
        origin = t + R @ joint.parent_position
        stack = [joint.child]
        force = np.zeros(3)
        torque = np.zeros(3)
        while stack:
            body = stack.pop()
            f = model.bodies[body].mass * gravity
            force += f
            torque += np.cross(pose[body, :3] - origin, f)
            stack.extend(children.get(body, []))
        effort.append(-axis @ (force if joint.kind == "prismatic" else torque))
    return np.asarray(effort)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--grid", type=int, default=41)
    p.add_argument(
        "--material",
        type=Path,
        default=MATERIAL_CONFIG,
        help="Physical shell material JSON (see configs/franka/cloth.json)",
    )
    p.add_argument("--outer", type=int, default=20)
    p.add_argument("--inner", type=int, default=5)
    p.add_argument("--no-rf", action="store_true")
    p.add_argument(
        "--outer-atol",
        type=float,
        default=None,
        help="Optional absolute outer force tolerance in N; maximum budget stays fixed",
    )
    p.add_argument(
        "--outer-torque-atol",
        type=float,
        default=1e-5,
        help="Absolute body torque residual tolerance in Nm",
    )
    p.add_argument(
        "--outer-gap-atol",
        type=float,
        default=1e-5,
        help="Absolute AL/anchor tolerance in metres",
    )
    p.add_argument("--cache-capacity", type=int, default=0)
    p.add_argument("--cache-slack", type=float, default=0.001)
    p.add_argument("--rest-exclusion", type=float, default=0.001)
    p.add_argument("--dt", type=float, default=1 / 120)
    p.add_argument("--frames", type=int)
    a = p.parse_args()
    if (
        a.grid < 2
        or min(a.outer, a.inner) < 1
        or a.cache_capacity < 0
        or (a.frames is not None and a.frames < 1)
        or not np.isfinite(a.dt)
        or a.dt <= 0
        or not all(np.isfinite(v) and v >= 0 for v in (a.cache_slack, a.rest_exclusion))
    ):
        p.error(
            "Invalid mesh, iteration budget, time step, stiffness or cache settings"
        )
    config_bytes = a.material.read_bytes()
    material_config = json.loads(config_bytes)
    if material_config.get("schema_version") != 1:
        p.error("Expected shell material config schema_version=1")
    material = ShellMaterial(**material_config["material"])
    m, meta = build(a.grid, a.rest_exclusion, material=material)
    frames = a.frames or int(round(DURATION / a.dt))
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    meta.update(
        rf=not a.no_rf,
        dt=a.dt,
        outer=a.outer,
        inner=a.inner,
        frames=frames,
        cache_capacity=a.cache_capacity,
        cache_slack=a.cache_slack,
        material_config=material_config,
        material_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    m.save(out / "model.npz")
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    reference = np.array([targets(f * a.dt) for f in range(frames + 1)])
    np.savez_compressed(out / "motion.npz", joint_targets=reference)
    sim = Simulation(
        [m],
        dt=a.dt,
        sweeps=a.outer,
        cache_capacity=a.cache_capacity,
        cache_slack=a.cache_slack,
    )
    install_dual_state_local_pcg(
        sim,
        a.inner,
        residual_forwarding=not a.no_rf,
        outer_atol=a.outer_atol,
        outer_torque_atol=a.outer_torque_atol,
        outer_gap_atol=a.outer_gap_atol,
    )
    sim.enable_graph()
    w = sim.worlds[0]
    n = m.soft_vertex_count
    patch = (abs(m.rest[:n, 0] - 0.22) < 0.016) & (abs(m.rest[:n, 1] + 0.17525) < 0.02)
    edges = m.data["edge_indices"][:, 2:4]
    rest_length = np.linalg.norm(m.rest[edges[:, 0]] - m.rest[edges[:, 1]], axis=1)
    poses = [w.body_pose.cpu().numpy().copy()]
    positions = [w.positions()]
    rows = []
    controls = []
    error = None
    failed_frame = None
    for frame in range(1, frames + 1):
        efforts = gravity_efforts(m, poses[-1])
        for j in range(len(m.joints)):
            w.set_joint_control(
                j,
                target=reference[frame, j],
                velocity=(reference[frame, j] - reference[frame - 1, j]) / a.dt,
                effort=float(efforts[j]),
            )
        applied_control = w.joint_control.cpu().numpy().copy()
        try:
            sim.step()
        except RuntimeError as exc:
            error = str(exc)
            failed_frame = frame
            break
        controls.append(applied_control)
        q = w.positions()
        pose = w.body_pose.cpu().numpy().copy()
        positions.append(q)
        poses.append(pose)
        snap = w.contact_snapshot()
        # Analytic shape keys occupy a separate feature namespace; routing
        # corners identify coupled contacts independently of that encoding.
        mask = np.count_nonzero(snap["weights"], axis=1) > 1
        ids = snap["ids"][mask]
        owners = np.where(ids >= 0, m.data["vertex_body"][np.maximum(ids, 0)], -2)
        normal_load = np.maximum(
            0, np.einsum("ij,ij->i", snap["lam"][mask], snap["normals"][mask])
        )
        finger_load = []
        finger_contacts = []
        finger_clamp = []
        for b in meta["finger_ids"]:
            hit = np.any(owners == b, axis=1) & np.any(owners == -1, axis=1)
            finger_load.append(float(normal_load[hit].sum()))
            finger_contacts.append(int(np.sum(hit & (normal_load > 1e-6))))
            joint = m.joints[7 + len(finger_clamp)]
            axis = (
                rotation(pose[joint.parent, 3:]) @ rotation(joint.parent_quaternion)
            )[:, 2]
            weights = np.sum(snap["weights"][mask] * (owners == b), axis=1)
            normal_force = np.sum(
                (weights[hit] * normal_load[hit])[:, None] * snap["normals"][mask][hit],
                axis=0,
            )
            finger_clamp.append(float(normal_force @ axis))
        joints = w.joint_snapshot()
        strain = (
            np.linalg.norm(q[edges[:, 0]] - q[edges[:, 1]], axis=1) / rest_length - 1
        )
        velocity = (q[:n] - positions[-2][:n]) / a.dt
        plane = np.count_nonzero(snap["weights"], axis=1) == 1
        plane_soft = plane & (snap["ids"][:, 0] < n)
        plane_load = np.maximum(
            0,
            np.einsum("ij,ij->i", snap["lam"][plane_soft], snap["normals"][plane_soft]),
        )
        row = dict(
            cloth_speed_rms_m_s=float(np.sqrt(np.mean(np.sum(velocity**2, axis=1)))),
            cloth_speed_max_m_s=float(np.linalg.norm(velocity, axis=1).max()),
            cloth_kinetic_energy_J=float(
                np.sum(m.data["particle_mass"][:n] * np.sum(velocity**2, axis=1)) / 2
            ),
            plane_cloth_load_N=float(plane_load.sum()),
            frame=frame,
            time=frame * a.dt,
            patch_height_mm=float(q[:n][patch, 2].mean() * 1000),
            cloth_min_z_mm=float(q[:n, 2].min() * 1000),
            cloth_center_z_mm=float(q[:n, 2].mean() * 1000),
            max_edge_strain=float(abs(strain).max()),
            min_edge_strain=float(strain.min()),
            max_tensile_strain=float(strain.max()),
            p99_absolute_edge_strain=float(np.quantile(abs(strain), 0.99)),
            finger_load_N=finger_load,
            finger_outward_normal_N=finger_clamp,
            finger_center_error_mm=float(
                abs(joints["state"][7, 0] - joints["state"][8, 0]) * 500
            ),
            loaded_contacts=finger_contacts,
            joint_anchor_error_mm=float(abs(joints["anchor_residual"]).max() * 1000),
            joint_coordinates=joints["state"][:, 0].tolist(),
            arm_target_error_rad=float(
                abs(joints["state"][:7, 0] - reference[frame, :7]).max()
            ),
        )
        rows.append(row)
        if frame % 30 == 0 or frame == frames:
            print(row, flush=True)
    np.savez_compressed(
        out / "trajectory.npz", q=positions, pose=poses, control=controls, dt=a.dt
    )
    hold = [r for r in rows if r["time"] >= HOLD_BEGIN]
    checks = dict(
        full_duration=error is None
        and len(rows) == frames
        and frames * a.dt >= DURATION,
        finite=bool(np.isfinite(positions).all() and np.isfinite(poses).all()),
        no_ground_penetration=bool(np.asarray(positions)[:, :, 2].min() >= -2e-5),
        lifted=bool(hold) and all(r["patch_height_mm"] > 50 for r in hold),
        both_fingers_loaded=bool(hold)
        and all(min(r["finger_load_N"]) > 1e-3 for r in hold),
        startup_rest=max(
            (r["cloth_speed_max_m_s"] for r in rows if r["time"] <= 0.2),
            default=float("inf"),
        )
        < 0.001,
        opposed_grip=bool(hold)
        and all(min(r["finger_outward_normal_N"]) > 0.01 for r in hold),
        centered_grip=bool(hold)
        and all(r["finger_center_error_mm"] < 1.0 for r in hold),
        joints=max((r["joint_anchor_error_mm"] for r in rows), default=float("inf"))
        < 1,
        cloth_strain=max((r["max_edge_strain"] for r in rows), default=float("inf"))
        < 0.25,
    )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        error=error,
        failed_frame=failed_frame,
        frames=len(rows),
        rows=rows,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
