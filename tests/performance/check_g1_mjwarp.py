"""Same-URDF G1 joint dynamics: maximal AL vs MuJoCo CPU and MJWarp graph."""

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "src")
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.common import runtime as gpu
from vertex_lab.model.body_model import rotation
from vertex_lab.model.joints import JointModel
from vertex_lab.model.robot import load_urdf
from vertex_lab.solver.runtime import Simulation


def model_inputs(source, output, dt, speed):
    root = ET.parse(source).getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for node in link.findall(tag):
                link.remove(node)
    for joint in root.findall("joint"):
        for node in joint.findall("dynamics"):
            joint.remove(node)
    for node in root.findall("mujoco"):
        root.remove(node)
    extension = ET.SubElement(root, "mujoco")
    ET.SubElement(extension, "compiler", fusestatic="false")
    path = output / "g1-inertial.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"))
    robot = load_urdf(path, self_collision=False)
    reference = mujoco.MjModel.from_xml_path(str(path.resolve()))
    reference.opt.timestep = dt
    reference.opt.gravity[:] = 0
    reference.opt.disableflags |= int(
        mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
    )
    reference.dof_damping[:] = 0
    reference.dof_frictionloss[:] = 0
    reference.dof_armature[:] = 0
    data = mujoco.MjData(reference)
    data.qvel[:] = speed * np.sin(np.arange(reference.nv) + 1)
    mujoco.mj_forward(reference, data)
    for body in robot.bodies:
        bid = reference.body(body.name).id
        # Keep fixed links in MuJoCo: its default fusion changes the inertia of
        # this URDF. Independently sum the original fixed cluster for the oracle.
        members = [
            i
            for i in range(1, reference.nbody)
            if robot.body_ids.get(reference.body(i).name) == robot.body_ids[body.name]
        ]
        mass = sum(reference.body_mass[i] for i in members)
        center = sum(reference.body_mass[i] * data.xipos[i] for i in members) / mass
        inertia = np.zeros((3, 3))
        for i in members:
            r = data.xipos[i] - center
            R = data.ximat[i].reshape(3, 3)
            inertia += R @ np.diag(reference.body_inertia[i]) @ R.T
            inertia += reference.body_mass[i] * (
                np.dot(r, r) * np.eye(3) - np.outer(r, r)
            )
        np.testing.assert_allclose(
            body.translation,
            center,
            rtol=0,
            atol=1e-7,
            err_msg=f"Merged COM mismatch: {body.name}",
        )
        body_rotation = rotation(body.quaternion)
        np.testing.assert_allclose(
            body_rotation @ body.inertia @ body_rotation.T,
            inertia,
            rtol=1e-5,
            atol=1e-9,
            err_msg=f"Merged inertia mismatch: {body.name}",
        )
        linear, angular = np.zeros((3, reference.nv)), np.zeros((3, reference.nv))
        mujoco.mj_jac(reference, data, linear, angular, center, bid)
        body.velocity = (linear @ data.qvel).astype(np.float32)
        body.angular_velocity = (angular @ data.qvel).astype(np.float32)
        np.testing.assert_allclose(body.mass, mass, rtol=1e-6)
    pose = np.array([np.r_[b.translation, b.quaternion] for b in robot.bodies])
    for joint in robot.joints:
        c, jacobian, _, drive = JointModel.joint_geometry(joint, pose)
        velocity = np.zeros(12)
        for side, body_id in enumerate((joint.parent, joint.child)):
            if body_id >= 0:
                body = robot.bodies[body_id]
                velocity[6 * side : 6 * side + 6] = np.r_[
                    body.velocity, body.angular_velocity
                ]
        np.testing.assert_allclose(c, 0, atol=1e-7)
        np.testing.assert_allclose(jacobian @ velocity, 0, atol=1e-5)
        address = reference.joint(joint.name).dofadr[0]
        np.testing.assert_allclose(
            drive @ velocity, data.qvel[address], rtol=1e-5, atol=1e-5
        )
    order = [reference.joint(j.name).qposadr[0] for j in robot.joints]
    return robot.to_model(), reference, data, order


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=2)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--outer", type=int, default=20)
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--surface-probe", action="store_true")
    ap.add_argument("--concurrent", action="store_true")
    ap.add_argument("--joint-stiffness", type=float, default=1e7)
    ap.add_argument("--joint-warmstart", type=float, default=0.95)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    model, reference, initial, order = model_inputs(a.urdf, a.output, a.dt, a.speed)
    for joint in model.joints:
        joint.stiffness = a.joint_stiffness
        joint.warmstart = a.joint_warmstart
    if a.surface_probe:
        # Diagnostic inertial-equivalent model; contact is disabled.
        import trimesh

        from vertex_lab.model.scene import Model

        shape = trimesh.creation.box(extents=[0.001] * 3)
        for body in model.bodies:
            body.points = np.asarray(shape.vertices, np.float32)
            body.triangles = np.asarray(shape.faces, np.int32)
        model = Model.mesh([], bodies=model.bodies).with_joints(model.joints)
        model.contact.self_contact = False
    cpu = mujoco.MjData(reference)
    cpu.qpos[:], cpu.qvel[:] = initial.qpos, initial.qvel
    euler_q = [cpu.qpos[order].copy()]
    for _ in range(a.frames):
        mujoco.mj_step(reference, cpu)
        euler_q.append(cpu.qpos[order].copy())
    # The GPU implementation's Euler integrator is a timing peer, not a
    # high-speed accuracy oracle. Refine RK4 independently at the same output times.
    reference.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    reference.opt.timestep = a.dt / 10
    cpu = mujoco.MjData(reference)
    cpu.qpos[:], cpu.qvel[:] = initial.qpos, initial.qvel
    reference_q = [cpu.qpos[order].copy()]
    for _ in range(a.frames):
        for _ in range(10):
            mujoco.mj_step(reference, cpu)
        reference_q.append(cpu.qpos[order].copy())
    reference.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    reference.opt.timestep = a.dt
    sim = Simulation(
        [model.clone() for _ in range(a.worlds)],
        dt=a.dt,
        sweeps=a.outer,
        gravity=(0, 0, 0),
        solver_options=SolverSettings(inner=a.inner, residual_forwarding=not a.no_rf),
        batch_execution="concurrent" if a.concurrent else "serial",
    )
    run = sim.capture_run(record=a.frames if a.worlds == 1 else 0)
    gpu.synchronize()
    start = time.perf_counter()
    run.launch(a.frames)
    gpu.synchronize()
    vertex_ms = (time.perf_counter() - start) * 1000 / a.frames
    status = run.result()
    error, displacement_error, angle_error = [], [], []
    for world in sim.worlds:
        pose = world.body_pose.numpy()
        values = world.joint_state.numpy()[:, 0]
        error.append(float(abs(values - reference_q[-1]).max()))
        for joint in model.joints:
            c, _, _, _ = JointModel.joint_geometry(joint, pose)
            displacement_error.append(float(abs(c[:3]).max()))
            angle_error.append(float(abs(c[3:]).max()) / joint.length_scale)
    if run.records:
        recording = run.records[0]
        recorded = {
            "positions": recording.positions.numpy(),
            "poses": recording.poses.numpy(),
            "controls": recording.controls.numpy(),
            "joint_states": recording.joint_states.numpy(),
            "joint_errors": recording.joint_errors.numpy(),
            "body_loads": recording.body_loads.numpy(),
            "body_forces": recording.body_forces.numpy(),
            "body_contacts": recording.body_contacts.numpy(),
            "plane_load": recording.plane_load.numpy(),
        }
        np.savez_compressed(a.output / "vertex.npz", **recorded)
    wp.init()
    mw = mjw.put_model(reference)
    dw = mjw.put_data(reference, initial, nworld=a.worlds, nconmax=1, njmax=1)
    # Compile before capture; restore the same initial state afterward.
    mjw.step(mw, dw)
    wp.synchronize()
    dw = mjw.put_data(reference, initial, nworld=a.worlds, nconmax=1, njmax=1)
    with wp.ScopedCapture() as capture:
        for _ in range(a.frames):
            mjw.step(mw, dw)
    wp.synchronize()
    start = time.perf_counter()
    wp.capture_launch(capture.graph)
    wp.synchronize()
    warp_ms = (time.perf_counter() - start) * 1000 / a.frames
    warp_q = dw.qpos.numpy()
    warp_error = float(abs(warp_q[0, order] - reference_q[-1]).max())
    result = dict(
        worlds=a.worlds,
        execution="concurrent" if a.concurrent else "serial",
        outer=a.outer,
        inner=a.inner,
        rf=not a.no_rf,
        joint_stiffness=a.joint_stiffness,
        joint_warmstart=a.joint_warmstart,
        equivalent_inertia_verified=True,
        reference_fixed_link_fusion=False,
        surface_probe=a.surface_probe,
        bodies=len(model.bodies),
        joints=len(model.joints),
        vertex_dofs=6 * len(model.bodies),
        minimal_dofs=reference.nv,
        dt=a.dt,
        initial_max_joint_speed_rad_s=float(abs(initial.qvel).max()),
        frames=a.frames,
        vertex_ms_per_frame=vertex_ms,
        mjwarp_ms_per_frame=warp_ms,
        status=status,
        max_joint_position_error_vs_reference_rad=max(error),
        max_accepted_joint_translation_error_m=max(displacement_error),
        max_accepted_joint_axis_error=max(angle_error),
        mjwarp_error_vs_reference_rad=warp_error,
        mjwarp_euler_cpu_difference_rad=float(
            abs(warp_q[0, order] - euler_q[-1]).max()
        ),
        reference_integrator="MuJoCo CPU RK4, ten substeps per output frame",
        scope="fixed base, no collisions, zero gravity, same URDF inertia, passive joints",
        timing="single GPU graph run including recording on VertexLab W1; no host stepping",
    )
    if run.records:
        result["max_recorded_joint_translation_error_m"] = float(
            abs(recorded["joint_errors"][..., :3]).max()
        )
        scales = np.array([joint.length_scale for joint in model.joints])
        result["max_recorded_joint_axis_error"] = float(
            (abs(recorded["joint_errors"][..., 3:]) / scales[None, :, None]).max()
        )
    np.savez_compressed(
        a.output / "reference.npz",
        q=np.array(reference_q),
        euler_q=np.array(euler_q),
        warp_q=warp_q,
    )
    (a.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
