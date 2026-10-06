"""Independent force accounting of passive captured Franka closure snapshots."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from vertex_lab.model import Model
from vertex_lab.body_model import rotation
from vertex_lab.joint_model import joint_geometry


def analyze(path):
    model = Model.load(path / "model.npz")
    n = model.soft_vertex_count
    rows = []
    for filename in sorted(path.glob("audit-*.npz")):
        a = np.load(filename)
        frame = int(filename.stem.split("-")[-1])
        for outer in range(20):
            pose = a["pose"][outer, 0].astype(float)
            q = a["q"][outer, 0].astype(float)
            old = a["old_q"][outer, 0].astype(float)
            plane_force = np.zeros_like(q)
            plane_normal = np.zeros_like(q)
            normal_load = np.zeros(len(q))
            plane_k = np.zeros(len(q))
            for p, table in enumerate(a["plane_table"][outer, 0].astype(float)):
                normal = table[:3]
                state = a["plane_state"][outer, p, :, :, 0].astype(float)
                active = a["plane_active"][outer, p, :, 0] != 0
                depth = table[3] - q @ normal
                eff = np.where(
                    depth < 0,
                    depth,
                    depth - table[10] * a["plane_depth"][outer, p, :, 0],
                )
                slip = q - old
                oldn = state[:, :3] @ normal
                fn = np.maximum(0, oldn + state[:, 3] * eff) * active
                tangent = (
                    state[:, :3]
                    - oldn[:, None] * normal
                    - state[:, 3, None] * (slip - (slip @ normal)[:, None] * normal)
                )
                length = np.linalg.norm(tangent, axis=1)
                tangent *= np.minimum(1, table[8] * fn / np.maximum(length, 1e-30))[
                    :, None
                ]
                force = fn[:, None] * normal + tangent
                force += (-table[9] * np.minimum(slip @ normal, 0) * (fn > 0))[
                    :, None
                ] * normal
                plane_force += force
                plane_normal += fn[:, None] * normal
                normal_load += fn
                plane_k += state[:, 3] * (fn > 0)
            for ji, joint in enumerate(model.joints):
                if joint.kind != "prismatic":
                    continue
                bi = joint.child
                axis = (
                    rotation(pose[joint.parent, 3:]) @ rotation(joint.parent_quaternion)
                )[:, 2]
                lo, hi = a["ranges"][bi : bi + 2]
                verts = a["chunks"][lo:hi, 1]
                plane = plane_force[verts].sum(axis=0)
                normal = plane_normal[verts].sum(axis=0)
                contact = a["partial"][outer, 0, lo:hi, :3].astype(float).sum(axis=0)
                mesh = contact - plane
                jp = a["joint_partial"][outer, 0, 2 * ji + 1, :3].astype(float)
                drive = a["joint_response"][outer, 0, ji, 12] * a["joint_jacobian"][
                    outer, 0, ji, 12, 6:9
                ].astype(float)
                eq = jp - drive
                inertia = (
                    model.bodies[bi].mass
                    * 120**2
                    * (a["inertia"][outer, 0, bi, :3].astype(float) - pose[bi, :3])
                )
                rhs = a["rhs"][outer, n + 2 * bi, :, 0].astype(float)
                residual = a["residual"][outer, n + 2 * bi, :, 0].astype(float)
                displacement = a["displacement"][outer, n + 2 * bi, :, 0].astype(float)
                row = dict(
                    frame=frame,
                    outer=outer,
                    body=bi,
                    coordinate_mm=joint_geometry(joint, pose)[2] * 1000,
                    drive_N=float(drive @ axis),
                    joint_constraint_N=float(eq @ axis),
                    plane_N=float(plane @ axis),
                    plane_friction_N=float((plane - normal) @ axis),
                    mesh_N=float(mesh @ axis),
                    inertia_N=float(inertia @ axis),
                    rhs_N=float(rhs @ axis),
                    residual_N=float(residual @ axis),
                    displacement_mm=float(displacement @ axis * 1000),
                    plane_normal_N=float(normal_load[verts].sum()),
                    plane_k_N_m=float(plane_k[verts].sum()),
                    min_vertex_z_mm=float(q[verts, 2].min() * 1000),
                    balance_error_N=float(np.linalg.norm(inertia + jp + contact - rhs)),
                    dat_factor=float(a["dat_factor"][outer + 1, 0, bi]),
                )
                if "dat_plane_cap" in a:
                    row["dat_plane_cap"] = float(a["dat_plane_cap"][outer + 1, 0, bi])
                if outer == 19 and "SlotIds" in a:
                    live = a["SlotRows"][0, : int(a["ContactCounts"][0, 1])]
                    ids = a["SlotIds"][0][:, live].T
                    owners = np.where(ids >= 0, a["owners"][np.maximum(ids, 0)], -2)
                    weights = a["SlotWeights"][0][:, live].T
                    normals = a["ContactNormals"][0][:, live].T.astype(float)
                    forces = a["ContactResponse"][0, :3][:, live].T.astype(float)
                    weight = np.sum(weights * (owners == bi), axis=1)
                    fn = np.sum(forces * normals, axis=1)
                    normal_f = np.sum((weight * fn)[:, None] * normals, axis=0)
                    all_f = np.sum(weight[:, None] * forces, axis=0)
                    row.update(
                        mesh_normal_axis_N=float(normal_f @ axis),
                        mesh_friction_axis_N=float((all_f - normal_f) @ axis),
                        mesh_normal_xyz_N=normal_f.tolist(),
                        mesh_friction_xyz_N=(all_f - normal_f).tolist(),
                        mesh_accounting_error_N=float(np.linalg.norm(all_f - mesh)),
                    )
                rows.append(row)
    result = dict(
        sign="positive opens finger, negative closes finger; forces at pre-solve trial",
        maximum_force_accounting_error_N=max(x["balance_error_N"] for x in rows),
        rows=rows,
    )
    (path / "force-analysis.json").write_text(json.dumps(result, indent=2))
    print("maximum accounting error N", result["maximum_force_accounting_error_N"])
    for row in rows:
        if row["outer"] == 19 and row["frame"] in (
            96,
            120,
            144,
            180,
            181,
            185,
            190,
            205,
        ):
            print(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)
