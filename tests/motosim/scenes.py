"""Scenario-level ports of MotoSim examples; uses only VertexLab at runtime."""

from pathlib import Path
import json
import numpy as np
from vertex_lab.model import Model, ContactSettings
from vertex_lab.body_model import BodyModel
from vertex_lab.robot import load_urdf

ASSETS = Path(__file__).with_name("assets")
CASES = (
    "box_stacking",
    "two_gripper_grasping",
    "free_flyer_drop",
    "two_robot_contact",
    "cloth_sandwich",
    "cloth_ground_box",
)


def contact(radius, friction):
    return ContactSettings(
        radius=radius,
        margin=max(0.01, radius * 2),
        friction=friction,
        stiffness=1600,
        beta=1000,
        damping=0,
        capacity=4096,
        plane_friction=friction,
        plane_damping=0,
    )


def box(half, mass, position):
    # Source unit_box mesh retains the source winding/topology.
    import trimesh

    mesh = trimesh.load_mesh(ASSETS / "unit_box.obj", process=False)
    h = np.asarray(half)
    inertia = mass / 3 * (np.dot(h, h) - h * h)
    return BodyModel(
        np.asarray(mesh.vertices) * 2 * h,
        np.asarray(mesh.faces),
        mass,
        np.diag(inertia),
        translation=position,
    )


def targets(time):
    keys = [
        (0, (0.016, -0.0125, 0.0125)),
        (0.15, (0.016, -0.0125, 0.0125)),
        (0.5, (0.0144, -0.0125, 0.0125)),
        (0.7, (0.0144, -0.0125, 0.0125)),
        (1.65, (0.0144, -0.0054, 0.0054)),
        (2.0, (0.0144, -0.0054, 0.0054)),
        (3.3, (0.08, -0.0054, 0.0054)),
    ]
    if time <= 0:
        return np.array(keys[0][1])
    for (t0, q0), (t1, q1) in zip(keys, keys[1:]):
        if time <= t1:
            a = np.clip((time - t0) / (t1 - t0), 0, 1)
            a = a * a * (3 - 2 * a)
            return (1 - a) * np.array(q0) + a * np.array(q1)
    return np.array(keys[-1][1])


def build(case):
    differences = dict(
        solver="VertexLab dual-state PCG+RF+DAT, not MotoSim CCD",
        contact="radius=source contact_offset; AL stiffness=1600, beta=1000; source penalty is not equivalent",
        contact_damping="0 by user instruction; MotoSim uses nonzero damping",
        joint_limits="disabled by user instruction",
    )
    metadata = dict(
        case=case,
        differences=differences,
        outer=20,
        inner=10 if case in ("two_gripper_grasping", "cloth_sandwich") else 5,
        rf=True,
    )
    if case == "box_stacking":
        m = Model.mesh(
            [],
            bodies=[
                box((0.02, 0.02, 0.01), 1, (0, 0, z)) for z in (0.012, 0.035, 0.058)
            ],
            planes=[(0, 0, 1, 0)],
            contact=contact(0.0005, 0.6),
            name=case,
        )
        metadata.update(dt=0.01, frames=40, source="three_box_stack.py")
    elif case in ("free_flyer_drop", "two_robot_contact"):
        both = case == "two_robot_contact"
        positions = [(-0.35, 0, 0), (0.35, 0, 0)] if both else [(0, 0, 0.8)]
        bodies = []
        for i, p in enumerate(positions):
            r = load_urdf(ASSETS / "free_box.urdf", fixed_base=False, position=p)
            if both:
                r.bodies[0].velocity[0] = 1 if i == 0 else -1
            bodies += r.bodies
        m = Model.mesh(
            [],
            bodies=bodies,
            planes=[] if both else [(0, 0, 1, 0)],
            contact=contact(0.0002, 0.4 if not both else 0),
            name=case,
        )
        metadata.update(
            dt=1 / 240,
            frames=120 if both else 240,
            source="two_robot_contact.py" if both else "free_flyer_robot_drop.py",
        )
    elif case in ("two_gripper_grasping", "cloth_sandwich", "cloth_ground_box"):
        grasp = case == "two_gripper_grasping"
        sandwich = case == "cloth_sandwich"
        q, faces, mass = cloth_mesh(
            (0.28, -0.025, 0.0005)
            if grasp
            else (-0.025, -0.025, 0.0195 if sandwich else 0.001)
        )
        E = 8e3 if sandwich else 1e5
        nu = 0.25
        h = 0.001
        if grasp:
            profile_path = (
                Path(__file__).resolve().parents[2]
                / "configs/grasp/high-stiffness-v1.json"
            )
            profile = json.loads(profile_path.read_text())
            cloth = profile["cloth"]
            scale = 0.5
            E = scale * cloth["membrane_modulus_N_per_m"] / h
            nu = cloth["poisson"]
            metadata["cloth_material_profile"] = dict(
                id=profile["id"],
                elastic_scale=scale,
                source_membrane_N_m=cloth["membrane_modulus_N_per_m"],
                source_bending_Nm=cloth["bending_rigidity_Nm"],
                membrane_N_m=E * h,
                damping="preserve scene zero material damping",
            )
        mu = E * h / (2 * (1 + nu))
        lam = E * h * nu / (1 - nu * nu)
        B = (
            scale * cloth["bending_rigidity_Nm"]
            if grasp
            else E * h**3 / (12 * (1 - nu * nu))
        )
        m = Model.mesh(
            q,
            faces,
            mass=mass,
            membrane=(mu, lam, 0),
            bending=(B, 0),
            planes=[(0, 0, 1, 0)],
            contact=contact(0.0005, 3.0 if grasp else (1.5 if sandwich else 0.4)),
            name=case,
        )
        m.contact.plane_friction = 0.4
        if grasp:
            m.contact.margin = 0.0005
        if case == "cloth_ground_box":
            # AL penalty, not the cloth's physical elastic stiffness.
            m.contact.stiffness = 100
            differences["contact"] = (
                "radius=source contact_offset; AL stiffness=100, beta=1000; "
                "source penalty is not equivalent"
            )
        map_plate_bending(m, B)
        if sandwich:
            # Physical near-contact retention, independent of DAT motion coverage.
            m.contact.margin = 0.0005
        differences.update(
            material="source shell -> VertexLab stable Neo-Hookean membrane (plane-stress Lame mapping) and dihedral bending; same E,h,nu and B; material damping omitted",
            friction="source geometric-mean cloth/body coefficient; VertexLab uniform non-plane friction, plane friction=0.4",
            self_collision="shared self-contact enabled; source cloth self-collision disabled",
        )
        metadata.update(
            dt=1 / 120 if grasp else (0.01 if sandwich else 1 / 480),
            frames=408 if grasp else (100 if sandwich else 120),
            source="cloth_gripper_lift.py"
            if grasp
            else (
                "cloth_between_two_boxes.py" if sandwich else "box_on_grounded_cloth.py"
            ),
            cloth_vertices=121,
            cloth_mass_kg=float(mass.sum()),
            E_Pa=E,
            thickness_m=h,
            bending_Nm=B,
            bending_mapping="native input B*L/(A0+A1); angle coefficient B*L**2/(A0+A1)",
        )
        # The swept broad phase can enumerate nearly every primitive pair on
        # these small folded sheets; bound the workspace without changing radius.
        m.contact.capacity = 262144
        if not grasp:
            bodies = (
                [
                    box((0.035, 0.035, 0.005), 5, (0, 0, 0.0055)),
                    box((0.0125, 0.0125, 0.0075), 0.01, (0.00125, 0.00125, 0.08)),
                ]
                if sandwich
                else [box((0.0125, 0.0125, 0.0075), 0.01, (0.00125, 0.00125, 0.02))]
            )
            m = m.with_bodies(bodies)
            metadata["gravity"] = (0, 0, -9.81)
            m.validate()
            return m, metadata
        bodies = []
        joints = []
        for offset in (-0.015, 0.015):
            r = load_urdf(
                ASSETS / "gripper_side_pinch.urdf",
                position=(offset, 0, 0),
                joint_positions=dict(zip(("lift", "left", "right"), targets(0))),
            )
            first = len(bodies)
            for local, j in enumerate(r.joints):
                if j.parent >= 0:
                    j.parent += first
                j.child += first
                j.target = float(targets(0)[local])
                j.kp = 12000 if local == 0 else 6000
                j.kd = 190 if local == 0 else 40
                j.effort = sum(b.mass for b in r.bodies) * 9.81 if local == 0 else 0
            bodies += r.bodies
            joints += r.joints
        m = m.with_bodies(bodies).with_joints(joints)
        differences.update(
            setup="supported cloth; positive 0.8mm commanded finger gap; 0.5mm physical margin; per-robot gravity compensation; revised approach/close/lift trajectory",
            material="single-gripper high-stiffness-v1 membrane and plate bending each scaled by 0.5; stable Neo-Hookean membrane with plane-stress Lame mapping; current mesh, mass, thickness and zero material damping preserved",
            friction="cloth/gripper geometric mean 3.0; VertexLab uses uniform non-plane friction, not per-material pairs",
            self_collision="VertexLab shared self-contact enabled; source cloth self-collision disabled",
        )
        metadata.update(
            setup=dict(
                id="supported-positive-gap-v1",
                initial_cloth_height_m=0.0005,
                initial_finger_bottom_m=0.0025,
                gather_finger_bottom_target_m=0.0009,
                closed_clearance_target_m=0.0008,
                physical_margin_m=0.0005,
                stage_times_s=[0, 0.15, 0.5, 0.7, 1.65, 2.0, 3.3, 3.4],
            ),
            dt=1 / 120,
            frames=408,
            source="cloth_gripper_lift.py",
            cloth_vertices=121,
            cloth_mass_kg=float(mass.sum()),
            E_Pa=E,
            thickness_m=h,
            bending_Nm=B,
        )
    else:
        raise ValueError(case)
    metadata["gravity"] = (0, 0, 0) if case == "two_robot_contact" else (0, 0, -9.81)
    m.validate()
    return m, metadata


def control(world, case, time):
    if case == "two_gripper_grasping":
        for robot in range(2):
            for j, value in enumerate(targets(time)):
                world.set_joint_control(robot * 3 + j, target=float(value))


def cloth_mesh(origin):
    n = 11
    spacing = 0.005
    q = np.array(
        [
            [origin[0] + i * spacing, origin[1] + j * spacing, origin[2]]
            for j in range(n)
            for i in range(n)
        ]
    )
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = a + 1
            d = a + n
            c = d + 1
            faces += [(a, b, d), (b, c, d)] if (j + i) & 1 else [(a, b, c), (a, c, d)]
    faces = np.array(faces)
    area = (
        np.linalg.norm(
            np.cross(q[faces[:, 1]] - q[faces[:, 0]], q[faces[:, 2]] - q[faces[:, 0]]),
            axis=1,
        )
        / 2
    )
    mass = np.zeros(len(q))
    for col in range(3):
        np.add.at(mass, faces[:, col], area * 0.16 / 3)
    return q, faces, mass


def map_plate_bending(model, modulus):
    """Map source plate modulus to the native length-weighted hinge law."""
    areas = {}
    for tri, area in zip(model.data["tri_indices"], model.data["tri_areas"]):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[a]), int(tri[b]))))
            areas[key] = areas.get(key, 0.0) + float(area)
    for index, (edge, length) in enumerate(
        zip(model.data["edge_indices"], model.data["edge_rest_length"])
    ):
        if edge[1] >= 0:
            model.data["edge_bending_properties"][index, 0] = (
                modulus * float(length) / areas[tuple(sorted(map(int, edge[2:])))]
            )
