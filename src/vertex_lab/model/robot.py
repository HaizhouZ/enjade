"""URDF tree loading; fixed links are physically merged, moving joints stay dynamic.

URDF limits are deliberately not enforced. No IK or trajectory planner is implied.
Requires the optional `robot` dependency for collision mesh loading/tessellation.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.joint_model import JointModel
from vertex_lab.model.model import Model


@dataclass
class RobotModel:
    bodies: list
    joints: list
    body_ids: dict
    joint_ids: dict
    name: str
    self_collision: bool = True

    def to_model(self, soft=None):
        """Attach to a soft scene; all outputs own independent model inputs."""
        if soft is None:
            model = Model.mesh([], bodies=self.bodies, name=self.name)
        else:
            if soft.length_unit != "m":
                raise ValueError(
                    "URDF inputs are metres; convert the complete model afterward"
                )
            model = soft.with_bodies(self.bodies)
        model = model.with_joints(self.joints)
        if not self.self_collision:
            from itertools import combinations

            model.data["excluded_body_pairs"] = np.asarray(
                list(combinations(range(len(self.bodies)), 2)), dtype=np.int32
            ).reshape(-1, 2)
        return model


def load_urdf(
    path,
    *,
    fixed_base=True,
    position=(0, 0, 0),
    quaternion=(1, 0, 0, 0),
    joint_positions=None,
    packages=None,
    stiffness=1e5,
    length_scale=0.1,
    analytic=False,
    self_collision=True,
):
    """Load collision geometry/inertia and passive joints, with explicit live drives."""
    import trimesh

    from vertex_lab.model.primitive import Primitive

    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError("Expected a URDF robot")
    if root.findall("transmission") or root.findall(".//mimic"):
        raise ValueError("URDF mimic/transmission coupling is not implemented")

    def vector(text, default):
        value = (
            np.asarray(default, float)
            if text is None
            else np.array([float(v) for v in text.split()])
        )
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("Invalid URDF vector")
        return value

    def origin(node):
        if node is None:
            return np.eye(4)
        p = vector(node.get("xyz"), [0, 0, 0])
        rpy = vector(node.get("rpy"), [0, 0, 0])
        out = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
        out[:3, 3] = p
        return out

    def positive(value):
        if not np.isfinite(value).all() or np.any(np.asarray(value) <= 0):
            raise ValueError("Collision dimensions must be positive and finite")
        return value

    def quat(R):
        matrix = np.eye(4)
        matrix[:3, :3] = R
        return trimesh.transformations.quaternion_from_matrix(matrix)

    def align(axis):
        z = axis / np.linalg.norm(axis)
        seed = np.eye(3)[np.argmin(abs(z))]
        x = np.cross(seed, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    links = {node.attrib["name"]: node for node in root.findall("link")}
    if not links or len(links) != len(root.findall("link")):
        raise ValueError("Missing/duplicate URDF links")
    specs = {}
    children = {name: [] for name in links}
    incoming = {}
    coordinates = dict(joint_positions or {})
    for node in root.findall("joint"):
        name = node.attrib["name"]
        kind = node.attrib["type"]
        if name in specs or kind not in (
            "fixed",
            "revolute",
            "continuous",
            "prismatic",
        ):
            raise ValueError("Unsupported/duplicate URDF joint")
        parent = node.find("parent").attrib["link"]
        child = node.find("child").attrib["link"]
        if parent not in links or child not in links or child in incoming:
            raise ValueError("URDF must be a tree of known links")
        axisnode = node.find("axis")
        axis = vector(
            None if axisnode is None or kind == "fixed" else axisnode.get("xyz"),
            [1, 0, 0],
        )
        if np.linalg.norm(axis) == 0:
            raise ValueError("Zero joint axis")
        axis /= np.linalg.norm(axis)
        value = float(coordinates.get(name, 0))
        if not np.isfinite(value) or (kind == "fixed" and value != 0):
            raise ValueError("Invalid initial joint coordinate")
        dynamics = node.find("dynamics")
        damping = 0.0
        if dynamics is not None:
            if float(dynamics.get("friction", "0")) != 0:
                raise ValueError("URDF dry joint friction is not implemented")
            damping = float(dynamics.get("damping", "0"))
        specs[name] = dict(
            parent=parent,
            child=child,
            kind=kind,
            axis=axis,
            origin=origin(node.find("origin")),
            q=value,
            kd=damping,
        )
        children[parent].append(name)
        incoming[child] = name
    if set(coordinates) - set(specs):
        raise ValueError("Unknown initial joint names")
    bases = set(links) - set(incoming)
    if len(bases) != 1:
        raise ValueError("URDF needs one connected root")
    base = bases.pop()
    Tbase = np.eye(4)
    Tbase[:3, :3] = rotation(quaternion)
    Tbase[:3, 3] = vector(None, position)
    if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-6, rtol=0):
        raise ValueError("Base quaternion must be unit length")
    transforms = {base: Tbase}
    order = [base]
    clusters = {base: base}
    for parent in order:
        for name in children[parent]:
            s = specs[name]
            child = s["child"]
            if child in transforms:
                raise ValueError("URDF cycle")
            motion = np.eye(4)
            if s["kind"] in ("revolute", "continuous"):
                motion = trimesh.transformations.rotation_matrix(s["q"], s["axis"])
            elif s["kind"] == "prismatic":
                motion[:3, 3] = s["q"] * s["axis"]
            transforms[child] = transforms[parent] @ s["origin"] @ motion
            clusters[child] = clusters[parent] if s["kind"] == "fixed" else child
            order.append(child)
    if len(order) != len(links):
        raise ValueError("Disconnected/cyclic URDF")
    grouped = {}
    for name in order:
        grouped.setdefault(clusters[name], []).append(name)
    bodies = []
    body_ids = {}
    body_R = []
    body_t = []
    for leader, members in grouped.items():
        meshes = []
        primitives, collision_faces = [], []
        face_offset = 0
        inertials = []
        for name in members:
            node = links[name]
            Tlink = transforms[name]
            inertia = node.find("inertial")
            if inertia is not None:
                mass = float(inertia.find("mass").attrib["value"])
                attrs = inertia.find("inertia").attrib
                inertia_matrix = np.array(
                    [
                        [
                            float(attrs["ixx"]),
                            float(attrs.get("ixy", 0)),
                            float(attrs.get("ixz", 0)),
                        ],
                        [
                            float(attrs.get("ixy", 0)),
                            float(attrs["iyy"]),
                            float(attrs.get("iyz", 0)),
                        ],
                        [
                            float(attrs.get("ixz", 0)),
                            float(attrs.get("iyz", 0)),
                            float(attrs["izz"]),
                        ],
                    ]
                )
                Ti = Tlink @ origin(inertia.find("origin"))
                if (
                    not np.isfinite(mass)
                    or mass < 0
                    or not np.isfinite(inertia_matrix).all()
                    or np.linalg.eigvalsh(inertia_matrix).min() < 0
                ):
                    raise ValueError("Invalid link inertia")
                inertials.append(
                    (mass, Ti[:3, 3], Ti[:3, :3] @ inertia_matrix @ Ti[:3, :3].T)
                )
            for collision in node.findall("collision"):
                geometry = collision.find("geometry")
                if geometry is None or len(geometry) != 1:
                    raise ValueError("Invalid collision geometry")
                g = geometry[0]
                primitive = None
                if g.tag == "box":
                    mesh = trimesh.creation.box(
                        extents=positive(vector(g.get("size"), [0, 0, 0]))
                    )
                    if analytic:
                        primitive = Primitive.box(
                            vector(g.get("size"), [0, 0, 0]) * 0.5
                        )
                elif g.tag == "sphere":
                    mesh = trimesh.creation.icosphere(
                        subdivisions=2, radius=positive(float(g.attrib["radius"]))
                    )
                    if analytic:
                        primitive = Primitive.sphere(float(g.attrib["radius"]))
                elif g.tag == "cylinder":
                    mesh = trimesh.creation.cylinder(
                        radius=positive(float(g.attrib["radius"])),
                        height=positive(float(g.attrib["length"])),
                        sections=16,
                    )
                    if analytic:
                        primitive = Primitive.cylinder(
                            float(g.attrib["radius"]), float(g.attrib["length"]) * 0.5
                        )
                elif g.tag == "mesh":
                    filename = g.attrib["filename"]
                    if filename.startswith("package://"):
                        package, relative = filename[10:].split("/", 1)
                        if packages is None or package not in packages:
                            raise ValueError(f"Missing package mapping: {package}")
                        filename = Path(packages[package]) / relative
                    elif filename.startswith("file://"):
                        filename = Path(filename[7:])
                    else:
                        filename = path.parent / filename
                    mesh = trimesh.load_mesh(filename, force="mesh", process=True)
                    mesh.apply_scale(vector(g.get("scale"), [1, 1, 1]))
                else:
                    raise ValueError(f"Unsupported collision geometry: {g.tag}")
                transform = Tlink @ origin(collision.find("origin"))
                if primitive is not None:
                    primitives.append(
                        primitive.transformed(transform[:3, :3], transform[:3, 3])
                    )
                else:
                    collision_faces.extend(
                        range(face_offset, face_offset + len(mesh.faces))
                    )
                face_offset += len(mesh.faces)
                mesh.apply_transform(transform)
                meshes.append(mesh)
        static = fixed_base and leader == base
        if not meshes and static:
            for name in members:
                body_ids[name] = -1
            continue
        mass = sum(row[0] for row in inertials)
        if mass <= 0:
            if not static:
                raise ValueError(
                    f"Moving cluster {leader} needs positive inertial mass"
                )
            # A static body's inertia is unused; keep a valid storage placeholder.
            mass = 1.0
            center = transforms[leader][:3, 3]
            Iworld = np.eye(3)
        else:
            center = sum(m * p for m, p, _ in inertials) / mass
            Iworld = np.zeros((3, 3))
            for m, p, inertia_matrix in inertials:
                r = p - center
                Iworld += inertia_matrix + m * (
                    np.dot(r, r) * np.eye(3) - np.outer(r, r)
                )
        R = transforms[leader][:3, :3]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
            # Weld coincident vertices using trimesh's mesh precision.
            mesh.merge_vertices()
            points = (np.asarray(mesh.vertices) - center) @ R
            triangles = np.asarray(mesh.faces)
        else:
            points = np.empty((0, 3), np.float32)
            triangles = np.empty((0, 3), np.int32)
        inertia_body = R.T @ Iworld @ R
        inertia_body = (inertia_body + inertia_body.T) * 0.5
        body = BodyModel(
            points,
            triangles,
            mass,
            inertia_body,
            mode="static" if static else "dynamic",
            translation=center,
            quaternion=quat(R),
            name=leader,
            primitives=[p.transformed(R.T, -R.T @ center) for p in primitives],
            collision_faces=collision_faces if analytic else None,
        )
        bi = len(bodies)
        bodies.append(body)
        body_R.append(R)
        body_t.append(center)
        for name in members:
            body_ids[name] = bi
    joints = []
    joint_ids = {}
    for name, s in specs.items():
        if s["kind"] == "fixed":
            continue
        parent, child = body_ids[s["parent"]], body_ids[s["child"]]
        origin_world = transforms[s["parent"]] @ s["origin"]
        U = align(s["axis"])
        frames = []
        for bi, world in ((parent, origin_world), (child, transforms[s["child"]])):
            R, t = (np.eye(3), np.zeros(3)) if bi < 0 else (body_R[bi], body_t[bi])
            frames.append((R.T @ (world[:3, 3] - t), quat(R.T @ world[:3, :3] @ U)))
        joint_ids[name] = len(joints)
        joints.append(
            JointModel(
                parent,
                child,
                kind="prismatic" if s["kind"] == "prismatic" else "revolute",
                parent_position=frames[0][0],
                parent_quaternion=frames[0][1],
                child_position=frames[1][0],
                child_quaternion=frames[1][1],
                stiffness=stiffness,
                length_scale=length_scale,
                kd=s["kd"],
                name=name,
            )
        )
    return RobotModel(
        bodies, joints, body_ids, joint_ids, root.get("name", path.stem), self_collision
    )
