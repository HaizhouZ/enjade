"""URDF tree loading; fixed links are physically merged, moving joints stay dynamic.

URDF limits are deliberately not enforced. No IK or trajectory planner is implied.
Requires the optional `robot` dependency for collision mesh loading/tessellation.
"""
from __future__ import annotations


from dataclasses import dataclass, field
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from enjade.model.body_model import BodyModel, CollisionFaces, rotation
from enjade.model.joints import JointKind, JointModel
from enjade.model.scene import Model


@dataclass
class RobotModel:
    """URDF tree after fixed-link merging. Map names to runtime IDs before simulation."""

    #: Rigid bodies after merging fixed links.
    bodies: list[BodyModel]
    #: Runtime joints in model order.
    joints: list[JointModel]
    #: Link name to body ID. Merged links share an ID. A discarded world root maps to -1.
    body_ids: dict[str, int]
    #: Moving joint names mapped to runtime indices.
    joint_ids: dict[str, int]
    #: Robot name from the URDF.
    name: str
    #: Enable collision tests between eligible robot links.
    self_collision: bool = True
    # Link origins in the merged body's COM frame (xyz, wxyz).
    link_frames: dict[str, tuple[float, ...]] = field(default_factory=dict)

    def to_model(self, soft=None):
        """Attach to a soft scene; all outputs own independent model inputs."""
        if soft is None:
            model = Model.mesh([], bodies=self.bodies, joints=self.joints, name=self.name)
        else:
            if soft.length_unit != "m":
                raise ValueError(
                    "URDF inputs are metres; convert the complete model afterward"
                )
            model = soft.with_bodies(self.bodies, joints=self.joints)
        model._body_aliases = {name: i for name, i in self.body_ids.items() if i >= 0}
        model.link_frames = self.link_frames.copy()
        if not self.self_collision:
            from itertools import combinations

            model.data.excluded_body_pairs = np.asarray(
                list(combinations(range(len(self.bodies)), 2)), dtype=np.int32
            ).reshape(-1, 2)
        return model


@dataclass
class JointSpecData:
    parent: str
    child: str
    kind: JointKind
    axis: np.ndarray
    origin: np.ndarray
    q: float
    kd: float



def positive(value):
    if not np.isfinite(value).all() or np.any(np.asarray(value) <= 0):
        raise ValueError("Collision dimensions must be positive and finite")
    return value


def link_inertia(inertia, transform: np.ndarray):
    mass = float(inertia.mass)
    inertia_matrix = inertia.inertia
    local = np.eye(4) if inertia.origin is None else inertia.origin
    Ti = transform @ local
    if (
        not np.isfinite(mass)
        or mass < 0
        or not np.isfinite(inertia_matrix).all()
        or np.linalg.eigvalsh(inertia_matrix).min() < 0
    ):
        raise ValueError("Invalid link inertia")
    return mass, Ti[:3, 3], Ti[:3, :3] @ inertia_matrix @ Ti[:3, :3].T


def load_mjcf(
    path,
    *,
    fixed_base=True,
    position=(0, 0, 0),
    quaternion=(1, 0, 0, 0),
    joint_positions=None,
    stiffness=1e5,
    analytic=False,
    self_collision=True,
):
    """Load an MJCF articulation directly through ``MjSpec``.

    This is not an MJCF-to-URDF conversion: MuJoCo expands the scene, the
    parser builds the small in-memory root consumed by the native robot builder,
    and collision geoms map directly to EnJade ``Primitive`` objects (including
    capsules). No intermediate URDF or generated mesh is written.
    """
    import mujoco

    spec = mujoco.MjSpec.from_file(str(Path(path).resolve()))
    model = spec.compile()
    bodies = list(spec.worldbody.bodies)
    if not bodies:
        raise ValueError("MJCF robot requires a world root body")

    def has_joint(body):
        return bool(body.joints) or any(has_joint(child) for child in body.bodies)

    roots = [body for body in bodies if has_joint(body)]
    if len(roots) != 1:
        raise ValueError(
            f"MJCF direct loader requires one articulated root; found {[body.name for body in roots]}"
        )
    bodies = roots

    def quat_to_rpy_matrix(quat):
        w, x, y, z = np.asarray(quat, dtype=float)
        norm = np.linalg.norm([w, x, y, z])
        w, x, y, z = np.asarray([w, x, y, z]) / norm
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
        ])

    def transform(pos, quat):
        out = np.eye(4)
        out[:3, :3] = quat_to_rpy_matrix(quat)
        out[:3, 3] = np.asarray(pos, dtype=float)
        return out

    link_map = {}
    if bodies and bodies[0].joints and getattr(bodies[0].parent, "name", "world") == "world":
        link_map["world"] = SimpleNamespace(
            name="world",
            inertial=None,
            collisions=[],
        )

    def build_link(body):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.name)
        inertial = SimpleNamespace(
            mass=float(model.body_mass[bid]),
            origin=transform(model.body_ipos[bid], model.body_iquat[bid]),
            inertia=np.diag(model.body_inertia[bid]),
        )
        collisions = []
        for geom in body.geoms:
            if int(model.geom_contype[geom.id]) == 0 and int(model.geom_conaffinity[geom.id]) == 0:
                continue
            kind = geom.type.name
            origin = transform(geom.pos, geom.quat)
            if kind == "mjGEOM_BOX":
                geo = SimpleNamespace(box=SimpleNamespace(size=2*np.asarray(geom.size)), sphere=None, cylinder=None, capsule=None, mesh=None)
            elif kind == "mjGEOM_SPHERE":
                geo = SimpleNamespace(box=None, sphere=SimpleNamespace(radius=float(geom.size[0])), cylinder=None, capsule=None, mesh=None)
            elif kind == "mjGEOM_CYLINDER":
                geo = SimpleNamespace(box=None, sphere=None, cylinder=SimpleNamespace(radius=float(geom.size[0]), length=2*float(geom.size[1])), capsule=None, mesh=None)
            elif kind == "mjGEOM_CAPSULE":
                geo = SimpleNamespace(box=None, sphere=None, cylinder=None, capsule=SimpleNamespace(radius=float(geom.size[0]), length=2*float(geom.size[1])), mesh=None)
            elif kind == "mjGEOM_MESH":
                mesh = spec.mesh(geom.meshname)
                geo = SimpleNamespace(box=None, sphere=None, cylinder=None, capsule=None, mesh=SimpleNamespace(filename=str(Path(spec.meshdir or '.') / mesh.file), scale=np.ones(3)))
            else:
                raise NotImplementedError(f"MJCF geom {kind} is not supported by EnJade MJCF parser")
            collisions.append(SimpleNamespace(geometry=geo, origin=origin))
        link = SimpleNamespace(name=body.name, inertial=inertial, collisions=collisions)
        link_map[body.name] = link
        for child in body.bodies: build_link(child)
    build_link(bodies[0])
    joints=[]
    def build_joints(body):
        if body.parent is not None and getattr(body.parent, "name", "world") != "world" and not body.joints:
            joints.append(
                SimpleNamespace(
                    name=f"{body.parent.name}_to_{body.name}_fixed",
                    type="fixed", parent=body.parent.name, child=body.name,
                    axis=np.array([1.0, 0.0, 0.0]),
                    origin=transform(body.pos, body.quat), limit=None,
                    dynamics=SimpleNamespace(damping=0.0, friction=0.0), mimic=None,
                )
            )
        for joint in body.joints:
            kind = {"mjJNT_HINGE":"revolute", "mjJNT_SLIDE":"prismatic", "mjJNT_FREE":"floating", "mjJNT_BALL":"ball"}.get(joint.type.name)
            if kind is None: raise ValueError(f"unsupported MJCF joint {joint.type.name}")
            if kind in ("floating", "ball"): raise NotImplementedError("MJCF free/ball joints are not supported by EnJade load_mjcf")
            child=body.name; parent=body.parent.name if body.parent is not None else "world"
            joints.append(SimpleNamespace(name=joint.name, type=kind, parent=parent, child=child, axis=joint.axis, origin=transform(body.pos, body.quat), limit=None, dynamics=SimpleNamespace(damping=float(np.asarray(joint.damping).reshape(-1)[0]), friction=0.0), mimic=None))
        for child in body.bodies: build_joints(child)
    build_joints(bodies[0])
    root = SimpleNamespace(links=list(link_map.values()), joints=joints, transmission=(), name=Path(path).stem)
    return load_urdf(path, fixed_base=fixed_base, position=position, quaternion=quaternion, joint_positions=joint_positions, stiffness=stiffness, analytic=analytic, self_collision=self_collision, _root=root)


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
    _root=None,
):
    """Load collision geometry/inertia and passive joints, with explicit live drives."""
    try:
        import trimesh
    except ModuleNotFoundError as exc:
        raise ImportError("Install EnJade with the [robot] extra to load robot geometry.") from exc
    if _root is None:
        try:
            from yourdfpy import URDF
        except ModuleNotFoundError as exc:
            raise ImportError("Install EnJade with the [robot] extra to load URDF files.") from exc

    from enjade.model.primitive import Primitive

    path = Path(path).resolve()
    root = _root if _root is not None else URDF.load(str(path), build_scene_graph=False, load_meshes=False).robot
    if getattr(root, "transmission", ()) or any(
        getattr(joint, "mimic", None) is not None for joint in root.joints
    ):
        raise ValueError("URDF mimic/transmission coupling is not implemented")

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

    link_nodes = root.links
    links = {node.name: node for node in link_nodes}
    if not links or len(links) != len(link_nodes):
        raise ValueError("Missing/duplicate URDF links")
    specs = {}
    children = {name: [] for name in links}
    incoming = set()
    coordinates = joint_positions if joint_positions is not None else {}
    for node in root.joints:
        name = node.name
        if name in specs:
            raise ValueError("Unsupported/duplicate URDF joint")
        coordinate = float(coordinates[name]) if name in coordinates else 0.0
        try:
            kind = JointKind.REVOLUTE if node.type == "continuous" else JointKind(node.type)
        except ValueError as exc:
            raise ValueError("Unsupported/duplicate URDF joint") from exc
        if kind not in (JointKind.FIXED, JointKind.REVOLUTE, JointKind.PRISMATIC):
            raise ValueError("Unsupported/duplicate URDF joint")
        axis = np.array(node.axis if node.axis is not None else [1, 0, 0], dtype=float)
        if kind == JointKind.FIXED:
            axis = np.array([1.0, 0.0, 0.0])
        length = np.linalg.norm(axis)
        if axis.shape != (3,) or not np.isfinite(axis).all() or length == 0:
            raise ValueError("Invalid joint axis")
        axis /= length
        if not np.isfinite(coordinate) or (kind == JointKind.FIXED and coordinate != 0):
            raise ValueError("Invalid initial joint coordinate")
        dynamics = node.dynamics
        if dynamics is not None and dynamics.friction is not None and float(dynamics.friction) != 0:
            raise ValueError("URDF dry joint friction is not implemented")
        damping = 0.0 if dynamics is None or dynamics.damping is None else float(dynamics.damping)
        origin = np.eye(4) if node.origin is None else node.origin
        joint = JointSpecData(node.parent, node.child, kind, axis, origin, coordinate, damping)
        if (
            joint.parent not in links
            or joint.child not in links
            or joint.child in incoming
        ):
            raise ValueError(
                f"URDF must be a tree of known links: parent={joint.parent!r} "
                f"child={joint.child!r} known={sorted(links)!r} incoming={sorted(incoming)!r}"
            )
        specs[name] = joint
        children[joint.parent].append(name)
        incoming.add(joint.child)
    if set(coordinates) - set(specs):
        raise ValueError("Unknown initial joint names")
    bases = set(links) - set(incoming)
    if len(bases) != 1:
        raise ValueError(f"URDF needs one connected root: bases={sorted(bases)} links={sorted(links)} incoming={sorted(incoming)}")
    base = bases.pop()
    Tbase = np.eye(4)
    Tbase[:3, :3] = rotation(quaternion)
    Tbase[:3, 3] = position
    if not np.isfinite(Tbase[:3, 3]).all():
        raise ValueError("Invalid URDF vector")
    if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-6, rtol=0):
        raise ValueError("Base quaternion must be unit length")
    transforms = {base: Tbase}
    order = [base]
    clusters = {base: base}
    grouped = {base: [base]}
    for parent in order:
        for name in children[parent]:
            s = specs[name]
            child = s.child
            if child in transforms:
                raise ValueError("URDF cycle")
            motion = np.eye(4)
            if s.kind == JointKind.REVOLUTE:
                motion = trimesh.transformations.rotation_matrix(s.q, s.axis)
            elif s.kind == JointKind.PRISMATIC:
                motion[:3, 3] = s.q * s.axis
            transforms[child] = transforms[parent] @ s.origin @ motion
            clusters[child] = clusters[parent] if s.kind == JointKind.FIXED else child
            grouped.setdefault(clusters[child], []).append(child)
            order.append(child)
    if len(order) != len(links):
        raise ValueError("Disconnected/cyclic URDF")
    bodies = []
    body_ids = {}
    link_frames = {}
    body_t = []
    for leader, members in grouped.items():
        meshes = []
        primitives, collision_faces = [], []
        face_offset = 0
        inertials = []
        for name in members:
            node = links[name]
            Tlink = transforms[name]
            inertia = node.inertial
            if inertia is not None:
                inertials.append(link_inertia(inertia, Tlink))
            for collision in node.collisions:
                g = collision.geometry
                # Only the MJCF geometry record defines a capsule field.
                capsule = getattr(g, "capsule", None)
                if (
                    g is None
                    or sum(
                        shape is not None
                        for shape in (g.box, g.sphere, g.cylinder, capsule, g.mesh)
                    )
                    != 1
                ):
                    raise ValueError("Invalid collision geometry")
                primitive = None
                if g.box is not None:
                    size = positive(g.box.size)
                    if analytic:
                        primitive = Primitive.box(size * 0.5)
                    else:
                        mesh = trimesh.creation.box(extents=size)
                elif g.sphere is not None or g.cylinder is not None:
                    shape = g.sphere if g.sphere is not None else g.cylinder
                    assert shape is not None
                    radius = positive(float(shape.radius))
                    if g.sphere is not None:
                        if analytic:
                            primitive = Primitive.sphere(radius)
                        else:
                            mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
                    else:
                        assert g.cylinder is not None
                        height = positive(float(g.cylinder.length))
                        if analytic:
                            primitive = Primitive.cylinder(radius, height * 0.5)
                        else:
                            mesh = trimesh.creation.cylinder(
                                radius=radius, height=height, sections=16
                            )
                elif capsule is not None:
                    radius = positive(float(capsule.radius))
                    length = positive(float(capsule.length))
                    if not analytic:
                        mesh = trimesh.creation.capsule(
                            radius=radius, height=length, count=[16, 16]
                        )
                    else:
                        primitive = Primitive.capsule(radius, length * 0.5)
                elif g.mesh is not None:
                    filename = g.mesh.filename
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
                    scale = g.mesh.scale if g.mesh.scale is not None else [1, 1, 1]
                    if np.asarray(scale).shape != (3,) or not np.isfinite(scale).all():
                        raise ValueError("Invalid URDF mesh scale")
                    mesh.apply_scale(scale)
                else:
                    raise ValueError("Invalid collision geometry")
                local = np.eye(4) if collision.origin is None else collision.origin
                transform = Tlink @ local
                if primitive is not None:
                    primitives.append(
                        primitive.transformed(transform[:3, :3], transform[:3, 3])
                    )
                    continue
                if analytic:
                    collision_faces.extend(
                        range(face_offset, face_offset + len(mesh.faces))
                    )
                face_offset += len(mesh.faces)
                mesh.apply_transform(transform)
                meshes.append(mesh)
        static = fixed_base and leader == base
        if not meshes and not primitives and static:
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
            center = sum((m * p for m, p, _ in inertials), np.zeros(3)) / mass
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
        if primitives:
            local_origin = -R.T @ center
            primitives = [p.transformed(R.T, local_origin) for p in primitives]
        body = BodyModel(
            points,
            triangles,
            mass,
            inertia_body,
            mode="static" if static else "dynamic",
            translation=center,
            quaternion=quat(R),
            name=leader,
            primitives=tuple(primitives),
            collision_faces=tuple(collision_faces) if analytic else CollisionFaces.AUTO,
        )
        bi = len(bodies)
        bodies.append(body)
        body_t.append(center)
        for name in members:
            body_ids[name] = bi
            frame = transforms[name]
            local = R.T @ (frame[:3, 3] - center)
            link_frames[name] = tuple(map(float, np.r_[local, quat(R.T @ frame[:3, :3])]))
    joints = []
    joint_ids = {}
    for name, s in specs.items():
        if s.kind == JointKind.FIXED:
            continue
        parent, child = body_ids[s.parent], body_ids[s.child]
        origin_world = transforms[s.parent] @ s.origin
        U = align(s.axis)
        frames = []
        for link, bi, world in (
            (s.parent, parent, origin_world),
            (s.child, child, transforms[s.child]),
        ):
            if bi < 0:
                R, t = np.eye(3), np.zeros(3)
            else:
                R, t = transforms[clusters[link]][:3, :3], body_t[bi]
            frames.append((R.T @ (world[:3, 3] - t), quat(R.T @ world[:3, :3] @ U)))
        joint_ids[name] = len(joints)
        joints.append(
            JointModel(
                parent,
                child,
                kind=s.kind,
                parent_position=frames[0][0],
                parent_quaternion=frames[0][1],
                child_position=frames[1][0],
                child_quaternion=frames[1][1],
                stiffness=stiffness,
                length_scale=length_scale,
                kd=s.kd,
                name=name,
                initial_angle=s.q if s.kind == JointKind.REVOLUTE else None,
            )
        )
    return RobotModel(
        bodies,
        joints,
        body_ids,
        joint_ids,
        root.name if root.name is not None else path.stem,
        self_collision,
        link_frames,
    )
