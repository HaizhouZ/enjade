"""URDF and MJCF tree loading; fixed links are physically merged, moving joints stay dynamic.

URDF limits are deliberately not enforced. No IK or trajectory planner is implied.
Requires the optional `robot` dependency for collision mesh loading/tessellation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from os import PathLike
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike

from enjade.core.layout.body_model import BodyModel, CollisionFaces, rotation
from enjade.core.layout.joints import JointKind, JointModel

if TYPE_CHECKING:
    from mujoco import MjsBody
    from trimesh import Trimesh

    class _Shapes(Protocol):
        def box(self, *, extents: np.ndarray) -> Trimesh: ...
        def icosphere(self, *, subdivisions: int, radius: float) -> Trimesh: ...
        def cylinder(
            self, *, radius: float, height: float, sections: int
        ) -> Trimesh: ...
        def capsule(
            self, *, radius: float, height: float, count: list[int]
        ) -> Trimesh: ...

    class _Transforms(Protocol):
        def quaternion_from_matrix(self, matrix: np.ndarray, /) -> np.ndarray: ...
        def rotation_matrix(
            self, angle: float, axis: np.ndarray, /, *, point: np.ndarray
        ) -> np.ndarray: ...

    class _MeshEdit(Protocol):
        def apply_scale(self, scale: ArrayLike, /) -> object: ...
        def apply_transform(self, matrix: np.ndarray, /) -> object: ...

    class _MeshIO(Protocol):
        @property
        def Trimesh(self) -> type[Trimesh]: ...
        @property
        def util(self) -> _MeshOps: ...
        @property
        def transformations(self) -> _Transforms: ...
        @property
        def creation(self) -> _Shapes: ...
        def load_mesh(
            self, filename: Path, /, *, force: str, process: bool
        ) -> Trimesh: ...

    class _MeshOps(Protocol):
        def concatenate(self, meshes: list[Trimesh], /) -> object: ...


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

    excluded_pairs: tuple[tuple[int, int], ...] = ()


@dataclass
class JointSpecData:
    parent: str
    child: str
    kind: JointKind
    axis: np.ndarray
    origin: np.ndarray
    q: float
    kd: float
    anchor: np.ndarray


def positive[T: (float, np.ndarray)](value: T) -> T:
    if not np.isfinite(value).all() or np.any(np.asarray(value) <= 0):
        raise ValueError("Collision dimensions must be positive and finite")
    return value


def link_inertia(
    mass: float,
    inertia_matrix: np.ndarray,
    origin: np.ndarray | None,
    transform: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    local = np.eye(4) if origin is None else origin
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
    path: str | PathLike[str],
    *,
    fixed_base: bool = True,
    position: ArrayLike = (0, 0, 0),
    quaternion: ArrayLike = (1, 0, 0, 0),
    joint_positions: Mapping[str, float] | None = None,
    stiffness: float = 1e5,
    analytic: bool = False,
    self_collision: bool = True,
) -> RobotModel:
    """Load an MJCF articulation directly through ``MjSpec``.

    This is not an MJCF-to-URDF conversion: MuJoCo expands the scene, the
    parser builds the small in-memory root consumed by the native robot builder,
    and collision geoms map directly to EnJade ``Primitive`` objects (including
    capsules). No intermediate URDF or generated mesh is written.
    """
    import mujoco

    spec = mujoco.MjSpec.from_file(str(Path(path).resolve()))
    # Preserve the fixed robot base instead of folding its geoms into the world.
    spec.compiler.fusestatic = False
    model = spec.compile()
    bodies = list(spec.worldbody.bodies)
    if not bodies:
        raise ValueError("MJCF robot requires a world root body")

    def has_joint(body: MjsBody) -> bool:
        return bool(body.joints) or any(has_joint(child) for child in body.bodies)

    roots = [body for body in bodies if has_joint(body)]
    if len(roots) != 1:
        raise ValueError(
            f"MJCF direct loader requires one articulated root; found {[body.name for body in roots]}"
        )
    bodies = roots

    def transform(pos: ArrayLike, quat: ArrayLike) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = rotation(quat, dtype=np.float64, normalize=True)
        out[:3, 3] = np.asarray(pos, dtype=float)
        return out

    link_map: dict[str, SimpleNamespace] = {}
    geom_ids: dict[str, list[int]] = {}
    if (
        bodies
        and bodies[0].joints
        and getattr(bodies[0].parent, "name", "world") == "world"
    ):
        link_map["world"] = SimpleNamespace(
            name="world",
            inertial=None,
            collisions=[],
        )

    # MJCF names are optional. Never key the tree by an empty string.
    names = {b.name for b in spec.bodies if b.name}

    def unique(name: str, used: set[str]) -> str:
        while name in used:
            name += "_"
        used.add(name)
        return name

    joint_names = {j.name for j in spec.joints if j.name}

    def build_link(body: MjsBody, parent: str) -> None:
        bid = body.id
        inertial = SimpleNamespace(
            mass=float(model.body_mass[bid]),
            origin=transform(model.body_ipos[bid], model.body_iquat[bid]),
            inertia=np.diag(model.body_inertia[bid]),
        )
        collisions: list[SimpleNamespace] = []
        for geom in body.geoms:
            gid = geom.id
            if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
                continue
            # Use the compiled pose and geometry together. This includes
            # fromto, mesh scale, recentering and the mesh principal axes.
            kind = mujoco.mjtGeom(model.geom_type[gid]).name
            origin = transform(model.geom_pos[gid], model.geom_quat[gid])
            size = model.geom_size[gid]
            geo = SimpleNamespace(
                box=None, sphere=None, cylinder=None, capsule=None, mesh=None
            )
            if kind == "mjGEOM_BOX":
                geo.box = SimpleNamespace(size=2 * size)
            elif kind == "mjGEOM_SPHERE":
                geo.sphere = SimpleNamespace(radius=float(size[0]))
            elif kind in ("mjGEOM_CYLINDER", "mjGEOM_CAPSULE"):
                shape = SimpleNamespace(
                    radius=float(size[0]), length=2 * float(size[1])
                )
                setattr(geo, kind.removeprefix("mjGEOM_").lower(), shape)
            elif kind == "mjGEOM_MESH":
                mid = int(model.geom_dataid[gid])
                v = int(model.mesh_vertadr[mid])
                f = int(model.mesh_faceadr[mid])
                geo.mesh = SimpleNamespace(
                    vertices=model.mesh_vert[v : v + model.mesh_vertnum[mid]],
                    faces=model.mesh_face[f : f + model.mesh_facenum[mid]],
                )
            else:
                raise NotImplementedError(
                    f"MJCF geom {kind} is not supported by EnJade MJCF parser"
                )
            collisions.append(SimpleNamespace(geometry=geo, origin=origin))
        name = body.name or unique(f"body_{bid}", names)
        geom_ids[name] = [
            g.id
            for g in body.geoms
            if model.geom_contype[g.id] or model.geom_conaffinity[g.id]
        ]
        link_map[name] = SimpleNamespace(
            name=name, inertial=inertial, collisions=collisions
        )
        if body is not bodies[0] or body.joints:
            if len(body.joints) > 1:
                raise ValueError("MJCF requires at most one joint per body")
            joint = next(iter(body.joints), None)
            node = SimpleNamespace(
                name=unique(f"{parent}_to_{name}_fixed", joint_names)
                if joint is None
                else (joint.name or unique(f"joint_{joint.id}", joint_names)),
                type="fixed",
                parent=parent,
                child=name,
                axis=np.array([1.0, 0.0, 0.0]),
                origin=transform(model.body_pos[bid], model.body_quat[bid]),
                dynamics=SimpleNamespace(damping=0.0, friction=0.0),
                mimic=None,
            )
            if joint is not None:
                kind = {"mjJNT_HINGE": "revolute", "mjJNT_SLIDE": "prismatic"}.get(
                    joint.type.name
                )
                if kind is None:
                    raise NotImplementedError(
                        "MJCF free/ball joints are not supported by EnJade load_mjcf"
                    )
                jid = joint.id
                node.type = kind
                node.axis, node.anchor = model.jnt_axis[jid], model.jnt_pos[jid]
                node.reference = float(model.qpos0[int(model.jnt_qposadr[jid])])
                node.dynamics.damping = float(
                    model.dof_damping[int(model.jnt_dofadr[jid])]
                )
            joints.append(node)
        for child in body.bodies:
            build_link(child, name)

    joints: list[SimpleNamespace] = []
    build_link(bodies[0], "world")
    base = bodies[0].id
    root = SimpleNamespace(
        links=list(link_map.values()),
        joints=joints,
        transmission=(),
        name=Path(path).stem,
        pose=np.eye(4)
        if bodies[0].joints
        else transform(model.body_pos[base], model.body_quat[base]),
    )
    robot = load_urdf(
        path,
        fixed_base=fixed_base,
        position=position,
        quaternion=quaternion,
        joint_positions=joint_positions,
        stiffness=stiffness,
        analytic=analytic,
        self_collision=self_collision,
        _root=root,
    )
    if model.npair:
        raise ValueError(
            "Explicit MJCF contact pairs cannot be represented by body filters"
        )
    if self_collision:
        # Fixed links may merge. Only a uniform geom-pair decision is representable.
        groups: list[list[int]] = [[] for _ in robot.bodies]
        for name, ids in geom_ids.items():
            index = robot.body_ids[name]
            if index >= 0:
                groups[index].extend(ids)
        with allow_host_comm(
            reason="Convert MJCF exclusion IDs to a host set during scene import"
        ):
            exclusions = {int(value) for value in model.exclude_signature}

        def enabled(i: int, j: int) -> bool:
            a, b = sorted((int(model.geom_bodyid[i]), int(model.geom_bodyid[j])))
            return (a << 16 | b) not in exclusions and bool(
                model.geom_contype[i] & model.geom_conaffinity[j]
                or model.geom_contype[j] & model.geom_conaffinity[i]
            )

        disabled: list[tuple[int, int]] = []
        for a, b in combinations(range(len(groups)), 2):
            decisions = {enabled(i, j) for i in groups[a] for j in groups[b]}
            if len(decisions) > 1:
                raise ValueError(
                    "Mixed MJCF geom masks cannot be represented by a body pair"
                )
            if decisions == {False}:
                disabled.append((a, b))
        robot.excluded_pairs = tuple(disabled)
    return robot


def _trimesh() -> _MeshIO:
    try:
        import trimesh
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Install EnJade with the [robot] extra to load robot geometry."
        ) from exc
    return trimesh


def _transform_mesh(
    mesh: _MeshEdit, transform: np.ndarray, scale: ArrayLike | None
) -> None:
    if scale is not None:
        mesh.apply_scale(scale)
    mesh.apply_transform(transform)


def load_urdf(
    path: str | PathLike[str],
    *,
    fixed_base: bool = True,
    position: ArrayLike = (0, 0, 0),
    quaternion: ArrayLike = (1, 0, 0, 0),
    joint_positions: Mapping[str, float] | None = None,
    packages: Mapping[str, str | PathLike[str]] | None = None,
    stiffness: float = 1e5,
    length_scale: float = 0.1,
    analytic: bool = False,
    self_collision: bool = True,
    _root: SimpleNamespace | None = None,
) -> RobotModel:
    """Load collision geometry/inertia and passive joints, with explicit live drives."""
    trimesh = _trimesh()
    from enjade.core.layout.primitive import Primitive

    path = Path(path).resolve()
    root = _root
    if root is None:
        try:
            from yourdfpy import URDF
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Install EnJade with the [robot] extra to load URDF files."
            ) from exc

        from xml.etree import ElementTree

        # yourdfpy drops transmission elements before returning the link tree.
        if ElementTree.parse(path).find("{*}transmission") is not None:
            raise ValueError("URDF transmission coupling is not implemented")
        root = URDF.load(str(path), build_scene_graph=False, load_meshes=False).robot
    if getattr(root, "transmission", ()) or any(
        getattr(joint, "mimic", None) is not None for joint in root.joints
    ):
        raise ValueError("URDF mimic/transmission coupling is not implemented")

    def quat(R: np.ndarray) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = R
        return trimesh.transformations.quaternion_from_matrix(matrix)

    def align(axis: np.ndarray) -> np.ndarray:
        z = axis / np.linalg.norm(axis)
        seed = np.eye(3)[np.argmin(abs(z))]
        x = np.cross(seed, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def joint_motion(
        kind: JointKind, axis: np.ndarray, anchor: np.ndarray, q: float
    ) -> np.ndarray:
        if kind == JointKind.REVOLUTE:
            return trimesh.transformations.rotation_matrix(q, axis, point=anchor)
        motion = np.eye(4)
        if kind == JointKind.PRISMATIC:
            motion[:3, 3] = q * axis
        return motion

    link_nodes = root.links
    links = {node.name: node for node in link_nodes}
    if not links or len(links) != len(link_nodes):
        raise ValueError("Missing/duplicate URDF links")
    specs: dict[str, JointSpecData] = {}
    children: dict[str, list[str]] = {name: [] for name in links}
    incoming: set[str] = set()
    coordinates: Mapping[str, float] = (
        joint_positions if joint_positions is not None else {}
    )
    for node in root.joints:
        name = node.name
        if name in specs:
            raise ValueError("Unsupported/duplicate URDF joint")
        reference = getattr(node, "reference", 0.0)
        coordinate = float(coordinates.get(name, reference))
        try:
            kind = (
                JointKind.REVOLUTE
                if node.type == "continuous"
                else JointKind(node.type)
            )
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
        if (
            dynamics is not None
            and dynamics.friction is not None
            and float(dynamics.friction) != 0
        ):
            raise ValueError("URDF dry joint friction is not implemented")
        damping = (
            0.0
            if dynamics is None or dynamics.damping is None
            else float(dynamics.damping)
        )
        origin = np.eye(4) if node.origin is None else node.origin
        anchor = getattr(node, "anchor", np.zeros(3))
        if reference:
            # MJCF supplies the parent transform at qpos0. Express its joint
            # frame at q=0 so both the pose and the measured coordinate agree.
            origin = origin @ joint_motion(kind, axis, anchor, -reference)
        if node.parent is None or node.child is None:
            raise ValueError("URDF must be a tree of known links")
        joint = JointSpecData(
            node.parent, node.child, kind, axis, origin, coordinate, damping, anchor
        )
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
        raise ValueError(
            f"URDF needs one connected root: bases={sorted(bases)} links={sorted(links)} incoming={sorted(incoming)}"
        )
    base = bases.pop()
    Tbase = np.eye(4)
    Tbase[:3, :3] = rotation(quaternion)
    Tbase[:3, 3] = position
    if not np.isfinite(Tbase[:3, 3]).all():
        raise ValueError("Invalid URDF vector")
    if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-6, rtol=0):
        raise ValueError("Base quaternion must be unit length")
    if _root is not None:
        Tbase = Tbase @ _root.pose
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
            motion = joint_motion(s.kind, s.axis, s.anchor, s.q)
            transforms[child] = transforms[parent] @ s.origin @ motion
            clusters[child] = clusters[parent] if s.kind == JointKind.FIXED else child
            grouped.setdefault(clusters[child], []).append(child)
            order.append(child)
    if len(order) != len(links):
        raise ValueError("Disconnected/cyclic URDF")
    bodies: list[BodyModel] = []
    body_ids: dict[str, int] = {}
    link_frames: dict[str, tuple[float, ...]] = {}
    body_t: list[np.ndarray] = []
    for leader, members in grouped.items():
        meshes: list[Trimesh] = []
        primitives: list[Primitive] = []
        collision_faces: list[int] = []
        face_offset = 0
        inertials: list[tuple[float, np.ndarray, np.ndarray]] = []
        for name in members:
            node = links[name]
            Tlink = transforms[name]
            inertia = node.inertial
            if inertia is not None:
                if inertia.mass is None or inertia.inertia is None:
                    raise ValueError("Invalid link inertia")
                inertials.append(
                    link_inertia(
                        float(inertia.mass), inertia.inertia, inertia.origin, Tlink
                    )
                )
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
                mesh: Trimesh | None = None
                scale: ArrayLike | None = None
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
                            mesh = trimesh.creation.icosphere(
                                subdivisions=2, radius=radius
                            )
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
                elif isinstance(g.mesh, SimpleNamespace) and _root is not None:
                    mesh = trimesh.Trimesh(
                        vertices=g.mesh.vertices.copy(),
                        faces=g.mesh.faces.copy(),
                        process=False,
                    )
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
                    if (
                        np.asarray(scale).shape != (3,)
                        or not np.isfinite(np.asarray(scale)).all()
                    ):
                        raise ValueError("Invalid URDF mesh scale")
                else:
                    raise ValueError("Invalid collision geometry")
                local = np.eye(4) if collision.origin is None else collision.origin
                transform = Tlink @ local
                if primitive is not None:
                    primitives.append(
                        primitive.transformed(transform[:3, :3], transform[:3, 3])
                    )
                    continue
                assert mesh is not None
                if analytic:
                    collision_faces.extend(
                        range(face_offset, face_offset + len(mesh.faces))
                    )
                face_offset += len(mesh.faces)
                _transform_mesh(mesh, transform, scale)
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
            merged = trimesh.util.concatenate(meshes)
            if not isinstance(merged, trimesh.Trimesh):
                raise ValueError(
                    "Expected a triangle mesh after merging collision shapes"
                )
            # Weld coincident vertices using trimesh's mesh precision.
            merged.merge_vertices()
            points = (np.asarray(merged.vertices) - center) @ R
            triangles = np.asarray(merged.faces)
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
            link_frames[name] = tuple(
                map(float, np.r_[local, quat(R.T @ frame[:3, :3])])
            )
    joints: list[JointModel] = []
    joint_ids: dict[str, int] = {}
    for name, s in specs.items():
        if s.kind == JointKind.FIXED:
            continue
        parent, child = body_ids[s.parent], body_ids[s.child]
        origin_world = transforms[s.parent] @ s.origin
        child_world = transforms[s.child].copy()
        for frame in (origin_world, child_world):
            frame[:3, 3] += frame[:3, :3] @ s.anchor
        U = align(s.axis)
        frames: list[tuple[np.ndarray, np.ndarray]] = []
        for link, bi, world in (
            (s.parent, parent, origin_world),
            (s.child, child, child_world),
        ):
            if bi < 0:
                basis, t = np.eye(3), np.zeros(3)
            else:
                basis, t = transforms[clusters[link]][:3, :3], body_t[bi]
            frames.append(
                (basis.T @ (world[:3, 3] - t), quat(basis.T @ world[:3, :3] @ U))
            )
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
