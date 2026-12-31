# Narrow public API used by EnJade, checked against yourdfpy 0.0.60.
# The package does not declare itself PEP 561 typed.
import numpy as np

class Box:
    size: np.ndarray

class Sphere:
    radius: float

class Cylinder:
    radius: float
    length: float

class Mesh:
    filename: str
    scale: float | np.ndarray | None

class Geometry:
    box: Box | None
    sphere: Sphere | None
    cylinder: Cylinder | None
    mesh: Mesh | None

class Collision:
    origin: np.ndarray | None
    geometry: Geometry | None

class Inertial:
    origin: np.ndarray | None
    mass: float | None
    inertia: np.ndarray | None

class Link:
    name: str
    inertial: Inertial | None
    collisions: list[Collision]

class Dynamics:
    damping: float | None
    friction: float | None

class Joint:
    name: str
    type: str | None
    parent: str | None
    child: str | None
    origin: np.ndarray | None
    axis: np.ndarray | None
    dynamics: Dynamics | None
    mimic: object | None

class Robot:
    name: str
    links: list[Link]
    joints: list[Joint]
    transmission: list[str]

class URDF:
    robot: Robot
    @staticmethod
    def load(
        fname_or_file: str, *, build_scene_graph: bool = ..., load_meshes: bool = ...
    ) -> URDF: ...
