# Narrow public API used by EnJade, checked against MuJoCo 3.17.0.
# MuJoCo ships native Python bindings without PEP 561 type information.
import numpy as np
from numpy.typing import NDArray

class _EnumValue:
    name: str

class mjtGeom(_EnumValue):
    def __init__(self, value: int | np.int32) -> None: ...

class MjsJoint:
    id: int
    name: str
    type: _EnumValue

class MjsGeom:
    id: int

class MjsBody:
    id: int
    name: str
    parent: MjsBody | None
    joints: list[MjsJoint]
    bodies: list[MjsBody]
    geoms: list[MjsGeom]

class MjsCompiler:
    fusestatic: bool

class MjSpec:
    compiler: MjsCompiler
    worldbody: MjsBody
    bodies: list[MjsBody]
    joints: list[MjsJoint]
    @classmethod
    def from_file(cls, filename: str) -> MjSpec: ...
    def compile(self) -> MjModel: ...

class MjModel:
    body_mass: NDArray[np.float64]
    body_ipos: NDArray[np.float64]
    body_iquat: NDArray[np.float64]
    body_inertia: NDArray[np.float64]
    body_pos: NDArray[np.float64]
    body_quat: NDArray[np.float64]
    geom_contype: NDArray[np.int32]
    geom_conaffinity: NDArray[np.int32]
    geom_type: NDArray[np.int32]
    geom_pos: NDArray[np.float64]
    geom_quat: NDArray[np.float64]
    geom_size: NDArray[np.float64]
    geom_dataid: NDArray[np.int32]
    geom_bodyid: NDArray[np.int32]
    mesh_vertadr: NDArray[np.int32]
    mesh_faceadr: NDArray[np.int32]
    mesh_vert: NDArray[np.float32]
    mesh_face: NDArray[np.int32]
    mesh_vertnum: NDArray[np.int32]
    mesh_facenum: NDArray[np.int32]
    jnt_axis: NDArray[np.float64]
    jnt_pos: NDArray[np.float64]
    jnt_qposadr: NDArray[np.int32]
    jnt_dofadr: NDArray[np.int32]
    qpos0: NDArray[np.float64]
    dof_damping: NDArray[np.float64]
    npair: int
    exclude_signature: NDArray[np.int32]
    @classmethod
    def from_xml_path(cls, filename: str) -> MjModel: ...

class MjData:
    def __init__(self, model: MjModel) -> None: ...
    ncon: int

def mj_forward(model: MjModel, data: MjData) -> None: ...
