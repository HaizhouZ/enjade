"""Public API. Build scenes with SceneCfg, or read compiled scenes with Model.load.

Submodules implement the exported API. Material and solver runtime objects are
owned by Simulation and are never inputs to the scene compiler.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enjade.api.fiberic_fem import FibericFEM as FibericFEM
    from enjade.api.fiberic_fem import RodMaterial as RodMaterial
    from enjade.api.materials import AffineMaterial as AffineMaterial
    from enjade.api.materials import Plasticity as Plasticity
    from enjade.api.materials import ShellMaterial as ShellMaterial
    from enjade.api.materials import SolidMaterial as SolidMaterial
    from enjade.api.model import ContactSettings as ContactSettings
    from enjade.api.model import Model as Model
    from enjade.api.scene import ClothCfg as ClothCfg
    from enjade.api.scene import ClothGridCfg as ClothGridCfg
    from enjade.api.scene import FiberRodCfg as FiberRodCfg
    from enjade.api.scene import MeshCfg as MeshCfg
    from enjade.api.scene import MJCFCfg as MJCFCfg
    from enjade.api.scene import PlaneCfg as PlaneCfg
    from enjade.api.scene import RodCfg as RodCfg
    from enjade.api.scene import SceneCfg as SceneCfg
    from enjade.api.scene import SolidCfg as SolidCfg
    from enjade.api.scene import STFLIPCfg as STFLIPCfg
    from enjade.api.scene import TriangleMeshCfg as TriangleMeshCfg
    from enjade.api.scene import URDFCfg as URDFCfg
    from enjade.api.simulation import Simulation as Simulation
    from enjade.api.topology import Topology as Topology
    from enjade.api.world import World as World
    from enjade.core.layout.body_model import BodyModel as BodyModel
    from enjade.core.layout.cosserat import CosseratMaterial as CosseratMaterial
    from enjade.core.layout.joints import JointModel as JointModel
    from enjade.core.layout.primitive import Primitive as Primitive
    from enjade.domains.fluid.stflip import STFLIPSettings as STFLIPSettings
    from enjade.domains.mpm.particles import MPMCfg as MPMCfg
    from enjade.domains.mpm.particles import MPMClay as MPMClay
    from enjade.domains.mpm.particles import MPMMaterial as MPMMaterial
    from enjade.domains.mpm.particles import MPMPaper as MPMPaper
    from enjade.domains.mpm.particles import MPMRod as MPMRod
    from enjade.domains.mpm.particles import MPMSand as MPMSand
    from enjade.domains.mpm.particles import MPMSettings as MPMSettings
    from enjade.domains.mpm.particles import MPMSnow as MPMSnow
    from enjade.execution.settings import SimulationCfg as SimulationCfg
    from enjade.execution.settings import SolverSettings as SolverSettings
    from enjade.interactions.contact import ContactModel as ContactModel

_modules = {
    "BodyModel": ".core.layout.body_model",
    "JointModel": ".core.layout.joints",
    "Primitive": ".core.layout.primitive",
    "ContactModel": ".interactions.contact",
    "STFLIPSettings": ".domains.fluid.stflip",
    **dict.fromkeys(
        (
            "MPMSettings",
            "MPMMaterial",
            "MPMSand",
            "MPMSnow",
            "MPMClay",
            "MPMPaper",
            "MPMRod",
        ),
        ".domains.mpm.particles",
    ),
    "Topology": ".api.topology",
    **dict.fromkeys(("ContactSettings", "Model"), ".api.model"),
    **dict.fromkeys(
        ("AffineMaterial", "ShellMaterial", "SolidMaterial", "Plasticity"),
        ".api.materials",
    ),
    **dict.fromkeys(("RodMaterial", "FibericFEM"), ".api.fiberic_fem"),
    "CosseratMaterial": ".core.layout.cosserat",
    **dict.fromkeys(
        ("Simulation", "SimulationCfg", "SolverSettings", "World"), ".api.simulation"
    ),
    **dict.fromkeys(
        (
            "ClothCfg",
            "ClothGridCfg",
            "PlaneCfg",
            "SceneCfg",
            "SolidCfg",
            "RodCfg",
            "MPMCfg",
            "STFLIPCfg",
            "TriangleMeshCfg",
            "URDFCfg",
            "MJCFCfg",
            "MeshCfg",
            "FiberRodCfg",
        ),
        ".api.scene",
    ),
}
__all__ = [
    "AffineMaterial",
    "BodyModel",
    "ClothCfg",
    "ClothGridCfg",
    "ContactModel",
    "ContactSettings",
    "CosseratMaterial",
    "FiberRodCfg",
    "FibericFEM",
    "JointModel",
    "MJCFCfg",
    "MPMCfg",
    "MPMClay",
    "MPMMaterial",
    "MPMPaper",
    "MPMRod",
    "MPMSand",
    "MPMSettings",
    "MPMSnow",
    "MeshCfg",
    "Model",
    "PlaneCfg",
    "Plasticity",
    "Primitive",
    "RodCfg",
    "RodMaterial",
    "STFLIPCfg",
    "STFLIPSettings",
    "SceneCfg",
    "ShellMaterial",
    "Simulation",
    "SimulationCfg",
    "SolidCfg",
    "SolidMaterial",
    "SolverSettings",
    "Topology",
    "TriangleMeshCfg",
    "URDFCfg",
    "World",
]


def __getattr__(name: str) -> object:
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_modules[name], "enjade")
    globals()[name] = value = getattr(module, name)
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
