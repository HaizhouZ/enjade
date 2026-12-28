"""EnJade public API. Load simulation modules on first use."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model.cohesion import BondedSheets as BondedSheets, CohesiveLaw as CohesiveLaw
    from .model.cosserat import (
        CosseratMaterial as CosseratMaterial,
        CosseratRod as CosseratRod,
    )
    from .model.fiberic_fem import FibericFEM as FibericFEM, RodMaterial as RodMaterial
    from .model.materials import (
        Plasticity as Plasticity,
        ShellMaterial as ShellMaterial,
        SolidMaterial as SolidMaterial,
    )
    from .model.modeling import (
        ClothCfg as ClothCfg,
        ClothGridCfg as ClothGridCfg,
        PlaneCfg as PlaneCfg,
        SceneCfg as SceneCfg,
        SolidCfg as SolidCfg,
        RodCfg as RodCfg,
        MPMCfg as MPMCfg,
        STFLIPCfg as STFLIPCfg,
        TriangleMeshCfg as TriangleMeshCfg,
        URDFCfg as URDFCfg,
    )
    from .model.particles import (
        MPMAlgo as MPMAlgo,
        MPMClay as MPMClay,
        MPMMaterial as MPMMaterial,
        MPMSand as MPMSand,
        MPMSettings as MPMSettings,
        MPMSnow as MPMSnow,
    )
    from .model.scene import (
        ContactSettings as ContactSettings,
        Model as Model,
        tetrahedron as tetrahedron,
    )
    from .model.topology import Topology as Topology
    from .solver.stflip import STFLIPSettings as STFLIPSettings
    from .solver.rod import CudaRod as CudaRod
    from .solver.runtime import (
        Simulation as Simulation,
        SimulationCfg as SimulationCfg,
        SolverSettings as SolverSettings,
        World as World,
    )

_modules = {
    "STFLIPSettings": ".solver.stflip",
    "CudaRod": ".solver.rod",
    **dict.fromkeys(
        ("MPMAlgo", "MPMSettings", "MPMMaterial", "MPMSand", "MPMSnow", "MPMClay"),
        ".model.particles",
    ),
    "Topology": ".model.topology",
    **dict.fromkeys(("BondedSheets", "CohesiveLaw"), ".model.cohesion"),
    **dict.fromkeys(("ContactSettings", "Model", "tetrahedron"), ".model.scene"),
    **dict.fromkeys(("ShellMaterial", "SolidMaterial", "Plasticity"), ".model.materials"),
    **dict.fromkeys(("RodMaterial", "FibericFEM"), ".model.fiberic_fem"),
    **dict.fromkeys(("CosseratRod", "CosseratMaterial"), ".model.cosserat"),
    **dict.fromkeys(
        ("Simulation", "SimulationCfg", "SolverSettings", "World"), ".solver.runtime"
    ),
    **dict.fromkeys(
        (
            "ClothCfg",
            "ClothGridCfg",
            "PlaneCfg",
            "SceneCfg", "SolidCfg", "RodCfg", "MPMCfg", "STFLIPCfg",
            "TriangleMeshCfg",
            "URDFCfg",
        ),
        ".model.modeling",
    ),
}
__all__ = sorted(_modules)


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_modules[name], __name__)
    globals()[name] = value = getattr(module, name)
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
