"""EnJade public API. Load simulation modules on first use."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model.materials import ShellMaterial, SolidMaterial
    from .model.modeling import ClothCfg, ClothGridCfg, PlaneCfg, SceneCfg, SolidCfg, TriangleMeshCfg, URDFCfg
    from .model.scene import ContactSettings, Model, tetrahedron
    from .solver.runtime import Simulation, SimulationCfg, SolverSettings, World

__all__ = ["ContactSettings", "Model", "ShellMaterial", "SolidMaterial",
           "Simulation", "SimulationCfg", "SolverSettings", "World", "tetrahedron",
           "ClothCfg", "ClothGridCfg", "PlaneCfg", "SceneCfg", "SolidCfg", "TriangleMeshCfg", "URDFCfg"]

_modules = {
    "World": ".solver.runtime",
    "ShellMaterial": ".model.materials",
    "SolidMaterial": ".model.materials",
    **dict.fromkeys(("ClothCfg", "ClothGridCfg", "PlaneCfg", "SceneCfg", "SolidCfg", "TriangleMeshCfg", "URDFCfg"), ".model.modeling"),
    "Simulation": ".solver.runtime",
    "SimulationCfg": ".solver.runtime",
    "SolverSettings": ".solver.runtime",
}


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_modules.get(name, ".model.scene"), __name__)
    globals()[name] = value = getattr(module, name)
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
