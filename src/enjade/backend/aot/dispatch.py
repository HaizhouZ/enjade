"""Compiler-free kernel selection using generated artifact metadata."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enjade.backend.aot import _program_types as exports


def _native_build():
    """Return the active build root, or None for a packaged installation."""
    override = os.getenv("VERTEX_NATIVE_DIR")
    if override:
        return Path(override)
    root = Path(__file__).resolve().parents[4]
    return root / "build/native" if (root / "pyproject.toml").is_file() else None


def artifact_directory(kind: str = "artifacts"):
    build = _native_build()
    return build / kind if build is not None else Path(__file__).with_name(kind)


@lru_cache(maxsize=1)
def runtime_library():
    from enjade.backend.aot.library import Library

    override = os.getenv("VERTEX_KERNEL_LIBRARY")
    directory = Path(override) if override is not None else artifact_directory()
    if not (directory / "manifest.json").is_file():
        raise RuntimeError(
            "EnJade kernels are missing. Build with `python -m build --wheel` "
            "or install a matching GPU wheel. Runtime compilation is disabled."
        )
    return Library(directory)


@lru_cache(maxsize=1)
def programs() -> exports.Programs:
    """Load the build-generated typed exports once, before scene binding."""
    import importlib.util
    import sys

    library = runtime_library()
    path = library.bindings_path
    spec = importlib.util.spec_from_file_location(
        "enjade.backend.aot._native_programs", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load native kernel bindings from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.bind(library)


# Keep the complete inventory private to the loader. Tach controls each grant.


@lru_cache(maxsize=1)
def affine_kernels() -> exports.SolverAssemblyAffineSystemPrograms:
    return programs().solver.assembly.affine_system


@lru_cache(maxsize=1)
def assembly_setup_kernels() -> exports.SolverAssemblyElementInitPrograms:
    return programs().solver.assembly.element_init


@lru_cache(maxsize=1)
def backend_kernels() -> exports.BackendPrograms:
    return programs().backend


@lru_cache(maxsize=1)
def contact_kernels() -> exports.InteractionsContactPrograms:
    return programs().interactions.contact


@lru_cache(maxsize=1)
def control_kernels() -> exports.DomainsRigidControlPrograms:
    return programs().domains.rigid.control


@lru_cache(maxsize=1)
def core_kernels() -> exports.CorePrograms:
    return programs().core


@lru_cache(maxsize=1)
def dat_kernels() -> exports.SolverHybridDatPrograms:
    return programs().solver.hybrid_dat


@lru_cache(maxsize=1)
def elasticity_kernels() -> exports.DomainsFemElasticityKernelPrograms:
    return programs().domains.fem.elasticity.kernel


@lru_cache(maxsize=1)
def execution_kernels() -> exports.ExecutionPrograms:
    return programs().execution


@lru_cache(maxsize=1)
def fem_kernels() -> exports.DomainsFemPrograms:
    return programs().domains.fem


@lru_cache(maxsize=1)
def fluid_kernels() -> exports.DomainsFluidPrograms:
    return programs().domains.fluid


@lru_cache(maxsize=1)
def fluid_solid_kernels() -> exports.InteractionsFluidSolidPrograms:
    return programs().interactions.fluid_solid


@lru_cache(maxsize=1)
def joint_kernels() -> exports.InteractionsJointPrograms:
    return programs().interactions.joint


@lru_cache(maxsize=1)
def linesearch_kernels() -> exports.SolverLinesearchPrograms:
    return programs().solver.linesearch


@lru_cache(maxsize=1)
def local_kernels() -> exports.SolverAssemblyMaterialHistoryPrograms:
    return programs().solver.assembly.material_history


@lru_cache(maxsize=1)
def mpm_kernels() -> exports.DomainsMpmPrograms:
    return programs().domains.mpm


@lru_cache(maxsize=1)
def rigid_kernels() -> exports.DomainsRigidPrograms:
    return programs().domains.rigid


@lru_cache(maxsize=1)
def scheduler_kernels() -> exports.ExecutionSchedulerPrograms:
    return programs().execution.scheduler


@lru_cache(maxsize=1)
def shell_kernels() -> tuple[
    exports.CoreOperatorsMpmShellPredictKernelPrograms,
    exports.CoreOperatorsMpmShellStrainKernelPrograms,
]:
    operators = programs().core.operators
    return operators.mpm_shell_predict.kernel, operators.mpm_shell_strain.kernel


@lru_cache(maxsize=1)
def solver_kernels() -> exports.SolverPrograms:
    return programs().solver


@lru_cache(maxsize=1)
def vertex_kernels() -> exports.SolverVertexPrograms:
    return programs().solver.vertex
