"""Compiler-free kernel selection using generated artifact metadata."""
from __future__ import annotations


import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vertex_lab.aot._program_types import Programs


def artifact_directory(kind="artifacts"):
    override = os.getenv("VERTEX_NATIVE_DIR")
    if override:
        return Path(override) / kind
    # A source checkout uses the same CMake output as the wheel build.
    root = Path(__file__).resolve().parents[3]
    if (root / "pyproject.toml").is_file():
        return root / "build/native" / kind
    return Path(__file__).with_name(kind)


@lru_cache(maxsize=1)
def runtime_library():
    from vertex_lab.aot.library import Library

    override = os.getenv("VERTEX_KERNEL_LIBRARY")
    directory = Path(override) if override is not None else artifact_directory()
    if not (directory / "manifest.json").is_file():
        raise RuntimeError(
            "Vertex Lab kernels are missing. Build with `python -m build --wheel` "
            "or install a matching GPU wheel. Runtime compilation is disabled."
        )
    return Library(directory)


@lru_cache(maxsize=1)
def programs() -> Programs:
    """Load the build-generated typed exports once, before scene binding."""
    import importlib.util
    import sys

    from vertex_lab.aot.install import artifact_path

    library = runtime_library()
    try:
        bindings = library.manifest["bindings"]
    except KeyError:
        raise RuntimeError("Typed native exports are missing; rebuild the library")
    path = artifact_path(library.directory, bindings)
    spec = importlib.util.spec_from_file_location(
        "vertex_lab.aot._native_programs", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load native kernel bindings from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.bind(library)
