"""Compiler-free kernel selection using generated artifact metadata."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enjade.aot._program_types import Programs


def _native_build():
    """Return the active build root, or None for a packaged installation."""
    override = os.getenv("VERTEX_NATIVE_DIR")
    if override:
        return Path(override)
    root = Path(__file__).resolve().parents[3]
    return root / "build/native" if (root / "pyproject.toml").is_file() else None


def artifact_directory(kind="artifacts"):
    build = _native_build()
    return build / kind if build is not None else Path(__file__).with_name(kind)


@lru_cache(maxsize=1)
def runtime_library():
    from enjade.aot.library import Library

    override = os.getenv("VERTEX_KERNEL_LIBRARY")
    directory = Path(override) if override is not None else artifact_directory()
    if not (directory / "manifest.json").is_file():
        raise RuntimeError(
            "EnJade kernels are missing. Build with `python -m build --wheel` "
            "or install a matching GPU wheel. Runtime compilation is disabled."
        )
    return Library(directory)


@lru_cache(maxsize=1)
def programs() -> Programs:
    """Load the build-generated typed exports once, before scene binding."""
    import importlib.util
    import sys

    from enjade.aot.install import artifact_path

    library = runtime_library()
    try:
        bindings = library.manifest["bindings"]
    except KeyError:
        raise RuntimeError("Typed native exports are missing; rebuild the library")
    path = artifact_path(library.directory, bindings)
    spec = importlib.util.spec_from_file_location("enjade.aot._native_programs", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load native kernel bindings from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.bind(library)
