"""Compiler-free kernel selection using generated artifact metadata."""

from __future__ import annotations

import ctypes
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


def native_fields(*groups):
    """Expand consecutive same-type fields in native declaration order."""
    return [(name, dtype) for dtype, names in groups for name in names.split()]


def native_pointers(*buffers):
    """Borrow tensor addresses in ABI order. Callers retain the underlying buffers."""
    return tuple(None if buf is None else buf.data_ptr() for buf in buffers)


def _cuda_status(code, function, args):
    if code:
        from enjade.common.runtime import raise_cuda_error

        raise_cuda_error(function.__name__, code)
    return code


def cuda_entry(function, *arguments):
    """Bind an entry returning cudaError_t. Size queries and destructors are separate."""
    function.argtypes = arguments
    function.restype = ctypes.c_int
    function.errcheck = _cuda_status
    return function


def solver_library(name, **entries):
    """Load one CMake solver module from the same build as the AOT artifacts."""
    build = _native_build()
    if build is None:
        path = Path(__file__).resolve().parents[1] / "solver" / f"_{name}.so"
    else:
        path = build / f"{name}.so"
    lib = ctypes.CDLL(str(path))
    for symbol, arguments in entries.items():
        cuda_entry(getattr(lib, symbol), *arguments)
    return lib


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
