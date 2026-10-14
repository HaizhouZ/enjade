"""Compiler-free kernel selection using generated artifact metadata."""

from functools import lru_cache
import json
import os
from pathlib import Path


def dispatch_key(operation, choices):
    return operation + ":" + json.dumps(choices, separators=(",", ":"))


def artifact_directory(kind="artifacts"):
    override = os.environ.get("VERTEX_NATIVE_DIR")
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

    directory = Path(os.environ.get("VERTEX_KERNEL_LIBRARY", artifact_directory()))
    if not (directory / "manifest.json").is_file():
        raise RuntimeError(
            "Vertex Lab kernels are missing. Build with `python -m build --wheel` "
            "or install a matching GPU wheel. Runtime compilation is disabled."
        )
    return Library(directory)


def kernel(operation, *args, **kwargs):
    return runtime_library().select(operation, *args, **kwargs)


def argument_names(kernel):
    return kernel.argument_names
