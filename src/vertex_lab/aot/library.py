# ruff: noqa: E741
"""Load native TileLang artifacts without importing the TileLang compiler."""

import ctypes
from importlib.metadata import PackageNotFoundError, distribution
import json
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import tvm_ffi

from vertex_lab.aot.install import ARTIFACT_ABI, artifact_path


@lru_cache(maxsize=None)
def load_runtime(directory=None):
    from vertex_lab.aot.dispatch import artifact_directory

    directory = Path(directory) if directory is not None else artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    loaded = tvm_ffi.get_global_func(
        "runtime.TVMTensorAllocWithScope", allow_missing=True
    )
    libraries = []
    entries = manifest["runtime_libraries"]
    # Installed packages contain their own verified runtime. Build trees may only
    # contain the manifest and use the TileLang installation that built them.
    if any((directory / entry["file"]).exists() for entry in entries):
        runtime_directory = directory
    else:
        try:
            runtime_directory = Path(distribution("tilelang").locate_file("tilelang/lib"))
        except PackageNotFoundError:
            runtime_directory = directory
    try:
        paths = [
            artifact_path(runtime_directory, entry)
            for entry in entries
        ]
    except (OSError, RuntimeError) as error:
        if runtime_directory != directory:
            raise RuntimeError(
                "Installed TileLang runtime does not match the precompiled kernels"
            ) from error
        raise
    if loaded is None:
        libraries.extend(
            ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL) for path in paths
        )
    if tvm_ffi.get_global_func("vertex.tensor_view", allow_missing=True) is None:
        support = artifact_directory("pcg_artifacts")
        info = json.loads((support / "manifest.json").read_text())["kernels"]["runtime"]
        path = artifact_path(support, info)
        libraries.append(ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL))
    return libraries


class NativeKernel(Protocol):
    def __call__(self, *args): ...


class Library:
    """An explicit artifact inventory; missing/incompatible builds are errors."""

    directory: Path
    manifest: dict
    runtime_libraries: list[ctypes.CDLL]
    modules: list[tvm_ffi.Module]
    kernels: list[NativeKernel]

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["abi_version"] != ARTIFACT_ABI:
            raise RuntimeError(
                f"Vertex Lab requires artifact ABI {ARTIFACT_ABI}; rebuild the kernel library"
            )
        from vertex_lab.common.runtime import device_properties

        props = device_properties()
        arch = f"sm_{props.major}{props.minor}"
        if self.manifest["architecture"] != arch:
            raise RuntimeError(
                f"Library target {self.manifest['architecture']} does not match {arch}"
            )
        self.runtime_libraries = load_runtime(self.directory)
        self.modules = []
        self.kernels = []
        for entry in self.manifest["kernels"].values():
            path = artifact_path(self.directory, entry)
            module = tvm_ffi.load_module(path)
            self.modules.append(module)
            self.kernels.append(module[entry["entry"]])
