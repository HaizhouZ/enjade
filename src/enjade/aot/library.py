# ruff: noqa: E741
"""Load CuTe native AOT modules without recompiling kernels."""

import ctypes
import json
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from cutlass.runtime import ExternalBinaryModule, load_module

from enjade.aot.install import ARTIFACT_ABI, artifact_path


def load_support(name, *, mode=ctypes.DEFAULT_MODE):
    from enjade.aot.dispatch import artifact_directory

    support = artifact_directory("pcg_artifacts")
    info = json.loads((support / "manifest.json").read_text())["kernels"][name]
    path = artifact_path(support, info)
    return ctypes.CDLL(str(path.resolve()), mode=mode)


@lru_cache(maxsize=1)
def load_runtime():
    return load_support("runtime", mode=ctypes.RTLD_GLOBAL)


class NativeKernel(Protocol):
    def __call__(self, *args): ...


class Library:
    """An explicit artifact inventory; missing/incompatible builds are errors."""

    directory: Path
    manifest: dict
    modules: list[object]
    kernels: list[NativeKernel]

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["abi_version"] != ARTIFACT_ABI:
            raise RuntimeError(
                f"EnJade requires artifact ABI {ARTIFACT_ABI}; rebuild the kernel library"
            )
        from enjade.common.runtime import device_properties

        props = device_properties()
        arch = f"sm_{props.major}{props.minor}"
        if self.manifest["architecture"] != arch:
            raise RuntimeError(
                f"Library target {self.manifest['architecture']} does not match {arch}"
            )
        modules = (*self.manifest.get("modules", ()), *self.manifest.get("required_modules", ()))
        if any(name.startswith("solver._hybrid_dat.") for name in modules):
            from enjade.aot.hybrid_inventory import verify_hybrid_inventory

            verify_hybrid_inventory(self.directory, self.manifest, arch)
        load_runtime()
        self.modules = []
        self.kernels = []
        loaded: dict[str, tuple[ExternalBinaryModule, tuple[str, int | None]]] = {}
        for entry in self.manifest["kernels"].values():
            filename = entry["file"]
            signature = (entry["sha256"], entry.get("bytes"))
            if filename in loaded:
                module, expected = loaded[filename]
                if signature != expected:
                    raise RuntimeError(f"Conflicting native artifact metadata: {filename}")
            else:
                path = artifact_path(self.directory, entry)
                module = load_module(str(path))
                loaded[filename] = module, signature
                self.modules.append(module)
            self.kernels.append(module[entry["entry"]])
