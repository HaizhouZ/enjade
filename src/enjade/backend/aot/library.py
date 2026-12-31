"""Load CuTe native AOT modules without recompiling kernels."""

from __future__ import annotations

import ctypes
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from cutlass.base_dsl.jit_executor import JitExecutor

    from enjade.backend.aot.bindings import Manifest

    class PointerFactory(Protocol):
        def make_ptr(
            self,
            dtype: type[cute.Numeric],
            value: int,
            mem_space: cute.AddressSpace,
            /,
            assumed_align: int | None = None,
        ) -> cute.Pointer: ...


from cutlass import cute
from cutlass.runtime import load_module

from enjade.backend.aot.install import artifact_path, validate_inventory, verified_files


def native_pointer(
    dtype: type[cute.Numeric],
    address: int,
    space: cute.AddressSpace,
    assumed_align: int,
    *,
    factory: PointerFactory = cute.runtime,
) -> cute.Pointer:
    """Build the integer-address pointer ABI shared by AOT and live tensor views."""
    return factory.make_ptr(dtype, address, space, assumed_align=assumed_align)


def load_support(name: str, *, mode: int = ctypes.DEFAULT_MODE) -> ctypes.CDLL:
    from enjade.backend.aot.dispatch import artifact_directory

    support = artifact_directory("pcg_artifacts")
    info = json.loads((support / "manifest.json").read_text())["kernels"][name]
    path = artifact_path(support, info)
    return ctypes.CDLL(str(path.resolve()), mode=mode)


@lru_cache(maxsize=1)
def load_runtime():
    return load_support("runtime", mode=ctypes.RTLD_GLOBAL)


class NativeStream(Protocol):
    """Driver handle kept alive until the packed CUDA launch returns."""

    def __int__(self) -> int: ...
    def getPtr(self) -> int: ...


class NativeKernel(Protocol):
    """Only the native executor and the ABI packing operations needed by BoundLaunch."""

    def to(self) -> JitExecutor: ...
    def generate_execution_args(
        self, *args: object
    ) -> tuple[Sequence[int | ctypes.c_void_p], Sequence[object]]: ...


class Library:
    """An explicit artifact inventory; missing/incompatible builds are errors."""

    directory: Path
    bindings_path: Path
    manifest: Manifest
    modules: list[object]
    kernels: list[NativeKernel]
    arguments: dict[int, tuple[str, ...]]

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        bindings = validate_inventory(self.manifest)
        from enjade.backend.runtime import device_properties

        props = device_properties()
        arch = f"sm_{props.major}{props.minor}"
        if self.manifest["architecture"] != arch:
            raise RuntimeError(
                f"Library target {self.manifest['architecture']} does not match {arch}"
            )
        entries = self.manifest["kernels"].values()
        files = verified_files(self.directory, [*entries, bindings])
        self.bindings_path = files.pop(bindings["file"])
        load_runtime()
        loaded = {name: load_module(str(path)) for name, path in files.items()}
        self.modules = list(loaded.values())
        self.kernels = []
        for entry in entries:
            assert "file" in entry
            self.kernels.append(loaded[entry["file"]][entry["entry"]])
        self.arguments = {
            id(kernel): tuple(entry["arguments"])
            for kernel, entry in zip(self.kernels, entries, strict=True)
        }
