# ruff: noqa: E741
"""Load native TileLang artifacts without importing the TileLang compiler."""

import ctypes
import hashlib
import json
from pathlib import Path
import torch
import tvm_ffi


class NativeKernel:
    def __init__(self, module, entry):
        self.function = module[entry.get("entry", "main")]
        self.argument_names = tuple(entry.get("arguments", ()))
        self.source_hash = entry["input_sha256"]

    def __call__(self, *args):
        with tvm_ffi.use_torch_stream():
            return self.function(*args)

    def get_kernel_source(self):
        # Runtime consumers use this identity for diagnostics, not compilation.
        return self.source_hash


class Library:
    """An explicit artifact inventory; missing/incompatible builds are errors."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["abi_version"] != 2:
            raise RuntimeError(
                "Vertex Lab requires artifact ABI 2 (surface query lists and coverage masks); rebuild the kernel library"
            )
        arch = "sm_" + "".join(map(str, torch.cuda.get_device_capability()))
        if self.manifest["architecture"] != arch:
            raise RuntimeError(
                f"Library target {self.manifest['architecture']} does not match {arch}"
            )
        self.runtime_libraries = []
        # TileLang's development runtime may already own these registrations.
        # Loading a second copy aborts in its static initializers. The deployed
        # compiler-free process loads the bundled runtime exactly once.
        runtime_loaded = (
            tvm_ffi.get_global_func(
                "ffi.Module.load_from_bytes.cuda", allow_missing=True
            )
            is not None
        )
        for entry in self.manifest["runtime_libraries"]:
            path = self.directory / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Invalid runtime artifact: {path.name}")
            if not runtime_loaded:
                self.runtime_libraries.append(
                    ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL)
                )
        self.modules = {}
        self.functions = {}
        self.dispatch = {}
        for name, entry in self.manifest["kernels"].items():
            path = self.directory / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Invalid native artifact: {name}")
            module = tvm_ffi.load_module(path)
            self.modules[name] = module
            self.functions[name] = NativeKernel(module, entry)
            if "operation" in entry:
                from vertex_lab.aot.dispatch import dispatch_key

                key = dispatch_key(entry["operation"], entry["choices"])
                if key in self.dispatch:
                    raise RuntimeError(f"Duplicate native operation: {key}")
                self.dispatch[key] = name

    def __getitem__(self, name):
        return self.functions[name]

    def select(self, operation, *args, **kwargs):
        signature = self.manifest["operations"][operation]
        parameters = signature["parameters"]
        if len(args) > len(parameters):
            raise TypeError(f"Too many choices for {operation}")
        values = signature["defaults"] | dict(zip(parameters, args))
        for key, value in kwargs.items():
            if key not in parameters or key in parameters[: len(args)]:
                raise TypeError(f"Invalid or repeated choice {key} for {operation}")
            values[key] = value
        if len(values) != len(parameters):
            raise TypeError(f"Missing choices for {operation}")
        return self.resolve(operation, tuple(values[key] for key in parameters))

    def resolve(self, operation, choices):
        from vertex_lab.aot.dispatch import dispatch_key

        key = dispatch_key(operation, choices)
        if key not in self.dispatch:
            raise RuntimeError(
                f"The installed native library does not contain {key}. "
                "Install a matching library build; runtime JIT is disabled."
            )
        return self[self.dispatch[key]]


def artifact_directory():
    from vertex_lab.aot.dispatch import artifact_directory as directory

    return directory("pcg_artifacts")
