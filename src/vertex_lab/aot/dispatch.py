"""Compiler-free program selection. Development compilation is explicit."""

from functools import lru_cache
import json
import os
from pathlib import Path


def dispatch_key(operation, choices):
    return operation + ":" + json.dumps(choices, separators=(",", ":"))


@lru_cache(maxsize=1)
def runtime_library():
    from .library import Library

    directory = os.environ.get("VERTEX_KERNEL_LIBRARY")
    if directory is None:
        directory = Path(__file__).with_name("artifacts")
    if not (Path(directory) / "manifest.json").is_file():
        raise RuntimeError(
            "Vertex Lab native kernels are not installed. Build/install the GPU "
            "artifact package or set VERTEX_KERNEL_LIBRARY to its directory. "
            "Runtime compilation is disabled."
        )
    return Library(directory)


class Program:
    """An operation's fixed compilation choices, independent of scene data."""

    def __init__(self, module, factory, parameters=(), defaults=(), policy="jit"):
        self.module = module
        self.factory = factory
        self.parameters = tuple(parameters)
        self.defaults = tuple(defaults)
        self.policy = policy
        self.operation = module + "." + factory

    def choices(self, *args, **kwargs):
        if len(args) > len(self.parameters):
            raise TypeError(f"Too many choices for {self.operation}")
        values = (
            dict(zip(self.parameters[-len(self.defaults) :], self.defaults))
            if self.defaults
            else {}
        )
        values.update(zip(self.parameters, args))
        for key, value in kwargs.items():
            if key not in self.parameters or key in self.parameters[: len(args)]:
                raise TypeError(
                    f"Invalid or repeated choice {key} for {self.operation}"
                )
            values[key] = value
        if len(values) != len(self.parameters):
            raise TypeError(f"Missing choices for {self.operation}")
        return tuple(values[key] for key in self.parameters)

    def __call__(self, *args, **kwargs):
        choices = self.choices(*args, **kwargs)
        if os.environ.get("VERTEX_KERNEL_MODE") == "development":
            return self._development_kernel(choices)
        return runtime_library().resolve(self.operation, choices)

    @lru_cache(maxsize=None)
    def _development_kernel(self, choices):
        # Reached only by explicit developer opt-in, never missing-artifact fallback.
        import importlib

        backend = importlib.import_module("vertex_lab.tile_backend")
        factory = getattr(
            importlib.import_module("vertex_lab." + self.module), self.factory
        )
        return getattr(backend, self.policy)(factory)(*choices)
