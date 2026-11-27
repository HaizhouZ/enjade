"""Explicit native specializations, normalized without Cartesian expansion."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, get_args
import importlib
import inspect

import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda


class VariantFactory(Protocol):
    def __call__(self, *args, **kwargs): ...


def variant_suffix(choices):
    values = [str(value).lower() for value in choices]
    if any(not value.replace("_", "").isalnum() for value in values):
        raise ValueError(f"Unsupported variant filename: {choices}")
    return "__" + "_".join(values) if values else ""


def variants(*choices, policy="jit"):
    def declare(factory):
        # Omitted defaults and explicit defaults describe the same specialization.
        # Only declared compile-time arguments participate in this key.
        signature = compile_signature(factory)
        unique = {}
        for choice in choices:
            bound = signature.bind(*choice)
            bound.apply_defaults()
            normalized = tuple(bound.arguments.values())
            key = tuple((type(value), value) for value in normalized)
            unique.setdefault(key, normalized)
        factory.aot_choices = tuple(unique.values())
        factory.aot_policy = policy
        return factory
    return declare


def compile_signature(factory):
    signature = inspect.signature(factory, eval_str=True)
    runtime_types = (cute.Tensor, cute.Pointer, cuda.CUstream, cutlass.Boolean,
                     cutlass.Int32, cutlass.Uint32, cutlass.Int64, cutlass.Uint64,
                     cutlass.Float32, cutlass.Float64)

    def runtime(annotation):
        members = get_args(annotation)
        if members and type(None) in members:
            members = tuple(member for member in members if member is not type(None))
            return len(members) == 1 and members[0] in runtime_types
        return annotation in runtime_types

    return signature.replace(parameters=[
        parameter for name, parameter in signature.parameters.items()
        if name not in ("self", "this")
        and not runtime(parameter.annotation)
    ])


@dataclass(frozen=True)
class Entry:
    choices: tuple
    policy: str
    operation: str
    factory: VariantFactory

    def lower(self):
        """Return the original native callable and its compile-time arguments."""
        return self.factory, self.choices

    @property
    def name(self):
        return self.operation.replace(".", "_") + variant_suffix(self.choices)

    @property
    def signature(self):
        parameters = compile_signature(self.factory).parameters
        result: dict[str, object] = dict(parameters=list(parameters), defaults={
            name: p.default for name, p in parameters.items()
            if p.default is not inspect.Parameter.empty
        })
        return result


def entries(module_names=None):
    root = Path(__file__).resolve().parents[1]
    result = []
    for path in sorted(root.rglob("*.py")):
        module_name = ".".join(path.relative_to(root).with_suffix("").parts)
        if module_names is not None and module_name not in module_names:
            continue
        if "@variants(" not in path.read_text():
            continue
        module = importlib.import_module("vertex_lab." + module_name)
        for name, factory in tuple(vars(module).items()):
            if not hasattr(factory, "aot_choices"):
                continue
            if factory.__module__ != module.__name__:
                continue
            seen = set()
            for choices in factory.aot_choices:
                if choices in seen:
                    raise ValueError(f"Duplicate variant: {module_name}.{name} {choices}")
                seen.add(choices)
                result.append(Entry(choices, factory.aot_policy, module_name + "." + name, factory))
    return result
