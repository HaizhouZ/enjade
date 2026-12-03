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


def kernel_launcher(kernel, *, omit=()):
    """Reuse the device signature for a flat CuTe launcher plus its stream.

    Omitted arguments are supplied by the launcher at compile time. The
    named tuple only exists during tracing, never during graph replay.
    """
    from collections import namedtuple

    signature = inspect.signature(kernel, eval_str=True)
    parameters = [p for name, p in signature.parameters.items() if name not in omit]
    parameters.append(inspect.Parameter("stream", inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                        annotation=cuda.CUstream))
    signature = signature.replace(parameters=parameters)

    def decorate(launcher):
        inspect.unwrap(launcher).__signature__ = signature
        launcher.arguments = namedtuple("Launch", signature.parameters)
        return launcher

    return decorate


def batched_kernel(kernel, tensor, *choices, jobs=None, tile=128, threads=128, guard=False):
    """Use one block per world for tile=None, otherwise one grid row per world."""
    @kernel_launcher(kernel)
    @cute.jit
    def launch(*args):
        a = launch.arguments(*args)
        batch = getattr(a, tensor)
        worlds = cute.size(batch, mode=[0])
        if cutlass.const_expr(tile is None):
            blocks, worlds = worlds, 1
        elif cutlass.const_expr(jobs is None):
            blocks = cute.ceil_div(cute.size(batch, mode=[1]), tile)
        else:
            blocks = getattr(a, jobs)
        width = a.threads if cutlass.const_expr(threads is None) else threads
        if not guard or (blocks > 0 and worlds > 0):
            kernel(*args[:-1]).launch(grid=[blocks, worlds, 1], block=[width, 1, 1], stream=a.stream)

    launch.__name__ = kernel.__name__.lstrip("_")
    launch.__module__ = kernel.__module__
    return variants(*(choices or ((),)))(launch)


def kernel_exports(prefix, *functions):
    for function in functions:
        for choices in function.aot_choices:
            yield function, choices, "_".join((prefix, function.__name__, *(str(v).lower() for v in choices)))


def tensor_arguments(function, choices, layout, enabled=None):
    """Build row-major AOT descriptors in declaration order, omitting inactive optional tensors."""
    from cutlass.runtime import make_fake_stream

    values = list(choices)
    parameters = inspect.signature(function, eval_str=True).parameters
    for name, parameter in list(parameters.items())[len(choices):]:
        dtype = parameter.annotation
        members = get_args(dtype)
        if type(None) in members:
            if not enabled(name):
                values.append(None)
                continue
            dtype, = (item for item in members if item is not type(None))
        if dtype is cute.Tensor:
            rank, kind = layout(name)
            values.append(cute.runtime.make_fake_tensor(
                {"i": cutlass.Int32, "u": cutlass.Uint32, "f": cutlass.Float32, "i64": cutlass.Int64}[kind],
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif dtype is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            values.append(dtype(0))
    return tuple(values)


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
