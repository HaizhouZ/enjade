"""Explicit native specializations, normalized without Cartesian expansion."""
from typing import get_args
import inspect

import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda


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


def worker_kernel(kernel, threads, *choices):
    @variants(*(choices or ((),)))
    @kernel_launcher(kernel)
    @cute.jit
    def launch(*args):
        a = launch.arguments(*args)
        kernel(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(threads, 1, 1), stream=a.stream)

    launch.__name__ = kernel.__name__.lstrip("_")
    launch.__module__ = kernel.__module__
    return launch


def linear_kernel(kernel, count, *choices, tile=128):
    """Launch 128 threads per block over a tensor's first dimension or a computed count."""
    @kernel_launcher(kernel)
    @cute.jit
    def launch(*args):
        a = launch.arguments(*args)
        if cutlass.const_expr(isinstance(count, str)):
            n = cute.size(getattr(a, count), mode=[0])
        else:
            n = count(a)
        if n > 0:
            blocks = n if cutlass.const_expr(tile == 1) else cute.ceil_div(n, tile)
            kernel(*args[:-1]).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=a.stream)

    launch.__name__ = kernel.__name__.lstrip("_")
    launch.__module__ = kernel.__module__
    return variants(*(choices or ((),)))(launch)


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


def _tensor(dtype, rank):
    return cute.runtime.make_fake_tensor(
        dtype, tuple(cute.sym_int32() for _ in range(rank)),
        (*[cute.sym_int64() for _ in range(rank - 1)], 1),
    )


def descriptor_arguments(choices, descriptors):
    """Build positional AOT arguments from scalar types and (dtype, rank) entries."""
    from cutlass.runtime import make_fake_stream

    dtypes = {"int32": cutlass.Int32, "uint32": cutlass.Uint32, "int64": cutlass.Int64,
              "float32": cutlass.Float32, "float64": cutlass.Float64}
    values = list(choices)
    for entry in descriptors:
        if isinstance(entry, tuple):
            dtype, rank = entry
            if dtype == "variant":
                dtype = choices[0]
            values.append(_tensor(dtypes[dtype] if isinstance(dtype, str) else dtype, rank))
        else:
            values.append(entry(0))
    return (*values, make_fake_stream())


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
        if dtype in (cute.Tensor, cute.Pointer):
            rank, kind = layout(name)
            scalar = {"i": cutlass.Int32, "u": cutlass.Uint32, "f": cutlass.Float32, "d": cutlass.Float64,
                      "i64": cutlass.Int64, "b": cutlass.Uint8, "u64": cutlass.Uint64}[kind]
            values.append(_tensor(scalar, rank) if dtype is cute.Tensor else
                          cute.runtime.make_ptr(scalar, 0, cute.AddressSpace.gmem))
        elif dtype is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            values.append(dtype(0))
    return tuple(values)


def variants(*choices):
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
