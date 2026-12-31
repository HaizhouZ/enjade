"""Runtime contact data and scheduling for native AOT kernels."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from operator import attrgetter

from enjade.backend import runtime as gpu


def tensor_views(*tensors: gpu.Tensor):
    """Bind row-major contact buffers along their innermost dimension."""
    return tuple(t.as_cute() for t in tensors)


@lru_cache(maxsize=256)
def _field_layout(fields: tuple[str, ...], disabled: frozenset[str]):
    """Cache immutable AOT argument paths across worlds, never owners or tensor addresses."""
    paths: list[str] = []
    for key in fields:
        if key.startswith("arg_"):
            field = key[4:]
            for group in (
                "assembly_data",
                "plane_data",
                "search_data",
                "search_pages",
                "history",
                "body",
                "integration",
                "iteration",
                "candidates",
                "pages",
                "data",
            ):
                if field.startswith(group + "_"):
                    field = group + "." + field[len(group) + 1 :]
                    break
            paths.append(field)
    omitted = tuple(i for i, path in enumerate(paths) if path in disabled)
    buffers = attrgetter(*(path for path in paths if path not in disabled))
    return buffers, omitted


def bind_fields(
    owner: object,
    kernel: gpu.NativeKernel,
    scalars: tuple[object, ...],
    refresh: bool = True,
    *,
    disabled: Iterable[str] = (),
) -> Callable[[], None]:
    """Resolve the AOT tensor order once, retaining live buffer lookups for graph rebinding."""
    fields = gpu.launch_parameters(kernel)
    buffers, omitted = _field_layout(fields, frozenset(disabled))

    previous: tuple[gpu.Tensor, ...] = ()
    packed: tuple[object, ...] = ()

    def arguments() -> tuple[object, ...]:
        nonlocal previous, packed
        current: tuple[gpu.Tensor, ...] = buffers(owner)
        if current == previous:
            return packed
        tensors: tuple[object, ...] = tensor_views(*current)
        for i in omitted:
            tensors = (*tensors[:i], None, *tensors[i:])
        packed = (*tensors, *scalars)
        previous = current
        return packed

    if refresh:
        return gpu.BoundLaunch.from_arguments(kernel, arguments)
    return gpu.BoundLaunch(kernel, *arguments())
