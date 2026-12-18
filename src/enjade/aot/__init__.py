"""Keep runtime loading and inventory verification out of kernel codegen."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .library import Library as Library

__all__ = ["Library"]


def __getattr__(name):
    if name != "Library":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .library import Library

    globals()[name] = Library
    return Library
