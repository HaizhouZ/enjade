"""Pure layout rules shared by scene compilation and frame observation."""

from dataclasses import dataclass

from icontract import ensure, require


@dataclass(frozen=True, slots=True)
class Entity:
    name: str
    field: str
    span: slice


def _contained(start: int, stop: int, base: int, size: int) -> bool:
    return 0 <= base <= start <= stop <= base + size


def _local_span(
    result: tuple[int, int], start: int, stop: int, base: int, size: int
) -> bool:
    lo, hi = result
    return hi - lo == stop - start and 0 <= lo <= hi <= size and lo + base == start


@require(_contained, error=ValueError)
@ensure(_local_span)
def local_range(start: int, stop: int, base: int, size: int) -> tuple[int, int]:
    """Move a packed entity into its owning field without changing its length."""
    return start - base, stop - base
