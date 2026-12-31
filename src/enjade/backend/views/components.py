"""Scoped read access to the current world in a writable packed integer table."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemReadWrite, KernelComponent, KernelSpec
from kCuteDSL.dsl import cutlass
from kCuteDSL.types import I32


class BorrowedIntegerRow[S: KernelSpec](KernelComponent[S]):
    """A read-only row borrowed from an in-place integer view."""

    def __init__(
        self, spec: S, source: GMemReadWrite[I32], world: int | Integer
    ) -> None:
        super().__init__(spec, source, world)
        self._source = source
        self._world = world

    def __getitem__(self, index: int | Integer) -> int | Integer:
        return self._source.load((self._world, index))


class BorrowedIntegers[S: KernelSpec](KernelComponent[S]):
    """Borrow a table for reading between synchronized update phases."""

    def __init__(self, spec: S, source: GMemReadWrite[I32]) -> None:
        super().__init__(spec, source)
        self._source = source

    def __getitem__(
        self, coord: tuple[int | Integer, int | Integer | None]
    ) -> int | Integer | BorrowedIntegerRow[S]:
        world, index = coord
        if cutlass.const_expr(index is None):
            return BorrowedIntegerRow(self.spec, self._source, world)
        else:
            assert index is not None
            return self._source.load((world, index))
