"""Cooperative simplex geometry."""

from dataclasses import dataclass
from typing import overload

from cutlass.cute import Integer
from kCuteDSL.core import KernelSpec

Width = 128
Groups = 16
INT_MAX = 2147483647
ResidentColumns = 64
N = 768
CompactColumns = 40
TERMS = 14


@dataclass(frozen=True)
class SimplexSpec(KernelSpec):
    threads: int = 128
    prepare_only: bool = False

    def validate(self) -> None:
        assert self.threads == 128 and type(self.prepare_only) is bool

    @staticmethod
    @overload
    def table_words(n: int, pitch: int) -> int: ...
    @staticmethod
    @overload
    def table_words(n: Integer, pitch: Integer) -> Integer: ...
    @staticmethod
    def table_words(n: int | Integer, pitch: int | Integer) -> int | Integer:
        return (
            pitch * (TERMS * (8 + 2) + 2 * 8 + 3 * 4) + n * (Groups * (Width // 32) * 4) + 7
        ) // 8

    @staticmethod
    @overload
    def header_words(n: int, wide: int) -> int: ...
    @staticmethod
    @overload
    def header_words(n: Integer, wide: Integer) -> Integer: ...
    @staticmethod
    def header_words(n: int | Integer, wide: int | Integer) -> int | Integer:
        return (20 + n * (9 + wide) * 4 + 7) // 8

    @staticmethod
    def workspace_words(columns: int, rows: int) -> int:
        """Bound both simplex banks plus a full row table for small problems.

        The component solver needs at most sum(d_i**2) <= columns**2
        inverse words. The unpartitioned solver uses two banks, with a
        pricing tail no larger than the row table. Keep the existing spill
        policy when the bound reaches the native arena limit.
        """
        if columns > N:
            return 2 * N * N
        table = SimplexSpec.table_words(columns, (rows + 31) & -32)
        return min(2 * N * N, 2 * columns**2 + SimplexSpec.header_words(columns, 0) + table)
