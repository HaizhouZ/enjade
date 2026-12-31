"""Compile-time specializations of conservative broad-phase search."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class TileSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class PairsSpec(KernelSpec):
    ee: bool
    box: bool

    def validate(self) -> None:
        assert not (self.ee and self.box)


@dataclass(frozen=True)
class GuardSpec(KernelSpec):
    box: bool

    def validate(self) -> None:
        assert type(self.box) is bool


@dataclass(frozen=True)
class BuildSpec(KernelSpec):
    group_only: bool
    track: bool

    def validate(self) -> None:
        assert type(self.group_only) is bool and type(self.track) is bool


@dataclass(frozen=True)
class LocalSpec(KernelSpec):
    ee: bool
    box: bool
    incremental: bool

    def validate(self) -> None:
        assert not (self.box and (self.ee or self.incremental))


@dataclass(frozen=True)
class SearchSpec(KernelSpec):
    ee: bool
    box: bool
    incremental: bool
    warps: int
    group_only: bool

    def validate(self) -> None:
        assert not (self.box and (self.ee or self.incremental))
        assert self.warps in ((1, 8) if self.group_only else (1, 2, 4, 8))
