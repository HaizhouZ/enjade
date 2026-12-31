"""The terminal LP projects coordinate boxes. Incremental growth uses chords."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class HierarchySpec(KernelSpec):
    threads: int

    def validate(self) -> None:
        assert type(self.threads) is int
        assert self.threads == 128


@dataclass(frozen=True)
class GrowthSpec(KernelSpec):
    kind: int
    curved: bool
    analytic: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.curved) is bool
            and type(self.analytic) is bool
        )
        assert self.kind in (0, 1)
        assert not self.analytic or self.curved


@dataclass(frozen=True)
class LeafSpec(KernelSpec):
    kind: int
    curved: bool
    analytic: bool
    body_box: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.curved) is bool
            and type(self.analytic) is bool
            and type(self.body_box) is bool
        )
        assert self.kind in (0, 1)
        assert not self.analytic or self.curved
        assert not self.body_box or (self.curved and not self.analytic)


@dataclass(frozen=True)
class WideSpec(KernelSpec):
    kind: int
    curved: bool
    analytic: bool
    reset: bool
    body_box: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.curved) is bool
            and type(self.analytic) is bool
            and type(self.reset) is bool
            and type(self.body_box) is bool
        )
        assert self.kind in (0, 1)
        assert not self.analytic or self.curved
        assert not self.body_box or (self.curved and not self.analytic)
        assert not self.body_box or self.reset
