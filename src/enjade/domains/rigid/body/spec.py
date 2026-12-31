"""Static specialization constraints for domains.rigid.body."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class BodyChunksSpec(KernelSpec):
    analytic: bool
    body_dofs: int

    def validate(self) -> None:
        assert type(self.analytic) is bool and type(self.body_dofs) is int
        assert (
            self.analytic,
            self.body_dofs,
        ) in ((False, 6), (True, 6), (False, 12), (True, 12))


@dataclass(frozen=True)
class BodyBulkSpec(KernelSpec):
    has_joints: bool

    def validate(self) -> None:
        assert type(self.has_joints) is bool
        assert (self.has_joints,) in ((False,), (True,))


@dataclass(frozen=True)
class BodyPointsSpec(KernelSpec):
    phase: int
    body_dofs: int

    def validate(self) -> None:
        assert type(self.phase) is int and type(self.body_dofs) is int
        assert (
            self.phase,
            self.body_dofs,
        ) in ((0, 6), (2, 6), (0, 12), (2, 12))


@dataclass(frozen=True)
class BodyStateSpec(KernelSpec):
    mode: int

    def validate(self) -> None:
        assert type(self.mode) is int
        assert (self.mode,) in ((0,), (1,), (2,), (3,), (4,))


@dataclass(frozen=True)
class InitializeSpec(KernelSpec):
    threads: int = 32

    def validate(self) -> None:
        assert self.threads == 32
