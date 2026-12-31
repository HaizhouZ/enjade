"""Body width and transition phase combinations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class TransitionSpec(KernelSpec):
    mode: int
    body_dofs: int

    def validate(self) -> None:
        assert self.mode in (1, 2, 3, 4) and self.body_dofs in (6, 12)


@dataclass(frozen=True)
class JointAnchorSpec(KernelSpec):
    publish: bool

    def validate(self) -> None:
        assert type(self.publish) is bool
