"""Joint operator specialization contracts."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class JointInitSpec(KernelSpec):
    def validate(self) -> None:
        pass


@dataclass(frozen=True)
class JointStateSpec(KernelSpec):
    mode: int
    body_dofs: int

    def validate(self) -> None:
        assert (self.mode, self.body_dofs) in (
            (0, 12),
            (1, 6),
            (1, 12),
            (2, 6),
            (2, 12),
            (3, 6),
            (3, 12),
            (4, 6),
            (4, 12),
        )


@dataclass(frozen=True)
class JointIOStateSpec(KernelSpec):
    column: int
    mode: int
    body_dofs: int

    def validate(self) -> None:
        assert (
            self.column in (0, 2) and self.mode in (2, 4) and self.body_dofs in (6, 12)
        )
