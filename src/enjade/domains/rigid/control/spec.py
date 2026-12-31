"""Static specialization constraints for domains.rigid.control."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class JointDriveSpec(KernelSpec):
    gravity_compensation: bool
    sampled: bool
    body_dofs: int

    def validate(self) -> None:
        assert (
            type(self.gravity_compensation) is bool
            and type(self.sampled) is bool
            and type(self.body_dofs) is int
        )
        assert (
            self.gravity_compensation,
            self.sampled,
            self.body_dofs,
        ) in (
            (False, False, 6),
            (False, True, 6),
            (True, False, 6),
            (True, True, 6),
            (True, False, 12),
            (True, True, 12),
        )


@dataclass(frozen=True)
class RecordedDriveIoSpec(KernelSpec):
    gravity_compensation: bool
    body_dofs: int

    def validate(self) -> None:
        assert type(self.gravity_compensation) is bool and type(self.body_dofs) is int
        assert (
            self.gravity_compensation,
            self.body_dofs,
        ) in ((False, 6), (True, 6), (True, 12))


@dataclass(frozen=True)
class ControlSpec(KernelSpec):
    threads: int = 1

    def validate(self) -> None:
        assert self.threads in (1, 32, 128)
