"""Captured frame layout and warp reduction contract."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RecordSpec(KernelSpec):
    has_bodies: bool = False
    has_joints: bool = False

    def validate(self) -> None:
        assert type(self.has_bodies) is bool and type(self.has_joints) is bool
        assert self.has_bodies or not self.has_joints


@dataclass(frozen=True)
class SummarySpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
