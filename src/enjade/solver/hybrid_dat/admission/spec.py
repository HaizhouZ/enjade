"""Each admission block owns four warps. Conditional switches use a single lane."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec, LaunchConfig

ROWS_PER_AXIS = 6
ROWS_PER_SHAPE = 3 * ROWS_PER_AXIS


@dataclass(frozen=True)
class AdmissionSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.threads, 1, 1))


@dataclass(frozen=True)
class SwitchSpec(KernelSpec):
    threads: int = 1

    def validate(self) -> None:
        assert self.threads == 1
