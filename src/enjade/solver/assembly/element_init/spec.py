"""Launch geometry for compact assembly preparation."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec, LaunchConfig


@dataclass(frozen=True)
class ElementInitSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))
