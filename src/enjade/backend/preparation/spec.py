"""Key storage and CTA width for the merge and prefix scan stages."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec, LaunchConfig


@dataclass(frozen=True)
class OrderSpec(KernelSpec):
    bits: int

    def validate(self) -> None:
        assert self.bits in (32, 64)

    def launch_config(self, n: int, width: int = 1) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), smem_bytes=0)


@dataclass(frozen=True)
class ScanSpec(KernelSpec):
    lanes: int = 128

    def validate(self) -> None:
        assert self.lanes == 128

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0)
