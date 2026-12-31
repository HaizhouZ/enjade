"""Thread layout shared by model construction operators."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec, LaunchConfig


@dataclass(frozen=True)
class MeshSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.threads - 1) // self.threads, 1, 1), block=(self.threads, 1, 1)
        )


@dataclass(frozen=True)
class ComparisonSpec(KernelSpec):
    dtype: str
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
        assert self.dtype in {"float32", "float64", "int32", "int64"}

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + self.threads - 1) // self.threads, 1, 1), block=(self.threads, 1, 1)
        )
