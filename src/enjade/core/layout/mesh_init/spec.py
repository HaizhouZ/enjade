"""Thread layout shared by model construction operators."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class MeshSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class ComparisonSpec(KernelSpec):
    dtype: str
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
        assert self.dtype in {"float32", "float64", "int32", "int64"}
