"""Storage specializations preserve the native word size and conversion direction."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class WordSpec(KernelSpec):
    bits: int

    def validate(self) -> None:
        assert self.bits in (8, 16, 32, 64)


@dataclass(frozen=True)
class ConversionSpec(KernelSpec):
    source: str
    target: str

    def validate(self) -> None:
        assert (self.source, self.target) in (
            ("float64", "float32"),
            ("float32", "float64"),
            ("int64", "int32"),
            ("int32", "float32"),
            ("int32", "uint16"),
            ("int32", "uint32"),
        )


@dataclass(frozen=True)
class IndexSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
