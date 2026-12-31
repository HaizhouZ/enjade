"""Block cyclic reduction uses double precision input and a selectable work precision."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ChainSpec(KernelSpec):
    precision: str
    threads: int = 128

    def validate(self) -> None:
        assert self.precision in ("float32", "float64")
        assert self.threads == 128
