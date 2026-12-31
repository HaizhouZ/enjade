"""Independent fluid transport scheduling stages."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec

STAGES = (
    "begin",
    "latch",
    "changed",
    "invalidate",
    "remember",
    "prefix",
    "histogram",
    "permute",
    "mark",
)


@dataclass(frozen=True)
class BaseSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in STAGES
