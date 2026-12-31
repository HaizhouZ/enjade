"""Valid contact support combinations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class EmitSpec(KernelSpec):
    indices_only: bool
    body_parts: int

    def validate(self) -> None:
        assert (self.indices_only, self.body_parts) in (
            (False, 2),
            (False, 4),
            (True, 2),
        )
