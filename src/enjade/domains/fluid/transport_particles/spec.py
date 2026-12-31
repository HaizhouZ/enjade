"""Particle transport stage."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ParticleSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in (
            "bin_water",
            "advect",
            "solve",
            "shift",
            "move_samples",
            "export_samples",
        )
