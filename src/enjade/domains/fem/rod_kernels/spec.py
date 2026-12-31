"""Static specialization constraints for domains.fem.rod_kernels."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec, LaunchConfig


@dataclass(frozen=True)
class AssembleSpec(KernelSpec):
    coupled: bool

    def validate(self) -> None:
        assert type(self.coupled) is bool
        assert (self.coupled,) in ((False,), (True,))


@dataclass(frozen=True)
class RetractSpec(KernelSpec):
    mixed: bool

    def validate(self) -> None:
        assert type(self.mixed) is bool
        assert (self.mixed,) in ((False,), (True,))


@dataclass(frozen=True)
class ThreadSpec(KernelSpec):
    threads: int

    def validate(self) -> None:
        assert self.threads in (1, 64, 128)

    def launch_workers(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))
