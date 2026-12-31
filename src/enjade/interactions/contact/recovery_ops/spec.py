"""Static specialization constraints for interactions.contact.recovery."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class MeshSpec(KernelSpec):
    dofs: int
    analytic: bool

    def validate(self) -> None:
        assert type(self.dofs) is int and type(self.analytic) is bool
        assert (
            self.dofs,
            self.analytic,
        ) in ((0, False), (6, False), (6, True), (12, False), (12, True))


@dataclass(frozen=True)
class PlanesSpec(KernelSpec):
    dofs: int
    analytic: bool
    cloth_fb: bool

    def validate(self) -> None:
        assert (
            type(self.dofs) is int
            and type(self.analytic) is bool
            and type(self.cloth_fb) is bool
        )
        assert (
            self.dofs,
            self.analytic,
            self.cloth_fb,
        ) in (
            (0, False, False),
            (6, False, False),
            (6, True, False),
            (12, False, False),
            (12, True, False),
            (12, False, True),
        )
