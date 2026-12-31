"""Frozen response-geometry specialization combinations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ResponseGeometrySpec(KernelSpec):
    analytic: bool
    mesh_support: bool
    extended: bool

    def validate(self) -> None:
        assert (
            type(self.analytic) is bool
            and type(self.mesh_support) is bool
            and type(self.extended) is bool
        )
        assert (
            self.analytic,
            self.mesh_support,
            self.extended,
        ) in (
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (True, False, True),
            (True, True, True),
        )


@dataclass(frozen=True)
class RoundHistorySpec(KernelSpec):
    analytic: bool
    extended: bool

    def validate(self) -> None:
        assert type(self.analytic) is bool and type(self.extended) is bool
        assert (self.analytic, self.extended) == (True, False)
