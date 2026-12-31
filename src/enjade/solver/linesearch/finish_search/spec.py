"""Valid soft line-search finish specializations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class FinishSpec(KernelSpec):
    mixed: bool
    fp32: bool
    integral: bool

    def validate(self) -> None:
        assert (
            type(self.mixed) is bool
            and type(self.fp32) is bool
            and type(self.integral) is bool
        )
        assert (
            self.mixed,
            self.fp32,
            self.integral,
        ) in (
            (False, False, False),
            (False, False, True),
            (True, False, False),
            (True, False, True),
            (True, True, False),
            (True, True, True),
        )


# Trial variants
@dataclass(frozen=True)
class TrialSpec(KernelSpec):
    mixed: bool = True
    body_dofs: int = 6
    has_joints: bool = True
    pure_rigid: bool = True
    integral: bool = True
    split: bool = False

    def validate(self) -> None:
        assert self.body_dofs in (6, 12)
        assert self.mixed or not (
            self.pure_rigid or self.has_joints or self.body_dofs == 12
        )
        assert not self.split or not (self.integral or self.mixed)
        assert not self.pure_rigid or self.body_dofs == 6
