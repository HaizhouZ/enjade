from enum import Enum
from typing import Literal


class ContactModel(str, Enum):
    """A bound contact contribution. Several models can share a single query."""

    VT = "vt"
    EE = "ee"
    ANALYTIC = "analytic"
    PLANE = "plane"
    PP = "pp"
    MPM_POINT = "mpm_point"
    MPM_IMPLICIT = "mpm_implicit"

    @property
    def dat(self) -> Literal["candidate", "plane", "embedded"] | None:
        """Source of motion constraints, independent of the response operator."""
        match self:
            case ContactModel.VT | ContactModel.EE | ContactModel.ANALYTIC:
                return "candidate"
            case ContactModel.PLANE:
                return "plane"
            case ContactModel.PP | ContactModel.MPM_POINT:
                return "embedded"
            case ContactModel.MPM_IMPLICIT:
                return None
