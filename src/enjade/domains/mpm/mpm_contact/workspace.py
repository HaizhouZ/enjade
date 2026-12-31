"""Shared contact endpoints, Jacobians and warp scan."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.domains.mpm.mpm_contact.spec import ContactSpec


class ContactIntegerWorkspace(SmemWorkspace[ContactSpec, I32]):
    def __init__(self, spec: ContactSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)


class ContactFloatWorkspace(SmemWorkspace[ContactSpec, F32]):
    def __init__(self, spec: ContactSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)


class ContactScanWorkspace(SmemWorkspace[ContactSpec, I32]):
    def __init__(self, spec: ContactSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
