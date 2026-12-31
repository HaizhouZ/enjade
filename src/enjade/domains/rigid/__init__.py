from enjade.core.contracts import Domain
from enjade.core.domain import DomainKind, MotionSamples


class RigidDomain(Domain[MotionSamples]):
    kind = DomainKind.RIGID
    channels = frozenset(("body",))

    def _motion(self, state: MotionSamples) -> dict[str, MotionSamples]:
        return {"body": state}
