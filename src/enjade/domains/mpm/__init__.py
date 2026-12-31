from enjade.core.contracts import Domain, SampleProvider
from enjade.core.domain import DomainKind, MotionSamples


class MPMDomain(Domain[SampleProvider]):
    kind = DomainKind.MPM
    channels = frozenset(("mpm",))

    def _motion(self, state: SampleProvider) -> dict[str, MotionSamples]:
        return {"mpm": state.motion_samples()}
