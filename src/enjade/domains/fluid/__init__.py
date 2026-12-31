from enjade.core.contracts import Domain, SampleProvider
from enjade.core.domain import DomainKind, MotionSamples


class FluidDomain(Domain[SampleProvider]):
    kind = DomainKind.FLUID
    channels = frozenset(("fluid",))

    def _motion(self, state: SampleProvider) -> dict[str, MotionSamples]:
        return {"fluid": state.motion_samples()}
