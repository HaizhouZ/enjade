from enjade.core.contracts import Domain, SampleProvider
from enjade.core.domain import DomainKind, MotionSamples


class FEMDomain(Domain[tuple[MotionSamples | None, SampleProvider | None]]):
    kind = DomainKind.FEM
    channels = frozenset(("fem", "rod"))

    def _motion(
        self, state: tuple[MotionSamples | None, SampleProvider | None]
    ) -> dict[str, MotionSamples]:
        mesh, rod = state
        fields: dict[str, MotionSamples] = {}
        if mesh is not None:
            fields["fem"] = mesh
        if rod is not None:
            fields["rod"] = rod.motion_samples()
        return fields
