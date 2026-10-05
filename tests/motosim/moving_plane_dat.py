"""Legacy entry point; the independent plane-budget experiment was removed."""

from vertex_lab.retained_dat.relative_accept import (
    DEFAULT_PASSES,
    IDENTITY,  # noqa: F401 - exported for legacy runners
    RelativeAcceptance,
)


class TwoStageAcceptance(RelativeAcceptance):
    """Use the production pairwise rule, including when replaying older sources."""

    def __init__(self, owner):
        super().__init__(owner, passes=DEFAULT_PASSES)


def install():
    from vertex_lab.retained_dat import owner

    owner.RelativeAcceptance = TwoStageAcceptance
