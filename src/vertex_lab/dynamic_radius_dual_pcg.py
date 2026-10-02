"""Fast dynamic-radius DAT on native dual-state LocalPCG."""

import torch

from .compact_local_pcg import install_local_pcg
from .dual_state_local_pcg import DualStateLocalPCG
from .retained_dat.owner import RetainedDAT


class DynamicRadiusDualPCG(DualStateLocalPCG):
    def __init__(self, batch):
        super().__init__(batch)
        self.retained_dat = RetainedDAT(batch)
        # Keep every mutable retained-search buffer in native capture snapshots.
        owner = self.retained_dat
        cache = owner.batch.search_cache
        tensors = dict(owner.batch.storage)
        for prefix, obj in (("owner", owner), ("batch", owner.batch), ("cache", cache)):
            tensors.update(
                (prefix + "_" + name, value)
                for name, value in vars(obj).items()
                if isinstance(value, torch.Tensor)
            )
        for index, (_, bounds, _, _) in enumerate(owner.batch.trees):
            tensors[f"bounds_{index}"] = bounds
        batch.storage.update(
            ("dual_state_radius_" + name, value) for name, value in tensors.items()
        )

    def advance_anchor(self, first=False):
        self.state("anchor_bind")
        self.retained_dat.advance(reset=first)
        self.state("anchor_accept")

    def refresh(self, first):
        self.retained_dat.refresh(first)
        # LocalPCG reads native vertex-contact incidence, unlike the old operator.
        self.batch.nonlocal_refresh.publish()
        self.state("trial_bind")
        if "contact_prepare" in self.stages:
            self.stages["contact_prepare"](*self.batch.args)


def install_dynamic_radius_dual_pcg(simulation, inner=5, *, residual_forwarding=False):
    """Install dynamic-radius DAT before stepping or graph capture."""
    install_local_pcg(simulation, inner)
    for batch in simulation.runtime_batches:
        batch.nonlocal_step = DynamicRadiusDualPCG(batch)
    if residual_forwarding:
        from .local_residual_forwarding import install_local_residual_forwarding

        install_local_residual_forwarding(simulation)
    return simulation
