"""NVTX labels only: map captured graph nodes to algorithm phases in Nsight."""

import torch


class Label:
    def __init__(self, function, name):
        self.function, self.name = function, name

    def __getattr__(self, name):
        return getattr(self.function, name)

    def __call__(self, *args, **kwargs):
        torch.cuda.nvtx.range_push(self.name)
        try:
            return self.function(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()


def install(sim, variant):
    def wrap(obj, attr, name):
        setattr(obj, attr, Label(getattr(obj, attr), f"stage/{variant}/{name}"))

    for (_, _, stages, _), b in zip(sim.groups, sim.runtime_batches):
        for name in (
            "local",
            "dat",
            "apply",
            "prediction_apply",
            "material_prepare",
            "contact_prepare",
        ):
            if name in stages:
                stages[name] = Label(stages[name], f"stage/{variant}/{name}")
        for name, k in b.state_kernels.items():
            b.state_kernels[name] = Label(k, f"stage/{variant}/{name}")
        wrap(b, "health_kernel", "health")
        c = b.search_cache
        for force, g in c.guards.items():
            wrap(g, "tiles", "coverage_tiles")
            wrap(g, "publish", "coverage_publish")
        if c.commit is not None:
            wrap(c, "commit", "cache_retain")
        c.trees = [
            (
                parents,
                Label(grow, f"stage/{variant}/tree_grow"),
                Label(query, f"stage/{variant}/query"),
            )
            for parents, grow, query in c.trees
        ]
        b.trees = [
            (
                nodes,
                bounds,
                [(Label(k, f"stage/{variant}/tree_refit"), ids) for k, ids in refits],
                query,
            )
            for nodes, bounds, refits, query in b.trees
        ]
        p = b.contacts["prefix"]
        for name in ("tiles", "scan", "add"):
            if hasattr(p, name):
                wrap(p, name, "prefix_" + name)
        for name, k in b.contact_slots.kernels.items():
            b.contact_slots.kernels[name] = Label(k, f"stage/{variant}/slot_" + name)
        if b.plane_store is not None:
            for name in ("prepare_table", "update", "dual", "publish"):
                wrap(b.plane_store, name, "plane_" + name)
        if sim.nonlocal_pipeline:
            for name in ("commit", "prefix", "scatter", "filter_kernel"):
                wrap(c.grouped, name, "cache_" + name)
            c.grouped.kernels = {
                key: Label(k, f"stage/{variant}/geometry_{key[1]}")
                for key, k in c.grouped.kernels.items()
            }
            for name in ("tiles", "scatter"):
                wrap(b.nonlocal_refresh, name, "contact_" + name)
            v = b.nonlocal_step.complete
            for name in ("last_dat", "predict_kernel"):
                wrap(v, name, name)
            v.kernels = {
                mode: Label(k, f"stage/{variant}/vertex_{mode}")
                for mode, k in v.kernels.items()
            }
