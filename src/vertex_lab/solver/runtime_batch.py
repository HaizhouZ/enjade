# ruff: noqa: E741
"""Batch runtime stages across independent, storage-compatible worlds."""

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind


def layout(w):
    return (
        w.n,
        w.ni,
        w.nf,
        w.cap,
        len(w.model.planes),
        len(w.model.data["edge_indices"]),
        w.model.contact.swept_prediction,
        tuple(w.tree_specs),
        len(w.model.data["tri_indices"]),
        tuple((int(x) for x in w.header[4:24])),
        tuple((int(x) for x in w.header[25:])),
    )


class RuntimeBatch:
    def __init__(
        self,
        worlds,
        core_args,
        cache_slack=0.001,
        cache_capacity=0,
    ):
        self.worlds = worlds
        self.size = len(worlds)
        w = worlds[0]
        n, ni, nf, cap = (w.n, w.ni, w.nf, w.cap)
        self.args = [x.flatten(0, 1) for x in core_args]
        self.storage = {}
        for name in (
            "velocity",
            "force",
            "target",
            "gravity",
            "rest",
            "planes",
            "settings",
            "count",
            "keys",
            "degrees",
            "cursor",
        ):
            all_values = gpu.stack([getattr(x, name) for x in worlds])
            self.storage[name] = all_values
            for index, item in enumerate(worlds):
                setattr(item, name, all_values[index])
            setattr(self, name, all_values.flatten(0, 1))
        self.material_state = bind(
            load_kernel("model.material_tables.material_state_program", 256),
            views={0: (self.size, ni), 1: (self.size, nf), 2: (self.size, n, 3)},
            scalars=(
                len(w.model.data["tri_indices"]),
                len(w.model.data["edge_indices"]),
                len(w.model.data["tet_indices"]),
            ),
        )
        self.trees = []
        for index, (kind, nn, lengths) in enumerate(w.tree_specs):
            nodes = gpu.stack([x.trees[index][0] for x in worlds])
            bounds = gpu.stack([x.trees[index][1] for x in worlds])
            levels = [
                gpu.stack([x.trees[index][2][j][1] for x in worlds])
                for j in range(len(lengths))
            ]
            for wi, item in enumerate(worlds):
                _, _, previous, query = item.trees[index]
                item.trees[index] = (
                    nodes[wi],
                    bounds[wi],
                    [(fn, levels[j][wi]) for j, (fn, _) in enumerate(previous)],
                    query,
                )
            refits = [(None, level.flatten(0, 1)) for level in levels]
            query = None
            self.trees.append(
                (nodes.flatten(0, 1), bounds.flatten(0, 1), refits, query)
            )
        self.health_kernel = bind(
            load_kernel("solver.integration.health_program", 256),
            views=dict(
                enumerate(
                    (
                        (self.size, n, 3),
                        (self.size, n, 3),
                        (self.size, cap, 3),
                        (self.size, cap),
                        (self.size, 3),
                    )
                )
            ),
        )
        self.swept_prediction = w.model.contact.swept_prediction
        self.cache_slack, self.cache_capacity = cache_slack, cache_capacity
        self.search_cache = None
        self.plane_store = self.contact_slots = None

    def prepare_material(self):
        self.material_state(*self.args[:3])

    def health(self):
        self.health_kernel(
            self.args[2], self.velocity, self.args[5], self.args[6], self.count
        )

    def publish_contact_count(self):
        if self.plane_store is not None:
            self.plane_store.publish(self.plane_store.counts, self.storage["count"])
