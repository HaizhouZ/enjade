# ruff: noqa: E741
"""Batch runtime stages across independent, storage-compatible worlds."""

import torch
from vertex_lab.aot.kernel_api import make_prediction_membership, make_health
from vertex_lab.aot.kernel_api import make_refit
from vertex_lab.aot.kernel_api import make_material_state
from vertex_lab.aot.kernel_api import ContactPrefix


def layout(w):
    return (
        w.n,
        w.ni,
        w.nf,
        w.cap,
        w.nc,
        w.blocks,
        len(w.model.planes),
        len(w.model.data["edge_indices"]),
        w.model.contact.swept_prediction,
        tuple(w.tree_specs),
        len(w.model.data["tri_indices"]),
        w.sparse_apply,
        tuple((int(x) for x in w.header[4:24])),
        tuple((int(x) for x in w.header[25:])),
    )


class RuntimeBatch:
    def __init__(
        self,
        worlds,
        core_args,
        search_reuse=False,
        cache_slack=0.001,
        cache_capacity=0,
        compact_assembly=False,
        nonlocal_pipeline=False,
    ):
        self.worlds = worlds
        self.nonlocal_pipeline = bool(nonlocal_pipeline)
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
            all_values = torch.stack([getattr(x, name) for x in worlds])
            self.storage[name] = all_values
            for index, item in enumerate(worlds):
                setattr(item, name, all_values[index])
            setattr(self, name, all_values.flatten(0, 1))
        self.material_state = make_material_state(
            self.size,
            n,
            ni,
            nf,
            len(w.model.data["tri_indices"]),
            len(w.model.data["edge_indices"]),
            nz=len(w.model.data["tet_indices"]) if compact_assembly else 0,
        )
        self.trees = []
        for index, (kind, nn, lengths) in enumerate(w.tree_specs):
            nodes = torch.stack([x.trees[index][0] for x in worlds])
            bounds = torch.stack([x.trees[index][1] for x in worlds])
            levels = [
                torch.stack([x.trees[index][2][j][1] for x in worlds])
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
            refits = [
                (
                    make_refit(n, ni, nf, nn, count, kind, j == 0, worlds=self.size),
                    levels[j].flatten(0, 1),
                )
                for j, count in enumerate(lengths)
            ]
            query = None
            self.trees.append(
                (nodes.flatten(0, 1), bounds.flatten(0, 1), refits, query)
            )
        self.contacts = {"prefix":ContactPrefix(self.size,n,ni,cap)}
        self.prediction_membership = [make_prediction_membership(self.size,n,ni,cap,clear) for clear in (True,False)]
        self.plane_store = None
        self.contact_slots = None
        if isinstance(self.contacts["prefix"], ContactPrefix):
            self.storage["prefix_totals"] = self.contacts["prefix"].totals
            self.storage["prefix_bases"] = self.contacts["prefix"].bases
        self.health_kernel = make_health(n, cap, worlds=self.size)
        self.swept_prediction = w.model.contact.swept_prediction
        self.search_cache = None
        if search_reuse and self.trees:
            from vertex_lab.contact.search_cache import SearchCache

            self.search_cache = SearchCache(self, cache_slack, cache_capacity)

    def prepare_material(self):
        self.material_state(*self.args[:3])

    def refresh(self, first=False, predict=False):
        i, f, q, _, _, lam, k = self.args
        force_search = bool(predict)
        predict = int(predict and self.swept_prediction)
        if not (
            self.nonlocal_pipeline
            and self.search_cache is not None
            and self.search_cache.prepared
        ):
            self.storage["count"][:, :2].zero_()
        if self.contact_slots is not None:
            self.contact_slots.begin(first, force_search)
        self.search_cache.refresh(self, predict, force_search)
        if not force_search:
            self.contact_slots.run("retire", first=first)
            self.contact_slots.run("birth", first=first)
            self.nonlocal_refresh.publish()
            return
        for kernel in self.prediction_membership:
            kernel(self.args[0].view(self.size,-1),self.storage["count"])

    def health(self):
        self.health_kernel(
            self.args[2], self.velocity, self.args[5], self.args[6], self.count
        )

    def publish_contact_count(self):
        if self.plane_store is not None:
            self.plane_store.publish(self.plane_store.counts, self.storage["count"])
