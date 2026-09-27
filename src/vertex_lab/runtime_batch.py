"""Batch runtime stages across independent, storage-compatible worlds."""

import torch
from .tile_runtime import make_state, make_detect, make_contacts, make_health
from .tile_spatial import make_refit, make_query
from .tile_material_state import make_material_state
from .tile_history import make_history_index, make_snapshot, make_finish_sweep
from .tile_contact_prefix import ContactPrefix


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
        tuple(int(x) for x in w.header[4:24]),
        tuple(int(x) for x in w.header[25:]),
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
        n, ni, nf, cap = w.n, w.ni, w.nf, w.cap
        # Flatten only the world and first logical dimension. Each kernel takes
        # an explicit world offset; every world's data remain independently owned.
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
            "oldkeys",
            "oldnormals",
            "oldlam",
            "oldk",
            "oldcount",
            "degrees",
            "cursor",
            "history_table",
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
        self.state_kernels = {
            mode: make_state(n, ni, nf, mode, worlds=self.size)
            for mode in ("predict", "reference", "velocity")
        }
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
            query = make_query(
                n,
                len(w.model.data["edge_indices"]),
                ni,
                nf,
                nn,
                cap,
                kind,
                worlds=self.size,
            )
            self.trees.append(
                (nodes.flatten(0, 1), bounds.flatten(0, 1), refits, query)
            )
        self.plane_detector = (
            make_detect(
                n, 0, 0, len(w.model.planes), ni, nf, cap, 2, False, worlds=self.size
            )
            if len(w.model.planes)
            else None
        )
        self.contacts = {
            mode: ContactPrefix(self.size, n, ni, cap)
            if mode == "prefix" and n + 1 > 256
            else make_contacts(
                n, ni, nf, cap, mode, worlds=self.size, membership=w.sparse_apply
            )
            for mode in ("clear", "history", "prefix", "scatter")
        }
        self.plane_store = None
        self.contact_slots = None
        if isinstance(self.contacts["prefix"], ContactPrefix):
            self.storage["prefix_totals"] = self.contacts["prefix"].totals
            self.storage["prefix_bases"] = self.contacts["prefix"].bases
        self.finish_kernel = make_finish_sweep(
            n, ni, nf, cap, w.hash_size, worlds=self.size
        )
        self.snapshot = make_snapshot(ni, nf, cap, w.hash_size, worlds=self.size)
        self.history_index = make_history_index(cap, w.hash_size, worlds=self.size)
        self.health_kernel = make_health(n, cap, worlds=self.size)
        self.swept_prediction = w.model.contact.swept_prediction
        self.search_cache = None
        if search_reuse and self.trees:
            from .search_cache import SearchCache

            self.search_cache = SearchCache(self, cache_slack, cache_capacity)

    def prepare_material(self):
        self.material_state(*self.args[:3])

    def state(self, mode):
        i, f, q, d, factors, _, _ = self.args
        self.state_kernels[mode](
            i, f, q, d, self.velocity, self.force, self.target, factors, self.gravity
        )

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
        if self.search_cache is not None:
            self.search_cache.refresh(self, predict, force_search)
        else:
            for nodes, bounds, refits, query in self.trees:
                for kernel, ids in refits:
                    kernel(i, f, q, nodes, ids, bounds, predict)
                query(
                    i,
                    f,
                    q,
                    self.rest,
                    self.count,
                    self.keys,
                    self.settings,
                    nodes,
                    bounds,
                    predict,
                )
        if self.plane_store is not None:
            if not getattr(self, "in_nonlocal_step", False):
                self.plane_store.refresh(first, force_search, predict)
        elif self.plane_detector is not None:
            self.plane_detector(
                i,
                f,
                q,
                self.rest,
                self.planes,
                self.count,
                self.keys,
                self.settings,
                predict,
            )
        contact_args = (
            i,
            f,
            self.count,
            self.keys,
            self.oldkeys,
            self.oldnormals,
            self.oldlam,
            self.oldk,
            self.oldcount,
            lam,
            k,
            self.degrees,
            self.cursor,
            self.settings,
            int(first),
            self.history_table,
        )
        for mode in ("clear", "history", "prefix", "scatter"):
            if self.contact_slots is not None and not force_search:
                if mode == "clear":
                    for slot_mode in (
                        "clear",
                        "match",
                        "retire",
                        "birth",
                        "hash_clear",
                    ):
                        if self.nonlocal_pipeline and slot_mode == "hash_clear":
                            continue
                        if self.contact_slots.geometry is not None and slot_mode in (
                            "clear",
                            "match",
                        ):
                            continue
                        self.contact_slots.run(slot_mode, first=first)
                elif mode == "prefix":
                    if self.nonlocal_pipeline:
                        self.nonlocal_refresh.publish(contact_args)
                    else:
                        self.contacts[mode](*contact_args)
                elif mode == "scatter":
                    if not self.nonlocal_pipeline:
                        self.contact_slots.run("scatter")
                continue
            self.contacts[mode](*contact_args)

    def snapshot_history(self):
        i, f, _, _, _, lam, k = self.args
        self.snapshot(
            i,
            f,
            self.keys,
            lam,
            k,
            self.oldkeys,
            self.oldnormals,
            self.oldlam,
            self.oldk,
            self.oldcount,
            self.history_table,
        )
        self.history_index(self.oldkeys, self.oldcount, self.history_table, self.count)

    def finish_sweep(self, reference=False):
        if self.plane_store is not None:
            self.plane_store.finish()
        if self.contact_slots is not None:
            self.contact_slots.finish(reference)
            return
        i, f, q, d, factors, lam, k = self.args
        self.finish_kernel(
            i,
            f,
            q,
            d,
            factors,
            self.keys,
            lam,
            k,
            self.oldkeys,
            self.oldnormals,
            self.oldlam,
            self.oldk,
            self.oldcount,
            self.history_table,
            int(reference),
        )
        self.history_index(self.oldkeys, self.oldcount, self.history_table, self.count)

    def health(self):
        self.health_kernel(
            self.args[2], self.velocity, self.args[5], self.args[6], self.count
        )

    def publish_contact_count(self):
        if self.plane_store is not None:
            self.plane_store.publish(self.plane_store.counts, self.storage["count"])
