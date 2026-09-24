"""Per-world search cache storage and ordered TileLang dispatches."""

import numpy as np
import torch
from .tile_search_cache import (
    make_cache_guard,
    make_cache_commit,
    make_grow_bounds,
    make_cached_query,
    make_cached_emit,
)


class SearchCache:
    def __init__(self, batch, slack, capacity):
        w = batch.worlds[0]
        self.slack = float(slack)
        self.capacity = capacity or max(w.cap * 16, 1)
        self.anchor = torch.zeros((batch.size, w.n, 3), device="cuda")
        self.saved_settings = torch.zeros((batch.size, 14), device="cuda")
        self.control = torch.zeros((batch.size, 6), dtype=torch.int32, device="cuda")
        self.pairs = torch.empty(
            (batch.size, 2, self.capacity, 3), dtype=torch.int32, device="cuda"
        )
        self.axes = torch.zeros((batch.size, 2, self.capacity, 3), device="cuda")
        self.guards = {
            force: make_cache_guard(batch.size, w.n, force) for force in (False, True)
        }
        total_nodes = sum(spec[1] for spec in w.tree_specs)
        self.vertex_dirty = torch.zeros(
            (batch.size, w.n), dtype=torch.int32, device="cuda"
        )
        self.node_dirty = torch.zeros(
            (batch.size, total_nodes), dtype=torch.int32, device="cuda"
        )
        self.commit = make_cache_commit(
            batch.size, w.n, w.ni, self.capacity, total_nodes
        )
        node_offset = 0
        self.trees = []
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, batch.trees
        ):
            parents = []
            for wi in range(batch.size):
                tree = nodes.reshape(batch.size, nn, 4)[wi].cpu().numpy()
                parent = np.full(nn, -1, np.int32)
                for node, row in enumerate(tree):
                    if row[3] < 0:
                        parent[row[:2]] = node
                parents.append(parent)
            parent = torch.as_tensor(np.stack(parents), device="cuda")
            bounds[:, 0].fill_(float("inf"))
            bounds[:, 1].fill_(-float("inf"))
            grow = make_grow_bounds(
                batch.size, w.n, w.ni, nn, lengths[0], kind, total_nodes, node_offset
            )
            query = make_cached_query(
                w.n,
                len(w.model.data["edge_indices"]),
                w.ni,
                w.nf,
                nn,
                w.cap,
                kind,
                worlds=batch.size,
                cache_cap=self.capacity,
                total_nodes=total_nodes,
                node_offset=node_offset,
            )
            self.trees.append((parent, grow, query))
            node_offset += nn
        self.emit = make_cached_emit(batch.size, w.n, w.ni, w.nf, w.cap, self.capacity)

    def refresh(self, batch, predict, force):
        i, f, q = batch.args[:3]
        self.guards[force](
            q,
            self.anchor,
            batch.settings,
            self.saved_settings,
            self.vertex_dirty,
            self.control,
            self.slack,
        )
        self.commit(
            i, self.vertex_dirty, self.node_dirty, self.pairs, self.axes, self.control
        )
        anchors = self.anchor.flatten(0, 1)
        for (nodes, bounds, refits, _), (parents, grow, query) in zip(
            batch.trees, self.trees
        ):
            if force:
                # Physical prediction refits tightly; solver refreshes only grow
                # bounds on expired coverage, with no level dispatch chain.
                for kernel, ids in refits:
                    kernel(i, f, q, nodes, ids, bounds, predict)
            else:
                grow(
                    i,
                    anchors,
                    nodes,
                    refits[0][1],
                    parents,
                    bounds,
                    self.vertex_dirty,
                    self.node_dirty,
                    self.control,
                    self.slack,
                )
            query(
                i,
                f,
                anchors,
                batch.rest,
                batch.count,
                batch.keys,
                batch.settings,
                nodes,
                bounds,
                self.pairs,
                self.axes,
                self.vertex_dirty,
                self.node_dirty,
                self.control,
                self.slack,
                predict,
            )
        self.emit(
            i,
            f,
            q,
            batch.rest,
            batch.count,
            batch.keys,
            batch.settings,
            self.pairs,
            self.axes,
            self.control,
            predict,
        )

    @property
    def bytes(self):
        tensors = [
            self.anchor,
            self.saved_settings,
            self.control,
            self.pairs,
            self.axes,
            self.vertex_dirty,
            self.node_dirty,
        ]
        tensors += [parent for parent, _, _ in self.trees]
        return sum(t.numel() * t.element_size() for t in tensors)
