# ruff: noqa: E741
"""Per-world search cache storage and ordered TileLang dispatches."""

import numpy as np
import torch
from vertex_lab.aot.kernel_api import retained_CacheGuard as CacheGuard
from vertex_lab.common.tile_types import GeometryState


class SearchCache:
    def __init__(self, batch, slack, capacity):
        w = batch.worlds[0]
        self.slack = float(slack)
        self.capacity = capacity or w.model.search_capacity
        self.anchor = torch.zeros((batch.size, w.n, 3), device="cuda")
        self.saved_settings = torch.zeros((batch.size, 14), device="cuda")
        self.control = torch.zeros((batch.size, 6), dtype=torch.int32, device="cuda")
        self.grouped = None
        self.prepared = False
        from vertex_lab.contact.retained_dat.grouped_cache import GroupedCache

        self.grouped = GroupedCache(batch, self)
        self.pairs = self.grouped.raw
        self.axes = self.pairs.view(torch.float32)
        self.completion_tile = 256
        self.guard_partial = torch.empty(
            (batch.size, (w.n + self.completion_tile - 1) // self.completion_tile, 2),
            dtype=torch.int32,
            device="cuda",
        )
        self.guards = {
            force: CacheGuard(
                batch.size,
                w.n,
                self.guard_partial,
                batch.curve,
                force,
                self.completion_tile,
                batch.curved,
                integers=batch.args[0].view(batch.size, w.ni),
                scalars=batch.args[1].view(batch.size, w.nf),
                pose=batch.body_pose,
                body_motion=batch.body_motion,
                analytic=w.model.analytic_collision,
            )
            for force in (False, True)
        }
        total_nodes = sum((spec[1] for spec in w.tree_specs))
        self.vertex_dirty = torch.zeros(
            (batch.size, w.n), dtype=torch.int32, device="cuda"
        )
        self.node_dirty = torch.zeros(
            (batch.size, total_nodes), dtype=torch.int32, device="cuda"
        )
        self.commit = None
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
            query = self.grouped.query(
                len(self.trees),
                None if not self.trees else self.trees[0][2].rows,
                None if not self.trees else self.trees[0][2].sizes,
            )
            grow = self.grouped.query_initializer(
                "grow",
                dict(
                    worlds=batch.size,
                    n=w.n,
                    ni=w.ni,
                    nn=nn,
                    leaves=lengths[0],
                    depth=len(lengths),
                    kind=kind,
                    total_nodes=total_nodes,
                    node_offset=node_offset,
                    tile=128,
                ),
                query.sizes,
                refits=refits,
            )
            last_refit = self.grouped.query_initializer(
                "refit",
                dict(
                    worlds=batch.size,
                    n=w.n,
                    ni=w.ni,
                    nf=w.nf,
                    nn=nn,
                    count=lengths[-1],
                    kind=kind,
                    leaf=len(lengths) == 1,
                    tile=128,
                ),
                query.sizes,
            )
            # Keep the existing kernels/level schedule; bind the latched vector.
            for level, (kernel, ids) in enumerate(refits[:-1]):

                def bind(*args, _kernel=kernel):
                    _kernel(*args, batch.search_delta)

                refits[level] = (bind, ids)
            refits[-1] = (last_refit, refits[-1][1])
            self.trees.append((parent, grow, query))
            node_offset += nn
        self.emit = self.grouped
        batch.storage.update(
            search_query_rows=(
                self.trees[0][2].rows if self.trees else self.emit.queue
            ),
            search_query_sizes=(
                self.trees[0][2].sizes if self.trees else self.emit.sizes
            ),
            search_geometry_rows=self.emit.queue,
            search_geometry_sizes=self.emit.sizes,
        )

    def refresh(self, batch, predict, force):
        i, f, q = batch.args[:3]
        if self.prepared:
            self.guards[force].publish(
                batch.dat_settings,
                self.saved_settings,
                self.control,
                self.guard_partial,
            )
        else:
            self.guards[force](
                q,
                batch.args[3],
                batch.search_delta,
                batch.search_motion,
                batch.cache_motion,
                self.anchor,
                batch.dat_settings,
                self.saved_settings,
                self.vertex_dirty,
                self.control,
                self.slack,
            )
        self.prepared = False
        self.grouped.retain()
        anchors = self.anchor.flatten(0, 1)
        for (nodes, bounds, refits, _), (parents, grow, query) in zip(
            batch.trees, self.trees
        ):
            if force:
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
                batch.dat_settings,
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
            GeometryState(
                i,
                f,
                q,
                batch.count,
                batch.keys,
                batch.dat_settings,
                self.grouped.geometry,
            ),
            predict,
        )

    @property
    def bytes(self):
        tensors = [
            self.anchor,
            self.saved_settings,
            self.control,
            self.vertex_dirty,
            self.node_dirty,
            self.guard_partial,
        ]
        tensors += [parent for parent, _, _ in self.trees]
        if self.grouped is None:
            tensors += [self.pairs, self.axes]
        if self.trees:
            tensors += [self.trees[0][2].rows, self.trees[0][2].sizes]
        return sum((t.numel() * t.element_size() for t in tensors)) + self.emit.bytes
