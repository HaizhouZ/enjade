"""Motion-covered DAT owner; shares BVH topology, never mutates AL history."""

import torch
from .tile_motion_cache import (
    make_motion_prepare,
    make_motion_control,
    make_motion_retain,
    make_motion_grow,
    make_motion_refit,
    make_motion_query,
    make_motion_publish,
)
from .tile_motion_dat import make_motion_dat, make_motion_validate
from .tile_motion_filter import make_motion_filter


class MotionDAT:
    def __init__(self, batch, buffers=None):
        self.batch = batch
        world = batch.worlds[0]
        w, n, ni, nf = batch.size, world.n, world.ni, world.nf
        self.cap = batch.search_cache.capacity
        nodes = sum(spec[1] for spec in world.tree_specs)
        self.values = {}

        def allocate(name, shape, dtype=torch.float32):
            if buffers is None:
                value = torch.zeros(shape, device="cuda", dtype=dtype)
            else:
                value = buffers[name]
                if (
                    tuple(value.shape) != tuple(shape)
                    or value.dtype != dtype
                    or not value.is_contiguous()
                ):
                    raise ValueError(f"Invalid native MotionDAT buffer: {name}")
            self.values[name] = value
            batch.storage["motion_dat_" + name] = value
            return value

        self.boxes = allocate("boxes", (w, n, 2, 3))
        self.covered = allocate("covered", (w, n, 2, 3))
        self.bounds = allocate("bounds", (w, nodes, 2, 3))
        self.dirty = allocate("dirty", (w, n), torch.int32)
        self.moving = allocate("moving", (w, n), torch.int32)
        self.node_dirty = allocate("node_dirty", (w, nodes), torch.int32)
        self.partial = allocate("partial", (w, (n + 127) // 128), torch.int32)
        self.control = allocate("control", (w, 8), torch.int32)
        self.pairs = allocate("pairs", (w, self.cap, 5), torch.int32)
        self.scratch = allocate("scratch", (w, self.cap, 5), torch.int32)
        self.active = allocate("active", (w, self.cap), torch.int32)
        self.axes = allocate("axes", (w, self.cap, 3))
        self.planes = allocate("planes", (w, self.cap, 5), torch.float64)
        self.failure = allocate("failure", (w, 6, 8), torch.float64)
        self.core = [
            batch.args[0].view(w, ni),
            batch.args[1].view(w, nf),
            batch.args[2].view(w, n, 3),
            batch.args[3].view(w, n, 3),
            batch.args[4].view(w, n),
        ]
        self.target = batch.storage["target"].view(w, n, 3)
        self.prepare = make_motion_prepare(w, n, ni, nf)
        self.publish_control = make_motion_control(w, n)
        self.retain = make_motion_retain(w, n, self.cap, nodes)
        self.publish = make_motion_publish(w, n, self.cap)
        self.truncate = make_motion_dat(w, n, ni, nf, self.cap)
        self.validate = make_motion_validate(w, n, ni, nf, self.cap)
        self.filter = make_motion_filter(w, n, self.cap)
        self.trees = []
        self.refits = []
        offset = 0
        ne = len(world.model.data["edge_indices"])
        for spec, tree, cached in zip(
            world.tree_specs, batch.trees, batch.search_cache.trees
        ):
            kind, nn, levels = spec
            topology, _, refits, _ = tree
            parents = cached[0]
            grow = make_motion_grow(w, n, ni, nodes, nn, levels[0], offset, kind)
            query = make_motion_query(w, n, ni, nodes, nn, offset, kind, ne, self.cap)
            self.trees.append(
                (
                    topology.view(w, nn, 4),
                    refits[0][1].view(w, levels[0]),
                    parents,
                    grow,
                    query,
                )
            )
            self.refits.append(
                [
                    (
                        make_motion_refit(
                            w, n, ni, nodes, nn, offset, kind, depth == 0, count
                        ),
                        refits[depth][1].view(w, count),
                    )
                    for depth, count in enumerate(levels)
                ]
            )
            offset += nn

    def __call__(self, color):
        status = self.batch.storage["count"]
        self.prepare(
            *self.core,
            self.target,
            self.boxes,
            self.covered,
            self.dirty,
            self.moving,
            self.partial,
            status,
            color,
            self.batch.search_cache.slack,
        )
        self.publish_control(self.partial, self.control, color)
        self.retain(
            self.dirty,
            self.node_dirty,
            self.bounds,
            self.pairs,
            self.scratch,
            self.control,
            int(color == -1),
        )
        # Publish all expanded bounds before either query sees them.
        for index, (topology, leaves, parents, grow, _) in enumerate(self.trees):
            if color == -1:
                for refit, level in self.refits[index]:
                    refit(self.core[0], self.covered, topology, level, self.bounds)
            else:
                grow(
                    self.core[0],
                    self.covered,
                    self.dirty,
                    topology,
                    leaves,
                    parents,
                    self.bounds,
                    self.node_dirty,
                    self.control,
                )
        for topology, _, _, _, query in self.trees:
            query(
                self.core[0],
                self.covered,
                self.dirty,
                topology,
                self.bounds,
                self.node_dirty,
                self.scratch,
                self.control,
                status,
            )
        self.publish(self.pairs, self.scratch, self.core[2], self.axes, self.control)
        self.filter(
            self.core[2],
            self.core[3],
            self.moving,
            self.boxes,
            self.pairs,
            self.axes,
            self.active,
            self.control,
        )
        self.truncate(
            *self.core,
            self.boxes,
            self.pairs,
            self.active,
            self.planes,
            self.failure,
            self.control,
            status,
        )
        self.validate(
            *self.core, self.pairs, self.active, self.planes, self.control, status
        )

    @property
    def bytes(self):
        return sum(
            value.numel() * value.element_size() for value in self.values.values()
        )
