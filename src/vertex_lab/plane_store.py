# ruff: noqa: E741
"""Runtime ownership of direct plane state and the compact local adapter."""

import torch
from .tile_plane_store import make_plane_table, make_plane_count


class PlaneStore:
    def __init__(self, batch):
        w = batch.worlds[0]
        self.batch = batch
        self.planes = len(w.model.planes)
        self.layout = tuple(map(int, w.header))
        self.i = batch.args[0].view(batch.size, w.ni)
        self.f = batch.args[1].view(batch.size, w.nf)
        self.q = batch.args[2].view(batch.size, w.n, 3)
        self.status = batch.storage["count"]
        shapes = {
            "plane_state": (self.planes, w.n, 4),
            "plane_active": (self.planes, w.n),
            "plane_depth": (self.planes, w.n),
            "plane_old_normals": (self.planes, 3),
        }
        for key, shape in shapes.items():
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    setattr(
                        world,
                        key,
                        torch.zeros(
                            shape,
                            device="cuda",
                            dtype=torch.int32
                            if key == "plane_active"
                            else torch.float32,
                        ),
                    )
                values.append(getattr(world, key))
            axis = -1 if key != "plane_old_normals" else 0
            combined = torch.stack(values, dim=axis)
            batch.storage[key] = combined
            for index, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined.select(combined.ndim - 1 if axis == -1 else 0, index),
                )
            setattr(self, key, combined)
        self.table = torch.empty((batch.size, self.planes, 22), device="cuda")
        self.counts = torch.zeros((batch.size,), dtype=torch.int32, device="cuda")
        for index, world in enumerate(batch.worlds):
            world.plane_table = self.table[index]
            world.direct_contacts = True
        batch.storage.update(plane_table=self.table, plane_counts=self.counts)
        self.prepare_table = make_plane_table(
            batch.size, self.planes, w.ni, w.nf, self.layout
        )
        self.publish = make_plane_count(batch.size)

    def bind(self, local):
        local.values.update(
            PlaneState=self.plane_state,
            PlaneActive=self.plane_active,
            PlaneDepth=self.plane_depth,
            PlaneTable=self.table,
        )

    @property
    def bytes(self):
        return sum(
            (
                t.numel() * t.element_size()
                for t in (
                    self.plane_state,
                    self.plane_active,
                    self.plane_depth,
                    self.plane_old_normals,
                    self.table,
                    self.counts,
                )
            )
        )
