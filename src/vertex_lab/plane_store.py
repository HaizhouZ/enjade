"""Runtime ownership of direct plane state and the compact local adapter."""

import ast
import torch
from .tile_plane_store import (
    make_plane_table,
    make_plane_refresh,
    make_plane_dual,
    make_plane_count,
)


def plane_local_source(source, worlds, n, planes, layout):
    tree = ast.parse(source)
    tree.body[:0] = ast.parse(
        "from vertex_lab.tile_plane_store import plane_force"
    ).body
    factory = next(x for x in tree.body if isinstance(x, ast.FunctionDef))
    main = next(x for x in factory.body if isinstance(x, ast.FunctionDef))
    extra = (
        ast.parse(
            f"""def args(PlaneState:T.Tensor(({planes},{n},4,{worlds}),"float32"),PlaneActive:T.Tensor(({planes},{n},{worlds}),"int32"),PlaneDepth:T.Tensor(({planes},{n},{worlds}),"float32"),PlaneTable:T.Tensor(({worlds},{planes},22),"float32")):pass"""
        )
        .body[0]
        .args.args
    )
    main.args.args += extra
    hits = []

    class Insert(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node.targets[0]) == "mass":
                hits.append(1)
                return [
                    *ast.parse(
                        f"plane_force(vertex,w,{planes},F,Q,{layout!r},PlaneState,PlaneActive,PlaneDepth,PlaneTable,cf,ch)"
                    ).body,
                    node,
                ]
            return self.generic_visit(node)

    tree = Insert().visit(tree)
    assert len(hits) == 1, hits
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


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
        self.update = make_plane_refresh(
            batch.size, w.n, w.ni, w.nf, w.cap, self.planes, self.layout
        )
        self.dual = make_plane_dual(
            batch.size, w.n, w.ni, w.nf, self.planes, self.layout
        )
        self.publish = make_plane_count(batch.size)

    def refresh(self, first, predict, swept):
        b = self.batch
        i, f, q = self.i, self.f, self.q
        self.prepare_table(
            f,
            b.storage["planes"],
            b.storage["settings"],
            self.plane_old_normals,
            self.table,
            self.counts,
        )
        self.update(
            i,
            f,
            q,
            self.plane_state,
            self.plane_active,
            self.plane_depth,
            self.table,
            self.counts,
            self.status,
            int(predict),
            int(swept),
            int(first),
        )

    def finish(self):
        self.dual(
            self.f,
            self.q,
            self.plane_state,
            self.plane_active,
            self.plane_depth,
            self.table,
            self.plane_old_normals,
            self.status,
        )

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
