# ruff: noqa: E741
"""Ownership of fused prediction and final-color vertex work."""

from vertex_lab.aot.kernel_api import make_vertex_complete, make_predict_planes
from vertex_lab.aot.kernel_api import make_final_dat
from types import SimpleNamespace
import torch
from vertex_lab.common.fields import Field


class VertexComplete:
    def __init__(self, batch, local, dat):
        self.batch, self.local = (batch, local)
        w, W = (batch.worlds[0], batch.size)
        plane, cache = (batch.plane_store, batch.search_cache)
        if plane is None:
            plane = SimpleNamespace(planes=0)
            for name, shape, dtype in (
                (
                    "plane_state",
                    (0, w.n, 8 if w.model.analytic_collision else 4, W),
                    torch.float32,
                ),
                ("plane_active", (0, w.n, W), torch.int32),
                ("plane_depth", (0, w.n, W), torch.float32),
                ("table", (W, 0, 22), torch.float32),
                ("plane_old_normals", (W, 0, 3), torch.float32),
                ("counts", (W,), torch.int32),
            ):
                value = torch.zeros(shape, dtype=dtype, device="cuda")
                setattr(plane, name, value)
                batch.storage["plane_empty_" + name] = value
        self.plane = plane
        self.kernels = {
            mode: make_vertex_complete(
                worlds=W,
                n=w.n,
                ni=w.ni,
                nf=w.nf,
                planes=plane.planes,
                layout=local.layout,
                mode=mode,
                tile=cache.completion_tile,
            )
            for mode in ("prediction", "continue", "final")
        }
        self.args = [
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            batch.args[2].view(W, w.n, 3),
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            local.values["Q32"],
            local.values["Error"],
            batch.storage["count"],
            batch.storage["velocity"],
            plane.plane_state,
            plane.plane_active,
            plane.plane_depth,
            plane.table,
            plane.plane_old_normals,
            plane.counts,
            local.values["ContactH"],
            batch.storage["degrees"],
            batch.storage["cursor"],
            cache.anchor,
            batch.settings,
            cache.saved_settings,
            cache.vertex_dirty,
            cache.control,
            cache.guard_partial,
            cache.slack,
            local.values["BodyPose"],
            local.values["BodyPrior"],
        ]
        self.last_dat = make_final_dat(
            worlds=W, n=w.n, ni=w.ni, nf=w.nf, cap=w.cap, pairs=32
        )
        self.dat_args = [
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            dat.geometry,
        ]
        self.predict_kernel = make_predict_planes(
            worlds=W,
            n=w.n,
            ni=w.ni,
            nf=w.nf,
            tile=256,
            layout=local.layout,
            planes=plane.planes,
            swept=int(batch.swept_prediction),
        )

    def predict(self):
        b, p = (self.batch, self.plane)
        if p.planes:
            p.prepare_table(
                p.f,
                b.storage["planes"],
                b.storage["settings"],
                p.plane_old_normals,
                p.table,
                p.counts,
                p.layout[Field.dt],
            )
        i, f, q, d, factors, _, _ = b.args
        self.predict_kernel(
            i,
            f,
            q,
            d,
            b.velocity,
            b.force,
            b.target,
            factors,
            b.gravity,
            p.table,
            p.counts,
        )

    def finish(self, mode, color):
        self.last_dat(*self.dat_args, color, self.plane.counts, int(mode != "final"))
        self.kernels[mode](*self.args, color)
