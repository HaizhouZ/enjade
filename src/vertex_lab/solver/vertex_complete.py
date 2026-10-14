# ruff: noqa: E741
"""Ownership of fused prediction and final-color vertex work."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

from types import SimpleNamespace
import torch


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
            mode: bind(
                load_kernel(
                    "solver.vertex_kernels.vertex_complete_program",
                    mode,
                    cache.completion_tile,
                    True,
                    False,
                    bool(local.layout[Field.shape_geometry]),
                ),
                views={19: (W, 14)},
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
        self.last_dat = load_kernel("contact.vbd_dat.final_dat_program", 32)
        self.dat_args = [
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            dat.geometry,
        ]
        self.predict_kernel = bind(
            load_kernel(
                "solver.vertex_kernels.predict_planes_program",
                int(batch.swept_prediction),
                256,
            ),
            views={
                0: (W, w.ni),
                1: (W, w.nf),
                2: (W, w.n, 3),
                3: (W, w.n, 3),
                4: (W, w.n, 3),
                5: (W, w.n, 3),
                6: (W, w.n, 3),
                7: (W, w.n),
                8: (W, 3),
            },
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
