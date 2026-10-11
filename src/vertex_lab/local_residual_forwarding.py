"""RF orchestration with history/seed work integrated into local epilogues."""

import torch
from .compact_local_layout import world_lane_tile
from vertex_lab.kernel_api import (
    make_rf_vectors,
    make_rf_reduce,
    make_rf_update,
    make_rf_update_fused,
)


class LocalResidualForwardPCG:
    def __getattr__(self, name):
        return getattr(self.base, name)

    def __init__(self, base):
        self.base = base
        self.history = torch.zeros_like(base.direction)
        self.image = torch.zeros_like(base.direction)
        n, W = base.n, base.worlds
        tile = 128 // world_lane_tile(W)
        tiles = (n - base.bodies + tile - 1) // tile
        self.parts = torch.zeros((3, tiles, W), device="cuda", dtype=torch.float32)
        self.seed_parts = torch.zeros((3, base.products_count, W), device="cuda")
        self.rf_scalars = torch.zeros((5, W), device="cuda", dtype=torch.float32)
        self.vectors = {
            mode: make_rf_vectors(n, W, mode, base.bodies, base.geometry_n)
            for mode in (
                "seed_update",
                "direction",
                "project",
                "finish",
                "direction_finish",
            )
        }
        self.reductions = {
            mode: make_rf_reduce(
                W, base.products_count if mode == "seed" else tiles, mode, base.bodies
            )
            for mode in ("seed", "seed_update", "update")
        }
        self.update = make_rf_update(n, W, base.bodies)
        self.update_args = (
            base.inverse,
            base.displacement,
            base.residual,
            base.direction,
            base.action,
            self.image,
            self.parts,
            base.scalars,
            base.diagnostic,
            base.body_inverse,
        )
        self.rf_args = (
            base.inverse,
            base.vector_args[1],
            base.displacement,
            base.residual,
            base.direction,
            base.action,
            self.history,
            self.image,
            self.parts,
            base.scalars,
            self.rf_scalars,
            base.body_inverse,
        )

        self.fused_updates = (
            {
                finish: make_rf_update_fused(
                    n,
                    W,
                    base.bodies,
                    base.products_count,
                    base.geometry_n,
                    finish,
                    live_products=base.body_product_offset + base.bodies,
                )
                for finish in (False, True)
            }
            if n - base.bodies <= 128
            else None
        )
        base.bind_residual_forwarding(self)

    def initialize(self, *args):
        self.base.initialize_rf(*args)

    def begin_frame(self):
        self.history.zero_()

    def normalized_history(self):
        """Materialize logical history for diagnostics outside solver capture."""
        norm = self.history.norm(dim=(0, 1))
        return self.history / torch.where(norm > 0, norm, 1)

    def reduce(self, mode, parity=0):
        self.reductions[mode](
            self.seed_parts if mode == "seed" else self.parts,
            self.scalars,
            self.rf_scalars,
            self.diagnostic,
            parity,
        )

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        if color != 0:
            raise ValueError("RF LocalPCG only accepts its single color")
        if self.material_revisions != tuple(
            w.material_revision for w in self.pcg_group
        ):
            raise RuntimeError("Reinstall local PCG after material changes")
        with torch.cuda.nvtx.range("stage/local_pcg/assembly"):
            self.initialize(i, f, q, d, factors, lam, ks, color)
        self.solve()

    def seed(self):
        self.reduce("seed")
        self.vectors["seed_update"](*self.rf_args, 0)
        self.reduce("seed_update")
        self.vectors["finish" if self.inner == 1 else "project"](*self.rf_args, 0)

    def solve(self):
        """Solve the frozen local system after initialization."""
        with torch.cuda.nvtx.range("stage/local_pcg/rf_action"):
            self.base.recycled_action()
        with torch.cuda.nvtx.range("stage/local_pcg/rf_seed"):
            self.seed()
        for iteration in range(self.inner - 1):
            with torch.cuda.nvtx.range("stage/local_pcg/action"):
                self.matrix_action(reduce=self.fused_updates is None)
            with torch.cuda.nvtx.range("stage/local_pcg/update"):
                if self.fused_updates is not None:
                    self.fused_updates[iteration + 2 == self.inner](
                        *self.update_args,
                        self.history,
                        self.rf_scalars,
                        self.base.vector_args[1],
                        self.base.products,
                        iteration % 2,
                    )
                else:
                    self.update(*self.update_args, iteration % 2)
            if self.fused_updates is not None:
                continue
            with torch.cuda.nvtx.range("stage/local_pcg/rf_direction"):
                self.reduce("update", iteration % 2)
                mode = (
                    "direction_finish" if iteration + 2 == self.inner else "direction"
                )
                self.vectors[mode](*self.rf_args, iteration % 2)


def install_local_residual_forwarding(simulation):
    """Attach after dual-state installation; that owner resets history each step."""
    if simulation.graph is not None or simulation.time != 0:
        raise ValueError("Install RF before stepping or graph capture")
    for batch in simulation.runtime_batches:
        if isinstance(batch.compact_local.pcg, LocalResidualForwardPCG):
            raise ValueError("RF is already installed")
        rf = batch.compact_local.pcg = LocalResidualForwardPCG(batch.compact_local.pcg)
        for name in ("history", "image", "parts", "rf_scalars", "seed_parts"):
            batch.storage["dual_state_rf_" + name] = getattr(rf, name)
    return simulation
