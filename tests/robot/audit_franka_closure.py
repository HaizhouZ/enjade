"""Read-only, captured per-outer force/residual audit of the matched finger scene."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_franka_fingers as comparison
import numpy as np
import torch
from vertex_lab.fields import Field

FRAMES = {96, 120, 144, 180, 181, 185, 190, 205, 240, 270, 274, 292, 293}
_original_install = comparison.install_dual_state_local_pcg


class ClosureAudit:
    def __init__(self, sim):
        batch = sim.runtime_batches[0]
        local, body = batch.compact_local, batch.rigid_bodies
        rf = local.pcg
        self.out = Path(sys.argv[sys.argv.index("--output") + 1])
        n = body.geometry_n
        old = local.layout[Field.old_q]
        self.sources = dict(
            pose=body.trial,
            inertia=body.inertia,
            partial=body.partial,
            joint_partial=body.joints.partial,
            joint_response=body.joints.response,
            joint_jacobian=body.joints.jacobian,
            joint_state=body.joints.values,
            rhs=rf.base.residual,
            inverse=body.inverse,
            q=local.values["AllQ"].view(1, n, 3),
            old_q=local.values["AllF"][:, old : old + 3 * n].view(1, n, 3),
            plane_state=local.values["PlaneState"],
            plane_active=local.values["PlaneActive"],
            plane_depth=local.values["PlaneDepth"],
            plane_table=local.values["PlaneTable"],
        )
        self.data = {
            k: torch.empty((20, *v.shape), dtype=v.dtype, device=v.device)
            for k, v in self.sources.items()
        }
        self.data["residual"] = torch.empty_like(self.data["rhs"])
        self.data["displacement"] = torch.empty_like(self.data["rhs"])
        self.data["dat_factor"] = torch.empty((21, *body.factor.shape), device="cuda")
        self.data["dat_trial"] = torch.empty((21, *body.trial.shape), device="cuda")
        self.data["dat_anchor"] = torch.empty_like(self.data["dat_trial"])
        self.last_sources = {
            name: local.values[name]
            for name in (
                "SlotIds",
                "SlotWeights",
                "SlotRows",
                "ContactResponse",
                "ContactCounts",
            )
        }
        self.last_sources["ContactNormals"] = local.values["ContactData"][:, 3:6]
        self.last_sources["ContactControl"] = batch.contact_slots.tensors["control"]
        self.last_data = {
            name: torch.empty_like(value) for name, value in self.last_sources.items()
        }
        self.data["dat_plane_cap"] = torch.empty_like(self.data["dat_factor"])
        self.idx = 0
        self.dat_idx = 0
        init, solve = rf.initialize, rf.solve

        def initialize(*args):
            init(*args)
            for key, value in self.sources.items():
                self.data[key][self.idx].copy_(value)
            if self.idx == 19:
                for key, value in self.last_sources.items():
                    self.last_data[key].copy_(value)

        def solved():
            solve()
            self.data["residual"][self.idx].copy_(rf.base.residual)
            self.data["displacement"][self.idx].copy_(rf.base.displacement)
            self.idx = (self.idx + 1) % 20

        rf.initialize, rf.solve = initialize, solved
        dual = batch.nonlocal_step
        advance = dual.advance_anchor

        def advanced(*args, **kwargs):
            advance(*args, **kwargs)
            self.data["dat_factor"][self.dat_idx].copy_(body.factor)
            self.data["dat_plane_cap"][self.dat_idx].copy_(
                dual.retained_dat.relative_accept.caps[:, n:]
            )
            self.data["dat_trial"][self.dat_idx].copy_(body.trial)
            self.data["dat_anchor"][self.dat_idx].copy_(body.anchor)
            self.dat_idx = (self.dat_idx + 1) % 21

        dual.advance_anchor = advanced
        self.constants = dict(
            chunks=body.chunks.cpu().numpy(),
            ranges=body.ranges.cpu().numpy(),
            params=body.params.cpu().numpy(),
            owners=local.values["AllI"][
                0, local.layout[Field.vertex_body] : local.layout[Field.vertex_body] + n
            ]
            .cpu()
            .numpy(),
        )
        step = sim.step

        def stepped(*args, **kwargs):
            result = step(*args, **kwargs)
            frame = round(sim.time / (1 / 120))
            if frame in FRAMES:
                np.savez_compressed(
                    self.out / f"audit-{frame:04d}.npz",
                    **{k: v.cpu().numpy() for k, v in self.data.items()},
                    **{k: v.cpu().numpy() for k, v in self.last_data.items()},
                    **self.constants,
                )
            return result

        sim.step = stepped


def install(sim, *args, **kwargs):
    result = _original_install(sim, *args, **kwargs)
    sim.closure_audit = ClosureAudit(sim)
    return result


if __name__ == "__main__":
    comparison.install_dual_state_local_pcg = install
    comparison.main()
