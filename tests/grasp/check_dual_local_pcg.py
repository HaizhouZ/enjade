# ruff: noqa: E402
"""Audit native local-PCG dual-state ownership and complete graph replay."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path[:0] = ["src", "scripts", "tests/grasp"]
from baseline_fixture import build
from state_snapshot import snapshot, restore
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--dat", choices=("motion", "radius"), default="motion")
    parser.add_argument("--residual-forwarding", action="store_true")
    parser.add_argument("--dt", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sim = build(args.worlds, 2)
    if args.dt is not None:
        sim.dt = args.dt
        for world in sim.worlds:
            world.args[1][int(world.header[Field.dt])] = args.dt
    if args.dat == "radius":
        from vertex_lab.dynamic_radius_dual_pcg import (
            install_dynamic_radius_dual_pcg,
        )

        install_dynamic_radius_dual_pcg(
            sim, 5, residual_forwarding=args.residual_forwarding
        )
    else:
        install_dual_state_local_pcg(
            sim, 5, residual_forwarding=args.residual_forwarding
        )
    b = sim.runtime_batches[0]
    p, local = b.nonlocal_step, b.compact_local
    n, W, layout = local.n, b.size, local.layout
    f = b.args[1].view(W, -1)
    i = b.args[0].view(W, -1)
    # Different velocity/target perturbations expose world-address mixups.
    b.velocity.view(W, n, 3)[:, :, 0].add_(
        torch.arange(W, device="cuda")[:, None] * 0.001
    )
    saved = snapshot(sim)
    finish_radius_audit = None
    if args.dat == "radius":
        from radius_dat_audit import audit

        finish_radius_audit = audit(sim)

    def field(name):
        start = layout[name]
        return f[:, start : start + 3 * n].view(W, n, 3)

    original_anchor, original_refresh = p.advance_anchor, p.refresh
    original_init, original_state = local.pcg.initialize, p.state
    counts = dict(anchor=0, refresh=[], assembly=0)
    histories = None

    def advance_anchor(first=False):
        nonlocal histories
        immutable = [
            p.trial,
            field(Field.old_q),
            field(Field.inertia),
            local.values["Prior1"],
            b.contact_slots.tensors["state"],
            p.complete.plane.plane_state,
        ]
        before = [v.clone() for v in immutable]
        if histories is None:
            histories = [v.clone() for v in immutable[1:4]]
        else:
            assert all(torch.equal(a, z) for a, z in zip(immutable[1:4], histories))
        original_anchor(first)
        assert all(torch.equal(a, z) for a, z in zip(immutable, before))
        assert torch.equal(p.q, p.anchor)
        assert torch.equal(field(Field.reference), p.anchor)
        counts["anchor"] += 1

    def refresh(first):
        assert torch.equal(p.q, p.anchor)
        original_refresh(first)
        if args.dat == "radius":
            from radius_dat_audit import check_incidence

            check_incidence(b)
        assert torch.equal(p.q, p.trial)
        assert torch.equal(field(Field.reference), p.trial)
        assert torch.equal(local.values["Q32"][:, :, :3], p.trial.permute(1, 0, 2))
        counts["refresh"].append(first)

    def initialize(*a):
        assert torch.equal(p.q, p.trial)
        counts["assembly"] += 1
        original_init(*a)

    def state(mode):
        if mode == "anchor_accept":
            expected = torch.addcmul(
                field(Field.reference), b.args[3].view(W, n, 3), b.args[4].view(W, n, 1)
            )
        elif mode == "trial_step":
            expected = p.trial + b.args[3].view(W, n, 3)
            fixed = (
                (
                    i[
                        :,
                        layout[Field.particle_flags] : layout[Field.particle_flags] + n,
                    ]
                    & 1
                )
                == 0
            ) | (
                f[:, layout[Field.particle_mass] : layout[Field.particle_mass] + n] == 0
            )
            expected[fixed] = b.target.view(W, n, 3)[fixed]
        original_state(mode)
        if mode in ("anchor_accept", "trial_step"):
            torch.testing.assert_close(p.q, expected, rtol=2e-6, atol=2e-7)

    p.advance_anchor, p.refresh, local.pcg.initialize, p.state = (
        advance_anchor,
        refresh,
        initialize,
        state,
    )
    sim.step()
    radius_audit = finish_radius_audit() if finish_radius_audit is not None else None
    assert counts == dict(anchor=3, refresh=[True, False], assembly=2)
    assert torch.equal(p.q, p.anchor)
    torch.testing.assert_close(
        b.velocity.view(W, n, 3), (p.anchor - field(Field.old_q)) / sim.dt
    )
    eager = {
        name: value.clone()
        for name, value in dict(
            q=p.q, trial=p.trial, anchor=p.anchor, velocity=b.velocity
        ).items()
    }
    if args.residual_forwarding:
        assert bool(local.pcg.history.abs().sum() > 0)
        eager["rf_history"] = local.pcg.normalized_history().clone()
    p.advance_anchor, p.refresh, local.pcg.initialize, p.state = (
        original_anchor,
        original_refresh,
        original_init,
        original_state,
    )
    restore(sim, saved)
    before_capture = [p.trial.clone(), p.anchor.clone(), p.q.clone()]
    sim.enable_graph()
    assert all(
        torch.equal(a, z) for a, z in zip((p.trial, p.anchor, p.q), before_capture)
    )
    errors = {}
    for replay in range(3):
        restore(sim, saved)
        if args.residual_forwarding:
            # A frame graph must clear history itself, even with unrelated carry
            # left in its input buffers from a preceding frame.
            local.pcg.history.fill_(0.25 + replay)
        sim.step()
        for name, current in dict(
            q=p.q, trial=p.trial, anchor=p.anchor, velocity=b.velocity
        ).items():
            torch.testing.assert_close(
                current,
                eager[name],
                rtol=2e-5,
                atol=2e-6 / sim.dt if name == "velocity" else 2e-6,
            )
            errors[name] = float((current - eager[name]).abs().max())
        if args.residual_forwarding:
            torch.testing.assert_close(
                local.pcg.normalized_history(),
                eager["rf_history"],
                rtol=2e-4,
                atol=2e-5,
            )
            errors["rf_history"] = float(
                (local.pcg.normalized_history() - eager["rf_history"]).abs().max()
            )
    # Isolate a local failure: neither trial nor anchor may publish for world0.
    old_trial, old_anchor = p.trial.clone(), p.anchor.clone()
    local.pcg.diagnostic.zero_()
    local.pcg.diagnostic[0, 1] = 1
    b.args[3].fill_(0.01)
    p.state("trial_step")
    assert int(b.storage["count"][0, 2]) & 16
    assert torch.equal(p.trial[0], old_trial[0])
    if W > 1:
        assert not bool(b.storage["count"][1:, 2].any())
        assert not torch.equal(p.trial[1:], old_trial[1:])
    p.state("anchor_bind")
    p.state("anchor_accept")
    assert torch.equal(p.anchor[0], old_anchor[0])
    # A pre-existing search failure must retain its actual cause.
    local.pcg.diagnostic.zero_()
    b.storage["count"][:, 2].zero_()
    b.storage["count"][0, 2] = 4
    p.state("trial_step")
    assert int(b.storage["count"][0, 2]) == 4
    result = dict(
        worlds=W,
        dat=args.dat,
        rf=args.residual_forwarding,
        radius_audit=radius_audit,
        outer=2,
        inner=5,
        dt=sim.dt,
        counts=counts,
        graph_replays=3,
        graph_max_abs_errors=errors,
        dat_history_isolation=True,
        failure_isolation=True,
        gap_max=float((eager["trial"] - eager["anchor"]).norm(dim=-1).max()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", result, flush=True)


if __name__ == "__main__":
    main()
