# ruff: noqa: E402
"""Check native DAT dispatch, fixed sweep reference, and VBD graph replay."""

import sys

import torch

sys.path[:0] = ["src", "scripts", "tests/grasp"]
from baseline_fixture import build
from state_snapshot import snapshot, restore
from vertex_lab.common.fields import Field


def main():
    sim = build(worlds=8, sweeps=2)
    batch = sim.runtime_batches[0]
    owner = batch.nonlocal_step
    local = batch.compact_local
    stages = owner.stages
    n, worlds = local.n, batch.size
    q = batch.args[2].view(worlds, n, 3)
    d = batch.args[3].view(worlds, n, 3)
    f = batch.args[1].view(worlds, -1)
    start = local.layout[Field.reference]
    reference = f[:, start : start + 3 * n].view(worlds, n, 3)
    saved = snapshot(sim)
    original_dat = stages["dat"]
    original_final = owner.complete.last_dat
    original_local = stages["local"]
    original_apply = stages["apply"]
    calls = dict(dat=0, final=0, local=0)

    def dat(*args):
        calls["dat"] += 1
        original_dat(*args)

    def final(*args):
        calls["final"] += 1
        original_final(*args)

    def solve(*args):
        before = reference.clone()
        original_local(*args)
        assert torch.equal(reference, before)
        calls["local"] += 1

    def apply(*args):
        before = reference.clone()
        original_apply(*args)
        assert torch.equal(reference, before)
        torch.testing.assert_close(q, reference + d, rtol=2e-6, atol=2e-7)

    stages["dat"], stages["local"], stages["apply"] = dat, solve, apply
    owner.complete.last_dat = final
    sim.step()
    nc = batch.worlds[0].nc
    assert calls == dict(dat=2 * (nc - 1), final=3, local=2 * nc), calls
    assert not sim.failed and bool(torch.isfinite(q).all())
    eager = q.clone()
    stages["dat"], stages["local"], stages["apply"] = (
        original_dat,
        original_local,
        original_apply,
    )
    owner.complete.last_dat = original_final
    restore(sim, saved)
    sim.enable_graph()
    for _ in range(3):
        restore(sim, saved)
        sim.step()
        torch.testing.assert_close(q, eager, rtol=2e-5, atol=2e-6)
    print("PASS native VBD DAT", calls, "3 graph replays", flush=True)


if __name__ == "__main__":
    main()
