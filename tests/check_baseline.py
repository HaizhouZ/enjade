"""GPU smoke gate for the single baseline; no performance measurements."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from baseline_fixture import build


def run():
    sim = build(worlds=8, sweeps=50)
    local = sim.groups[0][2]["local"]
    batch = sim.runtime_batches[0]
    q_before = batch.args[2].clone()
    history_before = batch.contact_slots.tensors["state"].clone()
    print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    sim.enable_graph()
    torch.testing.assert_close(batch.args[2], q_before, rtol=0, atol=0)
    torch.testing.assert_close(
        batch.contact_slots.tensors["state"], history_before, rtol=0, atol=0
    )
    sim.step()
    torch.cuda.synchronize()
    assert torch.isfinite(batch.args[2]).all().item()
    assert torch.isfinite(batch.velocity).all().item()
    assert not batch.storage["count"][:, 2].any().item()
    assert batch.storage["count"][:, 1].sum().item() > 0
    root_error = 0.0
    negative_tets = 0
    for w in sim.worlds:
        q = w.args[2]
        pinned = torch.as_tensor(
            (w.model.data["particle_flags"] & 1) == 0, device="cuda"
        )
        root_error = max(root_error, (q[pinned] - w.target[pinned]).abs().max().item())
        t = q[
            torch.as_tensor(
                w.model.data["tet_indices"], device="cuda", dtype=torch.long
            )
        ]
        signed = (
            torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            * (t[:, 3] - t[:, 0])
        ).sum(1)
        negative_tets += (signed <= 0).sum().item()
    assert root_error == 0.0
    assert negative_tets == 0
    result = dict(
        worlds=8,
        vertices_per_world=6603,
        sweeps=50,
        graph_state_preserved=True,
        finite=True,
        capacity_status=0,
        root_error_m=root_error,
        negative_tets=negative_tets,
        kernel_hashes=local.hashes,
        scope="One complete physical substep from recorded frame 109. No timing or grasp-hold claim.",
    )
    out = ROOT / "results/baseline/check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("VERTEX_GPU_EXECUTION_END", flush=True)
    print(json.dumps(result, indent=2), flush=True)


def lifecycle():
    """GPU checks for specialization and invalidation, with no CPU physics oracle."""
    from vertex_lab.model import cloth
    from vertex_lab.runtime import Simulation

    models = [cloth(5, ground=False) for _ in range(3)]
    for i, model in enumerate(models):
        model.contact.capacity = 256
        model.data["tri_materials"][:, :2] *= 1 + 0.1 * i
        model.data["tri_materials"][::2, 0] *= 1.25
    sim = Simulation(models, dt=1 / 480, sweeps=2, group_size=2)
    sim.step()
    assert [batch.size for batch in sim.runtime_batches] == [2, 1]
    material = sim.worlds[0].model.data["tri_materials"].copy()
    material[1::2, 0] *= 1.4
    sim.worlds[0].update_material("tri_materials", material)
    sim.step()
    assert np.array_equal(sim.worlds[0].model.data["tri_materials"], material)
    model = cloth(6, ground=False)
    sim.replace_world(2, model, model.rest, np.zeros_like(model.rest))
    sim.step()
    sim.enable_graph()
    sim.step()
    torch.cuda.synchronize()
    for world in sim.worlds:
        assert torch.isfinite(world.args[2]).all().item()
        assert not world.count[2].item()
    assert sim.worlds[2].n == 36
    print(
        "GPU lifecycle passed: no planes, zero tets, 2+1 worlds, material edit, topology replacement, graph replay.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--lifecycle", action="store_true")
    lifecycle() if p.parse_args().lifecycle else run()
