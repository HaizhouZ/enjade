"""GPU smoke gate for the single baseline; no performance measurements."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from baseline_fixture import build


def run(expected_hashes=None):
    sim = build(worlds=8, sweeps=50)
    local = sim.groups[0][2]["local"]
    if expected_hashes:
        assert local.hashes == json.loads(expected_hashes.read_text()), (
            "Baseline kernel identity changed"
        )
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
        identity_matches_pre_cleanup=bool(expected_hashes),
        scope="One complete physical substep from recorded frame 109. No timing or grasp-hold claim.",
    )
    out = ROOT / "results/baseline/check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("VERTEX_GPU_EXECUTION_END", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--expected-hashes", type=Path)
    run(p.parse_args().expected_hashes)
