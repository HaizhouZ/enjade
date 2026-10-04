# ruff: noqa: E402
"""Experimental full-step vs frozen-metric residual backtracking from one capture."""

import sys

sys.path[:0] = ["src", "tests/grasp"]
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from state_snapshot import snapshot
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def cpu(t):
    with torch.cuda.nvtx.range("ablation/readback"):
        return t.detach().cpu().numpy().copy()


def copies(tensors):
    unique = {
        (t.data_ptr(), t.numel(), t.element_size()): t
        for t in tensors
        if isinstance(t, torch.Tensor)
    }
    with torch.cuda.nvtx.range("ablation/snapshot"):
        return [(t, t.clone()) for t in unique.values()]


def restore(saved):
    with torch.cuda.nvtx.range("ablation/restore"):
        for t, old in saved:
            t.copy_(old)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--end-frame", type=int, default=100)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    src = Path("results/motosim-dat-fix/sandwich-20x5")
    m = Model.load(src / "model.npz")
    meta = json.loads((src / "run.json").read_text())
    n = m.soft_vertex_count
    sim = Simulation(
        [m], dt=meta["dt"], sweeps=20, gravity=meta["gravity"], cache_capacity=262144
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    qprefix = []
    pprefix = []
    for f in range(11):
        if f:
            sim.step()
        qprefix.append(sim.worlds[0].positions())
        pprefix.append(cpu(sim.worlds[0].body_pose))
    reference = np.load(src / "trajectory.npz")["q"]
    np.testing.assert_array_equal(qprefix, reference[:11])
    native_graph = sim.graph
    sim.graph = None
    w = sim.worlds[0]
    b = sim.runtime_batches[0]
    dual = b.nonlocal_step
    pcg = b.compact_local.pcg
    body = b.rigid_bodies
    v = b.compact_local.values
    saved = snapshot(sim)
    saved += copies(
        [
            t
            for owner in [pcg, pcg.base, body]
            for t in vars(owner).values()
            if isinstance(t, torch.Tensor)
        ]
    )
    time = sim.time
    if a.profile:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for label, graph in [
            ("native_graph", native_graph),
            ("native_uncaptured", None),
        ]:
            restore(saved)
            sim.time = time
            sim.failed = False
            sim.graph = graph
            with torch.cuda.nvtx.range("profile/" + label):
                sim.step()
                torch.cuda.synchronize()
        sim.graph = None
        restore(saved)
        sim.time = time
    # Candidate evaluation mutates these buffers, but does not touch search or AL.
    names = [
        "AllQ",
        "AllD",
        "AllF",
        "Q32",
        "Status",
        "PcgInv",
        "PcgResidual",
        "PcgDirection",
        "PcgDisplacement",
        "PcgDiagnostic",
        "PcgProducts",
        "ContactH",
        "ContactResponse",
        "BodyInverse",
        "BodyPartial",
        "RFSeed",
        "RFScalars",
    ]
    scratch = [v[k] for k in names] + [dual.trial, body.trial, pcg.scalars]
    old_init = pcg.initialize
    old_state = dual.state
    old_finish = b.contact_slots.finish
    old_anchor = dual.advance_anchor
    tri = m.data["tri_indices"]
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    rest = np.linalg.norm(m.rest[edges[:, 0]] - m.rest[edges[:, 1]], axis=1)
    v0 = m.rest[tri].astype(float)
    area0 = np.linalg.norm(np.cross(v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]), axis=1)
    mode = "full"
    frame = 10
    outer = 0
    rows = []
    f0 = None
    M = None

    def metric(f):
        return float(
            np.einsum("ij,ijk,ik->", f[:n], M[0], f[:n])
            + np.einsum("ij,ijk,ik->", f[n:].reshape(-1, 6), M[1], f[n:].reshape(-1, 6))
        )

    def initialize(*args):
        nonlocal outer, f0, M
        old_init(*args)
        outer += 1
        f0 = cpu(pcg.residual)[..., 0].astype(float)
        inv = cpu(pcg.inverse)[:n, :, 0].astype(float)
        blocks = np.zeros((n, 3, 3))
        ix = np.triu_indices(3)
        blocks[:, ix[0], ix[1]] = inv
        blocks[:, ix[1], ix[0]] = inv
        M = (blocks, cpu(pcg.body_inverse)[..., 0].astype(float))

    pcg.initialize = initialize

    def eval_rhs():
        with torch.cuda.nvtx.range("ablation/assemble_rhs"):
            pcg.base.initialize_rf(*b.args, 0)
        f = cpu(pcg.residual)[..., 0].astype(float)
        return dict(
            merit=metric(f),
            soft_rhs_N=float(np.linalg.norm(f[:n])),
            diagnostic=cpu(pcg.diagnostic).tolist(),
        )

    def shape(x):
        x = x[w.public_order]
        lengths = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) / rest
        verts = x[tri]
        area = (
            np.linalg.norm(
                np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]), axis=1
            )
            / area0
        )
        return dict(
            max_edge_ratio=float(lengths.max()),
            min_area_ratio=float(area.min()),
            max_area_ratio=float(area.max()),
            cloth_min_z_m=float(x[:n, 2].min()),
            lower_min_z_m=float(x[n : n + 8, 2].min()),
        )

    def state(which):
        if which != "trial_step":
            return old_state(which)
        if np.any(cpu(pcg.diagnostic)):
            return old_state(which)
        backup = copies(scratch)
        step = dual.state_args[3].clone()
        compact_step = pcg.displacement.clone()
        row = dict(
            frame=frame,
            outer=outer,
            initial_soft_rhs_N=float(np.linalg.norm(f0[:n])),
            initial_merit=metric(f0),
            linear_soft_rhs_N=float(np.linalg.norm(cpu(pcg.residual)[:n, :, 0])),
            samples=[],
        )
        chosen = 0.0
        accepted = None
        for alpha in [1.0] if mode == "full" else [2.0 ** (-i) for i in range(11)]:
            restore(backup)
            dual.state_args[3].copy_(step * alpha)
            pcg.displacement.copy_(compact_step * alpha)
            old_state("trial_step")
            body.state("trial")
            body.publish(body.trial, dual.trial)
            test = eval_rhs()
            test["alpha"] = alpha
            row["samples"].append(test)
            valid = (
                np.isfinite(test["merit"])
                and test["merit"] >= 0
                and not np.any(test["diagnostic"])
            )
            if mode == "full" or (
                valid and test["merit"] <= (1 - 1e-4 * alpha) * row["initial_merit"]
            ):
                chosen = alpha
                accepted = test
                break
        restore(backup)
        dual.state_args[3].copy_(step * chosen)
        pcg.displacement.copy_(compact_step * chosen)
        row.update(
            alpha=chosen,
            trials=len(row["samples"]),
            accepted_before_AL=accepted
            or dict(merit=row["initial_merit"], soft_rhs_N=row["initial_soft_rhs_N"]),
        )
        rows.append(row)
        old_state(which)

    dual.state = state

    def finish(*args, **kwargs):
        old_finish(*args, **kwargs)
        if rows and rows[-1]["frame"] == frame and rows[-1]["outer"] == outer:
            backup = copies(scratch)
            rows[-1]["after_AL"] = eval_rhs()
            restore(backup)

    b.contact_slots.finish = finish

    def anchor(*args, **kwargs):
        old_anchor(*args, **kwargs)
        if rows and rows[-1]["frame"] == frame and rows[-1]["outer"] == outer:
            rows[-1]["anchor_shape"] = shape(cpu(dual.anchor)[0])
            rows[-1]["trial_shape"] = shape(cpu(dual.trial)[0])
            rows[-1]["trial_anchor_max_m"] = float(
                np.linalg.norm(cpu(dual.trial - dual.anchor)[0, :n], axis=1).max()
            )

    dual.advance_anchor = anchor

    summaries = {}
    for mode in ["full", "backtrack", "full_replay"]:
        restore(saved)
        sim.time = time
        sim.failed = False
        rows = []
        trajectory = list(qprefix)
        poses = list(pprefix)
        failure = None
        end = 11 if mode == "full_replay" else a.end_frame
        for frame in range(11, end + 1):
            outer = 0
            # Replay must use the original full acceptance branch.
            active_mode = mode
            if mode == "full_replay":
                mode = "full"
            try:
                with torch.cuda.nvtx.range("profile/" + active_mode):
                    sim.step()
                    if a.profile:
                        torch.cuda.synchronize()
            except RuntimeError as error:
                failure = dict(frame=frame, error=str(error))
                mode = active_mode
                break
            mode = active_mode
            trajectory.append(w.positions())
            poses.append(cpu(w.body_pose))
            if frame == 11 and mode.startswith("full"):
                np.testing.assert_array_equal(trajectory[-1], reference[11])
            if frame % 5 == 0 or frame == 11:
                recent = [r for r in rows if r["frame"] == frame]
                print(
                    mode,
                    frame,
                    "edge",
                    shape(cpu(dual.anchor)[0])["max_edge_ratio"],
                    "alpha",
                    float(np.mean([r["alpha"] for r in recent])),
                    flush=True,
                )
        output = a.output / mode
        output.mkdir()
        np.savez_compressed(
            output / "trajectory.npz", q=trajectory, pose=poses, dt=meta["dt"]
        )
        m.save(output / "model.npz")
        (output / "outer-trace.json").write_text(json.dumps(rows, indent=2) + "\n")
        result = dict(
            mode=mode,
            completed_frames=len(trajectory) - 1,
            failure=failure,
            alpha_zero_count=sum(r["alpha"] == 0 for r in rows),
            outer_count=len(rows),
            mean_alpha=float(np.mean([r["alpha"] for r in rows])),
            frame11_baseline_bitwise=mode.startswith("full"),
            scope="Same captured frame10; all original DAT and dynamic bodies; only trial acceptance differs.",
        )
        summaries[mode] = result
        (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "run.json").write_text(
            json.dumps(
                dict(
                    meta,
                    experiment=mode,
                    source_capture_frame=10,
                    frames=end,
                    executed_steps=len(trajectory) - 1,
                    complete_duration=failure is None and len(trajectory) - 1 == end,
                ),
                indent=2,
            )
            + "\n"
        )
    assert summaries["full_replay"]["completed_frames"] == 11
    if a.profile:
        torch.cuda.cudart().cudaProfilerStop()
    (a.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(summaries, flush=True)


if __name__ == "__main__":
    main()
