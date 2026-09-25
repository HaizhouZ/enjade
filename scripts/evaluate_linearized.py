"""Same saved full state: native vs sweep-linearized material, fixed budgets."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.linearized_material import LinearizedLocal
from vertex_lab.tile_diagnostics import make_component
from vertex_lab.fields import Field
from simulate_grasp import metrics, volumes


def run(frame, repeats, pipeline="linearized"):
    model = Model.load("data/original-grasp-v3/model.npz")
    motion = dict(np.load("data/original-grasp-v3/motion.npz"))
    native = Path(
        "/home/harper/Documents/moto_sim/build/newton_dat_soft_gripper_2026-09-24/color_0/all-particles.npz"
    )
    with np.load(native) as a:
        q, v = a["q"][frame - 1].copy(), a["v"][frame - 1].copy()
    goal = model.rest.copy()
    for side in (1, 2):
        goal[motion["group"] == side] += (
            motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
        )
    sim = Simulation([model], dt=1 / 480, sweeps=50, pipeline="offsets")
    w = sim.worlds[0]
    w.args[2].copy_(device(q))
    w.velocity.copy_(device(v))
    w.set_targets(goal)
    w.state("drive")
    # One baseline warm step supplies a common evolving contact/history state.
    sim.enable_graph()
    sim.step()
    group, args, stages, nc = sim.groups[0]
    original = stages["local"]
    from vertex_lab.element_assembly import ElementAssembly

    candidate = (
        ElementAssembly(group)
        if pipeline == "element_assembly"
        else LinearizedLocal(group, compact=True)
    )
    tensors = []

    def keep(x):
        if isinstance(x, torch.Tensor):
            tensors.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                keep(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                keep(v)

    keep(w.args)
    for b in sim.runtime_batches:
        keep(b.storage)
        keep(b.trees)
        if b.search_cache:
            keep(vars(b.search_cache))
    saved = [t.clone() for t in tensors]

    def restore():
        for t, s in zip(tensors, saved):
            t.copy_(s)
        sim.failed = False
        sim.time = 0.0

    probe = make_component(w.n, w.ni, w.nf, w.cap, 4, True)
    output = torch.empty((w.n, 12), device="cuda")
    rows = []
    states = {}
    for budget in (5, 10, 20, 50):
        sim.sweeps = budget
        graphs = {}
        for mode in ("native", pipeline):
            stages["local"] = original if mode == "native" else candidate
            if mode == "native":
                stages.pop("sweep_prepare", None)
            else:
                stages["sweep_prepare"] = candidate.prepare
            restore()
            sim.enable_graph()
            graphs[mode] = sim.graph
        times = {k: [] for k in graphs}
        endpoints = {}
        for repeat in range(repeats + 2):
            for mode in (
                ("native", pipeline) if repeat % 2 == 0 else (pipeline, "native")
            ):
                restore()
                torch.cuda.synchronize()
                sim.graph = graphs[mode]
                start = time.perf_counter()
                w.state("drive")
                sim.step()
                elapsed = (time.perf_counter() - start) * 1000
                if repeat >= 2:
                    times[mode].append(elapsed)
                endpoints[mode] = w.positions()
                if repeat == repeats + 1:
                    for color in range(nc):
                        probe(*[w.args[i] for i in (0, 1, 2, 3, 5, 6)], output, color)
                    f = output.cpu().numpy()[:, :3]
                    fp = w.args[1].cpu().numpy()
                    h = w.header
                    mass = fp[h[Field.particle_mass] : h[Field.particle_mass] + w.n]
                    inertia = fp[h[Field.inertia] : h[Field.inertia] + w.n * 3].reshape(
                        -1, 3
                    )
                    residual = (
                        f + (inertia - endpoints[mode]) * mass[:, None] / sim.dt**2
                    )
                    active = ((model.data["particle_flags"] & 1) != 0) & (mass > 0)
                    rn = np.linalg.norm(residual[active], axis=1)
                    velocity = w.velocity.cpu().numpy()
                    row = metrics(w, motion, volumes(model.rest, motion["tet"]), frame)
                    row.update(
                        mode=mode,
                        sweeps=budget,
                        complete_ms_p50=float(np.median(times[mode])),
                        force_residual_max_N=float(rn.max()),
                        force_residual_rms_N=float(np.sqrt(np.mean(rn**2))),
                        max_speed_m_per_s=float(np.linalg.norm(velocity, axis=1).max()),
                        kinetic_energy_J=float(
                            0.5 * np.sum(mass[:, None] * velocity**2)
                        ),
                    )
                    rows.append(row)
                    states[f"{mode}_{budget}"] = endpoints[mode]
        difference = np.linalg.norm(endpoints["native"] - endpoints[pipeline], axis=1)
        for row in rows[-2:]:
            row["paired_max_position_difference_m"] = float(difference.max())
        print(json.dumps(rows[-2:]), flush=True)
    np.savez_compressed(f"results/{pipeline}-state-{frame}.npz", **states)
    return dict(
        frame=frame,
        rows=rows,
        extra_bytes=candidate.bytes,
        scope="Identical saved state after one native warm substep, same dt and budgets. Force residual uses the original nonlinear material/current clamp and last solve contact geometry; not a re-detected endpoint KKT certificate. Timings include preparation, search, DAT, history, integration, drive and completion; exclude restores and diagnostics.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", nargs="+", type=int, default=[56, 110, 156])
    p.add_argument(
        "--pipeline", choices=("linearized", "element_assembly"), default="linearized"
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--output", type=Path, default=Path("results/linearized-states.json")
    )
    a = p.parse_args()
    results = []
    for f in a.frames:
        results.append(run(f, a.repeats, a.pipeline))
        a.output.write_text(json.dumps(results, indent=2) + "\n")
