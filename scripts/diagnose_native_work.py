"""Fixed-state work removal in the same compiled native local kernel.

This is a cost diagnostic, not a simulation variant. No ablated state is advanced.
All variants use the same binary, launch grid, color sequence and original solver.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.packing import FLOAT, INT
from vertex_lab.runtime import Simulation, device


VARIANTS = {
    "full": ((), ()),
    "without_membrane_evaluation": (("tri_materials",), ()),
    "without_bending_evaluation": (("edge_bending_properties",), ()),
    "without_tet_evaluation": (("tet_materials",), ()),
    "without_all_material_evaluation": (
        ("tri_materials", "edge_bending_properties", "tet_materials"),
        (),
    ),
    "without_contact_incidence": ((), ("contact_offsets",)),
    "material_gates_and_solve": (
        ("tri_materials", "edge_bending_properties", "tet_materials"),
        ("contact_offsets",),
    ),
    "no_incidences_solve_and_schedule": (
        (),
        ("tri_offsets", "edge_offsets", "tet_offsets", "contact_offsets"),
    ),
}


def run(worlds, repeats):
    model = Model.load("data/original-grasp-v3/model.npz")
    data = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=float(data["dt"]),
        sweeps=50,
        pipeline="split",
    )
    for w in sim.worlds:
        w.args[2].copy_(device(data["reference"]))
        for key in ("old_q", "reference", "inertia"):
            start = w.header[FLOAT[key]]
            w.args[1][start : start + 3 * w.n].copy_(device(data[key].ravel()))
    batch = sim.runtime_batches[0]
    batch.prepare_material()
    batch.refresh(first=True)
    group, args, stages, colors = sim.groups[0]
    local = stages["local"]
    original = [t.clone() for t in args]
    header = group[0].header
    n = group[0].n
    counts = batch.count.cpu().tolist()
    local(*args, 0)
    expected = args[3].clone()
    for target, saved in zip(args, original):
        target.copy_(saved)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            for color in range(colors):
                local(*args, color)

    def configure(name):
        for target, saved in zip(args, original):
            target.copy_(saved)
        coefficients, incidences = VARIANTS[name]
        for key in coefficients:
            start = int(header[FLOAT[key]])
            args[1][:, start : start + model.data[key].size].zero_()
        for key in incidences:
            start = int(header[INT[key]])
            args[0][:, start : start + n + 1].zero_()

    names = list(VARIANTS)
    for name in names:
        configure(name)
        graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    # Deterministically interleave variants, including baseline, across all rounds.
    orders = []
    rng = np.random.default_rng(1701)
    for _ in range(repeats):
        order = rng.permutation(names).tolist()
        orders.append(order)
        for name in order:
            configure(name)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(float(start.elapsed_time(end)))
    assert torch.equal(args[2], original[2]), "Local probe must never advance Q"
    assert torch.equal(args[5], original[5]), "Local probe must never update dual"
    assert torch.isfinite(args[3]).all().item()
    configure("full")
    local(*args, 0)
    assert torch.equal(args[3], expected), "Baseline must restore exactly"
    rows = {}
    for name, values in samples.items():
        delta = np.asarray(samples["full"]) - np.asarray(values)
        rows[name] = dict(
            ms=values,
            p50_ms=float(np.median(values)),
            p10_ms=float(np.percentile(values, 10)),
            p90_ms=float(np.percentile(values, 90)),
            median_same_round_difference_from_full_ms=float(np.median(delta)),
        )
    return dict(
        worlds=worlds,
        colors=colors,
        local_dispatches=50 * colors,
        contact_counts=counts,
        generated_source_sha256=hashlib.sha256(
            local.get_kernel_source().encode()
        ).hexdigest(),
        restore_exact=True,
        q_and_dual_unchanged=True,
        orders=orders,
        variants=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("results/native-work-ablation.json")
    )
    a = parser.parse_args()
    if a.pause_pid:
        command = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in command or b"--viser" not in command:
            raise ValueError("Only pause the known vertex_lab viewer")
        os.kill(a.pause_pid, signal.SIGSTOP)
    result = dict(
        scope=(
            "Native110 color-entry reference; current runtime prepares prior material and "
            "regenerates contacts once. Fifty repeated eight-color local-only passes at "
            "fixed Q. No DAT/apply/search/dual/integration or physical state advance. "
            "Same native compiled binary for every ablation within a world count. "
            "Coefficient-zero cases retain incidence traversal and entry gates; zero-offset "
            "cases skip selected incidence loops. D accumulates outputs but never changes "
            "the fixed Q/material/contact inputs. Restore outside event timing. Graph "
            "dispatch and factor reset are included; compilation/setup excluded. These "
            "are counterfactual work sensitivities, not additive physical-step stage "
            "times, convergence results, acceptable material settings or universal bounds."
        ),
        rows=[],
    )
    try:
        for worlds in a.worlds:
            row = run(worlds, a.repeats)
            result["rows"].append(row)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(result, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "worlds": worlds,
                        "p50_ms": {k: v["p50_ms"] for k, v in row["variants"].items()},
                    }
                ),
                flush=True,
            )
    finally:
        if a.pause_pid:
            os.kill(a.pause_pid, signal.SIGCONT)


if __name__ == "__main__":
    main()
