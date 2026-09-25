"""Measure existing standalone 3x3 solve with native assembled systems supplied.

Assembly is explicitly excluded. All systems stay fixed; this is not a solver
pipeline or a physically valid replacement for nonlinear VBD sweeps.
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
from vertex_lab.tile_diagnostics import make_component, make_solve


def run(worlds, repeats):
    model = Model.load("data/original-grasp-v3/model.npz")
    data = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    sim = Simulation([model], dt=float(data["dt"]), sweeps=50)
    w = sim.worlds[0]
    w.args[2].copy_(device(data["reference"]))
    for key in ("old_q", "reference", "inertia"):
        start = w.header[FLOAT[key]]
        w.args[1][start : start + 3 * w.n].copy_(device(data[key].ravel()))
    batch = sim.runtime_batches[0]
    batch.prepare_material()
    batch.refresh(first=True)
    extent = int(np.bincount(model.data["particle_colors"]).max())
    blocks = max((extent + 15) // 16, (w.n + 127) // 128)
    component = make_component(
        w.n,
        w.ni,
        w.nf,
        w.cap,
        4,
        True,
        blocks=blocks,
        vertices=16,
        contracted_bending=True,
        inferred=True,
    )
    values = torch.zeros((w.n, 12), device="cuda")
    for color in range(w.nc):
        component(*w.args[:4], *w.args[5:], values, color)
    material = values.cpu().numpy()
    mass_dt = model.data["particle_mass"] / float(data["dt"]) ** 2
    a = material[:, 3:].reshape(w.n, 3, 3).copy()
    for k in range(3):
        a[:, k, k] += mass_dt
    b = material[:, :3] + (data["inertia"] - data["reference"]) * mass_dt[:, None]
    flags = np.tile(model.data["particle_flags"], worlds)
    colors = np.tile(model.data["particle_colors"], worlds)
    n = w.n * worlds
    header = np.zeros(64, np.int32)
    offsets = np.r_[0, np.cumsum(np.bincount(colors))].astype(np.int32)
    ids = np.argsort(colors, kind="stable").astype(np.int32)
    header[INT["particle_flags"]] = 64
    header[INT["color_offsets"]] = 64 + n
    header[INT["color_ids"]] = 64 + n + len(offsets)
    ints = np.r_[header, flags, offsets, ids].astype(np.int32)
    A, B, packed = (
        device(np.tile(a, (worlds, 1, 1))),
        device(np.tile(b, (worlds, 1))),
        device(ints),
    )
    out = torch.zeros_like(B)
    merged_ints = ints.copy()
    merged_ints[header[INT["color_offsets"]] + 1] = n
    merged_packed = device(merged_ints)
    identity_ints = merged_ints.copy()
    identity_ints[header[INT["color_ids"]] :] = np.arange(n, dtype=np.int32)
    identity_packed = device(identity_ints)
    kernels = {
        "400_color_dispatches": make_solve(n, len(ints), int(np.diff(offsets).max())),
        "50_independent_color_ordered_dispatches": make_solve(n, len(ints), n),
        "50_independent_identity_indexed_dispatches": make_solve(n, len(ints), n),
        "50_independent_all_vertex_dispatches": make_solve(
            n, len(ints), n, all_vertices=True
        ),
    }
    active = ((model.data["particle_flags"] & 1) != 0) & (
        model.data["particle_mass"] > 0
    )
    expected = np.linalg.solve(
        a[active].astype(np.float64), b[active].astype(np.float64)[..., None]
    )[..., 0]
    graphs, errors = {}, {}
    for name, fn in kernels.items():
        solve_packed = (
            identity_packed
            if "identity_indexed" in name
            else merged_packed
            if "color_ordered" in name
            else packed
        )
        Path(f"results/given-systems-w{worlds}-{name}.cu").write_text(
            fn.get_kernel_source()
        )
        for color in range(w.nc if name.startswith("400") else 1):
            fn(solve_packed, A, B, out, color)
        actual = out.cpu().numpy().reshape(worlds, w.n, 3)[:, active]
        np.testing.assert_allclose(
            actual, np.broadcast_to(expected, actual.shape), rtol=2e-5, atol=1e-9
        )
        errors[name] = float(np.max(np.abs(actual - expected)))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(50):
                for color in range(w.nc if name.startswith("400") else 1):
                    fn(solve_packed, A, B, out, color)
        graphs[name] = graph
        graph.replay()
    samples = {name: [] for name in graphs}
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for r in range(repeats):
        for name in list(graphs)[:: 1 if r % 2 else -1]:
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(float(begin.elapsed_time(end)))
    return dict(
        worlds=worlds,
        solves=int(active.sum()) * worlds * 50,
        matrix_rhs_bytes=int(A.numel() + B.numel()) * 4,
        float64_max_error=errors,
        source_hashes={
            name: hashlib.sha256(fn.get_kernel_source().encode()).hexdigest()
            for name, fn in kernels.items()
        },
        timings={
            name: dict(ms=v, p50_ms=float(np.median(v))) for name, v in samples.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pause-pid", type=int)
    p.add_argument("--repeats", type=int, default=21)
    a = p.parse_args()
    if a.pause_pid:
        cmd = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in cmd or b"--viser" not in cmd:
            raise ValueError("Only pause the known viewer")
        os.kill(a.pause_pid, signal.SIGSTOP)
    result = dict(
        scope="Native110 material/contact matrices assembled once outside timing, inertia added. Same given systems repeated50times; no assembly, DAT, contact refresh, apply, dual or integration. The400-dispatch case preserves color scheduling of solves only. The50-dispatch case removes color dependencies because inputs are fixed; it is NOT a legal nonlinear VBD sweep. Original standalone TileLang determinant/cofactor solver with inferred layout, no hardware tuning. Diagnostic input matrices/RHS copied per world, fitting in cache; not runtime DRAM traffic or complete-step feasibility proof.",
        rows=[],
    )
    try:
        for worlds in (1, 8):
            row = run(worlds, a.repeats)
            result["rows"].append(row)
            Path("results/given-systems-cost.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(json.dumps(row), flush=True)
    finally:
        if a.pause_pid:
            os.kill(a.pause_pid, signal.SIGCONT)


if __name__ == "__main__":
    main()
