# ruff: noqa: E741
"""Native-state component timings and prior-state cache equivalence checks."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.tile_diagnostics import make_component, make_solve, make_gather
from vertex_lab.tile_worlds import make_world_stage


def timing(call, repeats=31):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    samples = []
    for _ in range(repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return dict(
        zip(
            ("p50_us", "p95_us", "p99_us"),
            map(float, np.percentile(samples, (50, 95, 99))),
        )
    )


def run(path):
    w = Work(path)
    I, F, Q, D, _, L, K = w.args
    ni, nf, nk = I.numel(), F.numel(), len(L)
    prep = make_material_state(
        1, w.n, ni, nf, len(w.a["tri_indices"]), len(w.a["edge_indices"])
    )
    prep(I, F, Q)
    args = (I, F, Q, D, L, K)
    out = torch.zeros((w.n, 12), device="cuda")
    out_old = torch.zeros_like(out)
    force_rows = []
    times = {}
    outputs = []
    active = ((w.a["particle_flags"] & 1) != 0) & (w.a["particle_mass"] > 0)
    for kind, name in enumerate(
        ("membrane", "bending", "tet", "contact", "all_assembly")
    ):
        for prepared in (False, True) if kind in (0, 1, 4) else (False,):
            fn = make_component(w.n, ni, nf, nk, kind, prepared)
            if prepared:
                old_fn = make_component(w.n, ni, nf, nk, kind, False)
                errors = []
                for color in range(w.nc):
                    Q.copy_(torch.as_tensor(w.a["trace_q"][color], device="cuda"))
                    fn(*args, out, color)
                    old_fn(*args, out_old, color)
                    mask = active & (w.a["particle_colors"] == color)
                    new = out.cpu().numpy()[mask]
                    old = out_old.cpu().numpy()[mask]
                    np.testing.assert_allclose(
                        new[:, :3], old[:, :3], atol=1e-5, rtol=1e-4
                    )
                    np.testing.assert_allclose(
                        new[:, 3:], old[:, 3:], atol=5e-3, rtol=1e-5
                    )
                    errors.append(
                        [
                            float(abs(new[:, :3] - old[:, :3]).max(initial=0)),
                            float(abs(new[:, 3:] - old[:, 3:]).max(initial=0)),
                        ]
                    )
                force_rows.append(
                    dict(
                        component=name,
                        max_force_N=max(e[0] for e in errors),
                        max_H_N_per_m=max(e[1] for e in errors),
                    )
                )
            Q.copy_(w.q0)

            def call():
                for color in range(w.nc):
                    fn(*args, out, color)

            times[name + ("_prepared" if prepared else "_original")] = timing(call)
        outputs.append(out.clone())
    # Real assembled matrix/RHS at one frozen physical state. Preparation is outside solve timing.
    material = outputs[0] + outputs[1] + outputs[2]
    ct = outputs[3]
    mass = torch.as_tensor(w.a["particle_mass"], device="cuda")
    invdt2 = 1.0 / float(w.a["dt"]) ** 2
    H = material[:, 3:].reshape(w.n, 3, 3).clone()
    for k in range(3):
        H[:, k, k] += mass * invdt2
    H += ct[:, 3:].reshape(w.n, 3, 3)
    force = material[:, :3] + (
        (torch.as_tensor(w.a["inertia"], device="cuda") - Q) * (mass * invdt2)[:, None]
        + ct[:, :3]
    )
    force = force.contiguous()
    delta = torch.zeros_like(Q)
    solve = make_solve(w.n, ni, int(np.bincount(w.a["particle_colors"]).max()))

    def solve_all():
        for color in range(w.nc):
            solve(I, H, force, delta, color)

    times["solve3x3_only"] = timing(solve_all)
    expected = np.linalg.solve(
        H.cpu().numpy()[active].astype(np.float64),
        force.cpu().numpy()[active].astype(np.float64)[..., None],
    )[..., 0]
    solve_error = float(abs(delta.cpu().numpy()[active] - expected).max())
    np.testing.assert_allclose(
        delta.cpu().numpy()[active], expected, atol=1e-7, rtol=1e-4
    )
    one_solve = make_solve(w.n, ni, w.n, all_vertices=True)
    times["solve3x3_one_dispatch"] = timing(lambda: one_solve(I, H, force, delta, 0))
    np.testing.assert_allclose(
        delta.cpu().numpy()[active], expected, atol=1e-7, rtol=1e-4
    )
    gather = make_gather(w.n, ni)
    gathered = torch.zeros_like(Q)

    def gather_all():
        for color in range(w.nc):
            gather(I, Q, gathered, color)

    times["positions_gather_reduce_probe"] = timing(gather_all)
    # Independent incidence checksum, including boundaries and inactive vertices.
    check = np.zeros((w.n, 3), np.float64)
    for key in ("tri_indices", "edge_indices", "tet_indices", "contact_ids"):
        for ids in w.a[key]:
            ids = ids[ids >= 0]
            value = w.a["reference"][ids].sum(axis=0, dtype=np.float64)
            for v in ids:
                if active[v]:
                    check[v] += value
    np.testing.assert_allclose(gathered.cpu().numpy(), check, atol=1e-5, rtol=1e-5)
    times["prior_prepare_once"] = timing(lambda: prep(I, F, Q))
    for prepared in (False, True):
        local = make_world_stage(
            1, w.n, ni, nf, nk, len(w.a["dat_candidates"]), "local", prepared=prepared
        )
        batched = [x.unsqueeze(0) for x in w.args]

        def local_all():
            for color in range(w.nc):
                local(*batched, color)

        times["local_fused_" + ("prepared" if prepared else "original")] = timing(
            local_all
        )
    return dict(
        input=str(path),
        timings=times,
        cached_uncached_checks=force_rows,
        solve_error_m=solve_error,
        cache_bytes=4 * (3 * len(w.a["tri_indices"]) + 2 * len(w.a["edge_indices"])),
        scope="One world, eight color dispatches, Q held at native color0 for timing; native color-entry Q for cache checks. All assembly probes include their own gathers/reductions/output. Solve reads preassembled real H/RHS; one_dispatch solves all vertices together only as an arithmetic probe, not a valid VBD color schedule. Position checksum omits material parameters and force/H traffic. These diagnostic timings are NOT additive parts of local_fused. No collision refresh/DAT/apply/dual. Prior preparation is one dispatch per physical substep, not per sweep.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", nargs="+", type=int, default=[56, 110, 156])
    p.add_argument("--output", type=Path, default=Path("results/local-components.json"))
    a = p.parse_args()
    rows = []
    for frame in a.frames:
        rows.append(run(Path(f"data/native-probes/probe_{frame}/sweep.npz")))
        print(json.dumps(rows[-1]), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rows, indent=2) + "\n")
