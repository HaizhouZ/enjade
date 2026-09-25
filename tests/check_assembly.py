# ruff: noqa: E402, E741
"""Direct dihedral identity/finite differences and original component oracles."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")
]
from throughput import Work
from vertex_lab.tile_diagnostics import make_component
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.runtime import device, Simulation
from vertex_lab.model import tetrahedron


def geometry(x):
    a, b, c, d, edge = x[2] - x[0], x[3] - x[0], x[3] - x[1], x[2] - x[1], x[3] - x[2]
    n1, n2 = np.cross(a, b), np.cross(c, d)
    l1, l2, le = np.linalg.norm(n1), np.linalg.norm(n2), np.linalg.norm(edge)
    n1, n2, eh = n1 / l1, n2 / l2, edge / le
    sn, cs = np.dot(np.cross(n1, n2), eh), np.dot(n1, n2)
    ca, cb = np.cross(eh, n1), np.cross(eh, n2)
    wa, wb = -cb * cs - n2 * sn, ca * cs - n1 * sn
    pa, pb = wa - n1 * np.dot(n1, wa), wb - n2 * np.dot(n2, wb)
    original = np.array(
        [
            (np.cross(pa, va) / l1 if i != 1 else np.zeros(3))
            + (np.cross(pb, vb) / l2 if i != 0 else np.zeros(3))
            for i, (va, vb) in enumerate(zip((edge, a, -b, a), (-d, -edge, c, -d)))
        ]
    )
    direct = np.array(
        [
            -le * n1 / l1,
            -le * n2 / l2,
            n1 * np.dot(eh, b) / l1 + n2 * np.dot(eh, c) / l2,
            -n1 * np.dot(eh, a) / l1 - n2 * np.dot(eh, d) / l2,
        ]
    )
    return np.arctan2(sn, cs), original, direct


def algebra():
    rng = np.random.default_rng(719)
    error, fd_error = 0.0, 0.0
    for case in range(2000):
        x = rng.normal(size=(4, 3))
        scale = 10 ** rng.uniform(-2, 2)
        x *= scale
        theta, old, new = geometry(x)
        np.testing.assert_allclose(new, old, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(new.sum(axis=0), 0, atol=1e-10)
        error = max(error, float(abs(new - old).max()))
        if case < 100 and abs(theta) < 3.1:
            fd = np.zeros((4, 3))
            eps = scale * 1e-6
            for i in range(4):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[i, k] += eps
                    xm[i, k] -= eps
                    fd[i, k] = (geometry(xp)[0] - geometry(xm)[0]) / (2 * eps)
            np.testing.assert_allclose(new, fd, rtol=1e-5, atol=1e-6)
            fd_error = max(fd_error, float(abs(new - fd).max()))
    return dict(cases=2000, max_gradient_error=error, max_fd_error=fd_error)


def components(variant):
    rows = []
    for frame in (56, 110, 156):
        w = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
        I, F, Q, D, _, L, K = w.args
        ni, nf, nk = I.numel(), F.numel(), len(L)
        make_material_state(
            1,
            w.n,
            ni,
            nf,
            len(w.a["tri_indices"]),
            len(w.a["edge_indices"]),
            nz=len(w.a["tet_indices"]),
        )(I, F, Q)
        for kind in (0, 1, 2, 3):
            old = make_component(w.n, ni, nf, nk, kind, True)
            new = make_component(
                w.n,
                ni,
                nf,
                nk,
                kind,
                True,
                compact_assembly=variant == "bound",
                bind_assembly=variant == "bound",
                symmetric=variant in ("symmetric", "four_symmetric"),
                vertices=32 if variant in ("four", "four_symmetric") else 40,
                blocks=(int(np.bincount(w.a["particle_colors"]).max()) + 31) // 32
                if variant in ("four", "four_symmetric")
                else 24,
                adjacency=4 if variant in ("four", "four_symmetric") else 8,
                inferred=variant in ("four", "four_symmetric"),
                serial_contacts=variant == "contact_serial",
            )
            a = torch.zeros((w.n, 12), device="cuda")
            b = torch.zeros_like(a)
            errors = np.zeros(2)
            for color in range(w.nc):
                Q.copy_(device(w.a["trace_q"][color]))
                old(I, F, Q, D, L, K, a, color)
                new(I, F, Q, D, L, K, b, color)
                av, bv = a.cpu().numpy(), b.cpu().numpy()
                np.testing.assert_allclose(av[:, :3], bv[:, :3], atol=1e-5, rtol=1e-4)
                np.testing.assert_allclose(av[:, 3:], bv[:, 3:], atol=5e-3, rtol=1e-5)
                errors = np.maximum(
                    errors,
                    [
                        abs(av[:, :3] - bv[:, :3]).max(),
                        abs(av[:, 3:] - bv[:, 3:]).max(),
                    ],
                )
            rows.append(
                dict(
                    variant=variant,
                    frame=frame,
                    kind=kind,
                    force_error_N=errors[0],
                    H_error_N_per_m=errors[1],
                )
            )
            print(rows[-1], flush=True)
    return rows


def tet_lifecycle(pipeline):
    models = [tetrahedron(), tetrahedron()]
    for m in models:
        m.planes = np.empty((0, 4), np.float32)
        m.contact.self_contact = False
        m.contact.capacity = 128
        m.data["tet_materials"][:, 2] = 0.2
    base = Simulation([m.clone() for m in models], sweeps=5, substeps=2)
    fast = Simulation(
        [m.clone() for m in models], sweeps=5, substeps=2, pipeline=pipeline
    )
    error = 0.0
    for phase in ("deformed", "material", "replacement", "reset"):
        for sim in (base, fast):
            if phase == "deformed":
                for wi, w in enumerate(sim.worlds):
                    q = w.positions()
                    q[3] += np.array([0.01, -0.007, 0.005]) * (wi + 1)
                    w.args[2].copy_(device(q))
                    w.velocity.copy_(
                        device(np.arange(12, dtype=np.float32).reshape(4, 3) * 0.001)
                    )
            elif phase == "material":
                w = sim.worlds[1]
                w.update_material("tet_poses", w.model.data["tet_poses"] * 1.015)
                w.update_material("tet_materials", w.model.data["tet_materials"] * 0.8)
            elif phase == "replacement":
                m = models[1].clone()
                m.data["particle_colors"][0] = 4
                sim.replace_world(1, m, m.rest, np.zeros_like(m.rest))
            else:
                sim.reset()
            sim.enable_graph()
            for _ in range(3):
                sim.step()
        for a, b in zip(base.worlds, fast.worlds):
            np.testing.assert_allclose(
                a.positions(), b.positions(), rtol=1e-5, atol=1e-7
            )
            np.testing.assert_allclose(
                a.velocity.cpu(), b.velocity.cpu(), rtol=1e-4, atol=1e-5
            )
            error = max(error, float(abs(a.positions() - b.positions()).max()))
    return dict(phases=4, worlds=2, max_position_error_m=error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipelines", nargs="+", default=["symmetric", "contact_serial"]
    )
    parser.add_argument(
        "--components", nargs="+", default=["bound", "symmetric", "contact_serial"]
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/assembly-check.json")
    )
    options = parser.parse_args()
    result = dict(
        algebra=algebra(), components={v: components(v) for v in options.components}
    )
    options.output.write_text(json.dumps(result, indent=2) + "\n")
    result["tet_lifecycle"] = {}
    for pipeline in options.pipelines:
        try:
            result["tet_lifecycle"][pipeline] = tet_lifecycle(pipeline)
        except AssertionError as error:
            result["tet_lifecycle"][pipeline] = dict(passed=False, error=str(error))
            options.output.write_text(json.dumps(result, indent=2) + "\n")
            raise
        options.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
