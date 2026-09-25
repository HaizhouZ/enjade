# ruff: noqa: E402, E741
"""Native snapshot checks and off-diagonal affine/DAT response oracle."""

import os
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")
]
from throughput import Work
from vertex_lab.linearized_material import LinearizedLocal
from vertex_lab.element_assembly import ElementAssembly, FullElementAssembly

PIPELINE = os.environ.get("VERTEX_TEST_PIPELINE", "linearized")
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.tile_diagnostics import make_component
from vertex_lab.tile_worlds import make_world_stage
from linearized_reference import element


def run(frame):
    w = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
    I, F, Q, D, _, L, K = w.args
    header = I.cpu().numpy()
    fake = SimpleNamespace(
        n=w.n,
        ni=len(I),
        nf=len(F),
        cap=len(L),
        nc=w.nc,
        args=w.args,
        model=SimpleNamespace(data=w.a),
        header=header,
    )
    reference = LinearizedLocal([fake])
    local = (
        (
            FullElementAssembly([fake])
            if os.environ.get("VERTEX_TEST_FULL")
            else ElementAssembly([fake])
        )
        if PIPELINE == "element_assembly"
        else LinearizedLocal([fake], compact=True)
    )
    args = [x.unsqueeze(0) for x in w.args]
    make_material_state(
        1,
        w.n,
        len(I),
        len(F),
        len(w.a["tri_indices"]),
        len(w.a["edge_indices"]),
        nz=len(w.a["tet_indices"]),
    )(I, F, Q)
    reference.prepare(*args)
    local.prepare(*args)
    torch.cuda.synchronize()
    matrix = reference.matrix[0].cpu().numpy().T.reshape(-1, 3, 3)
    vals = local.values[0].cpu().numpy().T
    np.testing.assert_allclose(
        local.values.cpu().numpy(), reference.values.cpu().numpy(), rtol=1e-5, atol=5e-3
    )
    rows = reference.rows[0].cpu().numpy()
    cols = reference.cols[0].cpu().numpy()
    # Sparse assembly oracle from independent float64 element pullbacks, all elements.
    pair_index = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    expected = np.zeros_like(matrix, dtype=float)
    force = np.zeros((w.n, 3))
    symmetry = 0.0
    translations = 0.0
    dt = float(F[header[48]].item())
    old = F[header[33] : header[33] + 3 * w.n].cpu().numpy().reshape(-1, 3)
    q = Q.cpu().numpy()
    for kind, key in enumerate(("tri_indices", "edge_indices", "tet_indices")):
        for e, ids in enumerate(w.a[key]):
            if np.any(ids < 0):
                continue
            f, h = element(w.a, q, old, dt, kind, e)
            h = h.reshape(len(ids), 3, len(ids), 3)
            symmetry = max(symmetry, float(abs(h - h.transpose(2, 3, 0, 1)).max()))
            translations = max(translations, float(abs(h.sum(axis=2)).max()))
            for ci, v in enumerate(ids):
                force[v] += f.reshape(-1, 3)[ci]
                for cj, u in enumerate(ids):
                    expected[pair_index[int(v), int(u)]] += h[ci, :, cj, :]
    np.testing.assert_allclose(matrix, expected, rtol=3e-4, atol=0.05)
    if PIPELINE == "element_assembly" and hasattr(local, "pairs"):
        canonical = local.matrix[0].cpu().numpy().reshape(-1, 3, 3)
        selected = np.array([pair_index[tuple(p)] for p in local.pairs[0]])
        np.testing.assert_allclose(canonical, expected[selected], rtol=3e-4, atol=0.05)

    active = (w.a["particle_flags"] & 1) != 0
    native = torch.zeros((w.n, 12), device="cuda")
    parts = []
    for kind in (0, 1, 2):
        out = torch.zeros_like(native)
        kernel = make_component(w.n, len(I), len(F), len(L), kind, True)
        for c in range(w.nc):
            kernel(I, F, Q, D, L, K, out, c)
        native += out
        parts.append(out)
    original = native.cpu().numpy()
    np.testing.assert_allclose(
        vals[active, :3], original[active, :3], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        vals[active, 3:], original[active, 3:], rtol=1e-5, atol=5e-3
    )
    # No need for nonlinear force agreement away from the preparation reference.
    rng = np.random.default_rng(123)
    perturb = rng.normal(size=q.shape).astype(np.float32) * 1e-5
    Q.add_(torch.as_tensor(perturb, device="cuda"))
    for c in range(w.nc):
        local.probe(*args, c)
    delta = Q.cpu().numpy() - q
    expected_force = vals[:, :3].copy()
    np.add.at(expected_force, rows, -np.einsum("bij,bj->bi", matrix, delta[cols]))
    observed = local.out[0].cpu().numpy()[:, :3]
    np.testing.assert_allclose(
        observed[active], expected_force[active], rtol=1e-4, atol=1e-5
    )
    # Check actual DAT publication, including changes outside the current color.
    w.reset()
    dat = make_world_stage(1, w.n, len(I), len(F), len(L), int(header[2]), "dat")
    apply = make_world_stage(1, w.n, len(I), len(F), len(L), int(header[2]), "apply")
    remote_changes = 0
    color_error = 0.0
    contact_probe = make_component(w.n, len(I), len(F), len(L), 3, True)
    contact_out = torch.zeros_like(native)
    mass = w.a["particle_mass"]
    inertia = F[header[34] : header[34] + 3 * w.n].cpu().numpy().reshape(-1, 3)
    for color in range(w.nc):
        current = Q.cpu().numpy()
        affine = vals[:, :3].copy()
        np.add.at(affine, rows, -np.einsum("bij,bj->bi", matrix, (current - q)[cols]))
        contact_probe(I, F, Q, D, L, K, contact_out, color)
        cv = contact_out.cpu().numpy()
        predicted = D.cpu().numpy().copy()
        ids = np.flatnonzero(w.a["particle_colors"] == color)
        for v in ids:
            if not active[v] or mass[v] == 0:
                predicted[v] = 0
                continue
            hh = (
                vals[v, 3:].reshape(3, 3).astype(float)
                + cv[v, 3:].reshape(3, 3)
                + np.eye(3) * mass[v] / dt**2
            )
            ff = affine[v] + cv[v, :3] + (inertia[v] - current[v]) * mass[v] / dt**2
            if abs(np.linalg.det(hh)) > 1e-8:
                predicted[v] += np.linalg.solve(hh, ff)
        local(*args, color)
        actual = D.cpu().numpy()
        np.testing.assert_allclose(actual, predicted, rtol=1e-4, atol=1e-7)
        color_error = max(color_error, float(abs(actual - predicted).max()))
        dat(*args, color)
        apply(*args, color)
        changed = np.any(Q.cpu().numpy() != current, axis=1)
        remote_changes += int(np.sum(changed & (w.a["particle_colors"] != color)))
    result = dict(
        frame=frame,
        dat_remote_vertex_changes=remote_changes,
        max_cpu_color_displacement_error_m=color_error,
        force_error_N=float(abs(vals[active, :3] - original[active, :3]).max()),
        diagonal_error_N_per_m=float(
            abs(vals[active, 3:] - original[active, 3:]).max()
        ),
        cpu_block_max_abs=float(abs(matrix - expected).max()),
        translation_error=translations,
        symmetry_error=symmetry,
        affine_force_error_N=float(
            abs(observed[active] - expected_force[active]).max()
        ),
        storage_bytes=local.bytes,
        nnz=local.nnz,
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    results = [run(f) for f in (56, 110, 156)]
    Path(f"results/{PIPELINE}-check.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
